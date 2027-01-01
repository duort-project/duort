"""Head-to-head Jetson AGX Orin benchmark & numerical parity against official upstream VLA repositories.

Compares DuoRT BF16 (Sync B=1 and Dual-Rate Async) against:
  - Official HuggingFace LeRobot v0.6.1 (`SmolVLAPolicy`, `PI05Policy`) in PyTorch Eager & `torch.compile`
  - Official NVIDIA Isaac-GR00T (`9c7e746`, `Gr00tPolicy`) in PyTorch Eager & `torch.compile`
on real dual-camera RGB frames, proprioceptive states, and human trajectories from `physical-intelligence/libero`.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple


def _pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((q / 100.0) * len(s))) - 1))
    return float(s[idx])


def _route_two_cameras(keys: List[str], scene: Any, wrist: Any) -> Dict[str, Any]:
    if len(keys) != 2:
        raise ValueError(f"Expected exactly 2 camera keys for 2-camera LIBERO evaluation, got {keys}")
    is_w = [("wrist" in k.lower() or "hand" in k.lower()) for k in keys]
    if sum(is_w) == 1:
        return {keys[0]: wrist if is_w[0] else scene, keys[1]: wrist if is_w[1] else scene}
    if sum(is_w) == 2:
        raise ValueError(f"Ambiguous 2-camera wrist assignment: both keys match wrist/hand in {keys}")
    return {keys[0]: scene, keys[1]: wrist}


def _load_real_libero_samples(episode_index: int, num_samples: int, max_horizon: int) -> Tuple[str, List[Dict[str, Any]]]:
    from huggingface_hub import hf_hub_download
    import numpy as np
    from PIL import Image
    import pyarrow.parquet as pq

    chunk_idx = episode_index // 1000
    ep_rel = f"data/chunk-{chunk_idx:03d}/episode_{episode_index:06d}.parquet"
    pq_path = hf_hub_download(repo_id="physical-intelligence/libero", filename=ep_rel, repo_type="dataset")
    tasks_path = hf_hub_download(repo_id="physical-intelligence/libero", filename="meta/tasks.jsonl", repo_type="dataset")

    task_map: Dict[int, str] = {}
    for ln in Path(tasks_path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            task_map[int(row["task_index"])] = str(row["task"])

    tbl = pq.read_table(pq_path)
    if tbl.num_rows <= max_horizon:
        raise ValueError(f"Episode {episode_index} has {tbl.num_rows} rows, need > action_horizon={max_horizon}")
    usable = tbl.num_rows - max_horizon
    indices = [min(usable - 1, int(round(i * (usable - 1) / max(1, num_samples - 1)))) for i in range(num_samples)]

    img_col = tbl["image"].to_pylist()
    wrist_col = tbl["wrist_image"].to_pylist()
    state_col = tbl["state"].to_pylist()
    act_col = tbl["actions"].to_pylist()
    prompt = task_map[int(tbl["task_index"][0].as_py())]

    def _dec(cell: Any) -> np.ndarray:
        raw = cell["bytes"] if isinstance(cell, dict) and "bytes" in cell else cell
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    samples: List[Dict[str, Any]] = []
    for idx in indices:
        samples.append(
            {
                "frame_index": int(idx),
                "scene_rgb": _dec(img_col[idx]),
                "wrist_rgb": _dec(wrist_col[idx]),
                "state": np.asarray(state_col[idx], dtype=np.float32),
                "prompt": prompt,
                "gt_actions": np.asarray(act_col[idx : idx + max_horizon], dtype=np.float32),
            }
        )
    return ep_rel, samples


def _save_real_libero_samples_npz(
    episode_index: int, num_samples: int, max_horizon: int, out_samples_npz: Path
) -> str:
    import numpy as np

    ep_rel, samples = _load_real_libero_samples(episode_index, num_samples, max_horizon)
    np.savez(
        out_samples_npz,
        ep_rel=np.asarray(ep_rel),
        prompt=np.asarray(samples[0]["prompt"]),
        frame_indices=np.asarray([s["frame_index"] for s in samples], dtype=np.int64),
        scene_rgb=np.stack([s["scene_rgb"] for s in samples], axis=0),
        wrist_rgb=np.stack([s["wrist_rgb"] for s in samples], axis=0),
        state=np.stack([s["state"] for s in samples], axis=0),
        gt_actions=np.stack([s["gt_actions"] for s in samples], axis=0),
    )
    return ep_rel


def _read_samples_npz(samples_npz: Path) -> Tuple[str, List[Dict[str, Any]]]:
    import numpy as np

    d = np.load(samples_npz)
    ep_rel = str(d["ep_rel"].item())
    prompt = str(d["prompt"].item())
    n = int(d["frame_indices"].shape[0])
    samples: List[Dict[str, Any]] = []
    for i in range(n):
        samples.append(
            {
                "frame_index": int(d["frame_indices"][i]),
                "scene_rgb": d["scene_rgb"][i],
                "wrist_rgb": d["wrist_rgb"][i],
                "state": d["state"][i].astype(np.float32),
                "prompt": prompt,
                "gt_actions": d["gt_actions"][i].astype(np.float32),
            }
        )
    return ep_rel, samples


def _copy_or_patch_processor_dir(src_sub: Path, dst_sub: Path, *, old_model: str, new_model: str) -> None:
    dst_sub.mkdir(parents=True, exist_ok=True)
    for child in src_sub.iterdir():
        if child.name == "processor_config.json":
            pcfg_d = json.loads(child.read_text(encoding="utf-8"))
            pkw = pcfg_d.get("processor_kwargs")
            cur_name = pkw.get("model_name") if isinstance(pkw, dict) else None
            if cur_name in (None, old_model):
                pcfg_d.setdefault("processor_kwargs", {})["model_name"] = new_model
            (dst_sub / child.name).write_text(json.dumps(pcfg_d, indent=2), encoding="utf-8")
        else:
            (dst_sub / child.name).symlink_to(child)


def _prepare_lerobot_overlay(src_dir: Path, *, use_compile: bool) -> Tuple[str, str, Path]:
    """Creates a clean temporary overlay for a resolved LeRobot checkpoint directory."""
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in LeRobot checkpoint {src_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    policy_type = str(raw_cfg.get("type") or raw_cfg.get("model_type") or "").strip().lower()
    if policy_type not in ("smolvla", "pi05"):
        raise ValueError(f"Unsupported LeRobot policy type {policy_type!r} in {cfg_path}")

    overlay = Path(tempfile.mkdtemp(prefix="lerobot_overlay_"))
    try:
        for item in src_dir.iterdir():
            if item.name == "config.json":
                cfg_d = dict(raw_cfg)
                cfg_d["compile_model"] = bool(use_compile)
                (overlay / item.name).write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
            elif item.name == "policy_preprocessor.json":
                txt = item.read_text(encoding="utf-8").replace(
                    "google/paligemma-3b-pt-224", "mlx-community/paligemma-3b-mix-224-8bit"
                )
                (overlay / item.name).write_text(txt, encoding="utf-8")
            else:
                (overlay / item.name).symlink_to(item)
    except BaseException:
        shutil.rmtree(overlay, ignore_errors=True)
        raise
    return str(overlay), policy_type, overlay


def _prepare_groot_overlay(src_dir: Path) -> Path:
    """Creates a clean temporary overlay mapping gated Cosmos-Reason2-2B refs to ungated Qwen3-VL-2B."""
    overlay = Path(tempfile.mkdtemp(prefix="groot_overlay_"))
    try:
        for item in src_dir.iterdir():
            if item.name == "config.json":
                cfg_d = json.loads(item.read_text(encoding="utf-8"))
                if cfg_d.get("model_name") == "nvidia/Cosmos-Reason2-2B":
                    cfg_d["model_name"] = "Qwen/Qwen3-VL-2B-Instruct"
                (overlay / item.name).write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
            elif item.name == "processor_config.json":
                pcfg_d = json.loads(item.read_text(encoding="utf-8"))
                pkw = pcfg_d.get("processor_kwargs")
                cur_name = pkw.get("model_name") if isinstance(pkw, dict) else None
                if cur_name in (None, "nvidia/Cosmos-Reason2-2B"):
                    pcfg_d.setdefault("processor_kwargs", {})["model_name"] = "Qwen/Qwen3-VL-2B-Instruct"
                (overlay / item.name).write_text(json.dumps(pcfg_d, indent=2), encoding="utf-8")
            elif item.name == "processor" and item.is_dir():
                _copy_or_patch_processor_dir(
                    item,
                    overlay / "processor",
                    old_model="nvidia/Cosmos-Reason2-2B",
                    new_model="Qwen/Qwen3-VL-2B-Instruct",
                )
            else:
                (overlay / item.name).symlink_to(item)
    except BaseException:
        shutil.rmtree(overlay, ignore_errors=True)
        raise
    return overlay


def _resolve_groot_embodiment_tag(tag: Optional[str], enum_cls: Any) -> Any:
    if tag is None or tag.strip() == "":
        raise ValueError("Resolved GR00T embodiment_tag must be non-empty")
    norm = tag.strip().lower()
    if norm in ("libero_sim", "libero_panda"):
        return enum_cls.LIBERO_PANDA
    for member in enum_cls:
        if str(member.value).lower() == norm or member.name.lower() == norm:
            return member
    raise ValueError(f"Unsupported Isaac-GR00T EmbodimentTag {tag!r}")


def _resolve_groot_state_slices(
    ckpt_dir: Path, emb_value: str, st_keys: List[str], total_dim: int
) -> List[Tuple[str, int, int]]:
    stats_path = ckpt_dir / "statistics.json"
    if not stats_path.is_file():
        stats_path = ckpt_dir / "processor" / "statistics.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing statistics.json in GR00T checkpoint {ckpt_dir}")

    stats_all = json.loads(stats_path.read_text(encoding="utf-8"))
    emb_stats = stats_all.get(emb_value)
    if not isinstance(emb_stats, dict) or not isinstance(emb_stats.get("state"), dict):
        raise ValueError(f"Missing state statistics for embodiment {emb_value!r} in {stats_path}")

    st_meta = emb_stats["state"]
    slices: List[Tuple[str, int, int]] = []
    offset = 0
    for k in st_keys:
        entry = st_meta.get(k)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing state statistics for key {k!r} under embodiment {emb_value!r}")
        vec = next((v for v in entry.values() if isinstance(v, list) and len(v) > 0), None)
        if vec is None:
            raise ValueError(f"Cannot determine dimension for state key {k!r} in {stats_path}")
        dim = len(vec)
        slices.append((k, offset, offset + dim))
        offset += dim
    if offset != total_dim:
        raise ValueError(
            f"Embodiment {emb_value!r} expects {offset}-D state across {st_keys}, got {total_dim}-D LIBERO state"
        )
    return slices


def _probe_checkpoint(model_id: str, embodiment_tag: Optional[str], action_horizon: int, out_json: Path) -> None:
    from duort.models.base import ModelRegistry
    from duort.models.hub import resolve_checkpoint

    cfg, ckpt_dir = resolve_checkpoint(model_id)
    processor = ModelRegistry.build_processor(ckpt_dir, config=cfg, embodiment_tag=embodiment_tag)
    mod_name = processor.__class__.__module__.lower()
    if ".gr00t" in mod_name:
        family = "gr00t"
    elif ".smolvla" in mod_name:
        family = "smolvla"
    elif ".pi05" in mod_name:
        family = "pi05"
    else:
        raise ValueError(
            f"Unsupported model family {processor.__class__.__name__} ({processor.__class__.__module__}); "
            "compare_upstream_baselines.py supports SmolVLA, OpenPI pi0.5, and Isaac GR00T."
        )

    cam_keys = list(processor.camera_keys or ())
    if (processor.expected_num_cameras not in (None, 2)) or (cam_keys and len(cam_keys) != 2):
        raise ValueError(
            f"2-camera LIBERO evaluation requires a 2-camera checkpoint, got "
            f"expected_num_cameras={processor.expected_num_cameras}, camera_keys={cam_keys}"
        )
    if processor.max_action_horizon is not None and action_horizon > int(processor.max_action_horizon):
        raise ValueError(
            f"Requested --action-horizon {action_horizon} exceeds model max_action_horizon {processor.max_action_horizon}"
        )

    out_json.write_text(
        json.dumps(
            {
                "family": family,
                "ckpt_dir": str(ckpt_dir.resolve()),
                "embodiment_tag": processor.embodiment_tag,
                "camera_keys": cam_keys,
            }
        ),
        encoding="utf-8",
    )


def _worker_lerobot(
    model_id: str,
    *,
    ckpt_dir: Path,
    action_horizon: int,
    samples_npz: Path,
    use_compile: bool,
    warmup: int,
    iters: int,
    out_npz: Path,
    out_json: Path,
) -> None:
    import lerobot
    from lerobot.policies.factory import make_pre_post_processors
    import numpy as np
    import torch

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    _, samples = _read_samples_npz(samples_npz)

    ckpt_ref, policy_type, tmp_overlay = _prepare_lerobot_overlay(ckpt_dir, use_compile=use_compile)
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls
    else:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls

    try:
        policy = PolicyCls.from_pretrained(ckpt_ref)
        policy.to(device="cuda:0")
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt_ref)
    finally:
        shutil.rmtree(tmp_overlay, ignore_errors=True)

    vis_keys = [k for k in policy.config.image_features if "empty_camera" not in k]
    if len(vis_keys) != 2:
        raise ValueError(f"Expected exactly 2 active visual features in {model_id}, got {vis_keys}")

    chunk_sz = int(policy.config.chunk_size)
    if action_horizon > chunk_sz:
        raise ValueError(f"Requested --action-horizon {action_horizon} exceeds LeRobot chunk_size {chunk_sz}")
    max_act_dim = int(getattr(policy.config, "max_action_dim", 32))

    def _make_obs(s: Dict[str, Any]) -> Dict[str, Any]:
        scene_t = torch.from_numpy(s["scene_rgb"]).permute(2, 0, 1).float() / 255.0
        wrist_t = torch.from_numpy(s["wrist_rgb"]).permute(2, 0, 1).float() / 255.0
        obs: Dict[str, Any] = _route_two_cameras(vis_keys, scene_t, wrist_t)
        obs["observation.state"] = torch.from_numpy(s["state"]).float()
        obs["task"] = s["prompt"]
        return obs

    def _infer_one(s: Dict[str, Any], noise: Optional[torch.Tensor] = None) -> np.ndarray:
        obs = _make_obs(s)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            batch = pre(obs)
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.device.type != "cuda":
                    batch[k] = v.to("cuda:0")
            raw_chunk = policy.predict_action_chunk(batch, noise=noise)
            dec = post(raw_chunk)
        torch.cuda.synchronize(0)
        arr = dec.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        return arr[:action_horizon].astype(np.float32)

    parity_actions: List[np.ndarray] = []
    if not use_compile:
        for i, s in enumerate(samples):
            g = torch.Generator(device="cpu").manual_seed(2026 + i)
            noise = torch.randn((1, chunk_sz, max_act_dim), generator=g, dtype=torch.float32).to("cuda:0")
            parity_actions.append(_infer_one(s, noise=noise))
        np.savez(out_npz, actions=np.stack(parity_actions, axis=0))

    for w in range(warmup):
        _ = _infer_one(samples[w % len(samples)])
    torch.cuda.reset_peak_memory_stats(0)

    lats_ms: List[float] = []
    for it in range(iters):
        s = samples[it % len(samples)]
        t0 = time.perf_counter()
        _ = _infer_one(s)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = _pct(lats_ms, 50.0)
    res = {
        "upstream_package": f"lerobot=={lerobot.__version__}",
        "mode": "upstream_torch_compile" if use_compile else "upstream_pytorch_eager",
        "model": model_id,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(sum(lats_ms) / len(lats_ms), 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(_pct(lats_ms, 95.0), 2),
        "p99_ms": round(_pct(lats_ms, 99.0), 2),
        "replan_hz": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
        "peak_cuda_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def _worker_groot(
    model_id: str,
    *,
    ckpt_dir: Path,
    embodiment_tag: Optional[str],
    action_horizon: int,
    samples_npz: Path,
    use_compile: bool,
    warmup: int,
    iters: int,
    out_npz: Path,
    out_json: Path,
) -> None:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    import numpy as np
    import torch

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    _, samples = _read_samples_npz(samples_npz)

    tmp_overlay = _prepare_groot_overlay(ckpt_dir)
    try:
        emb_enum = _resolve_groot_embodiment_tag(embodiment_tag, EmbodimentTag)
        policy = Gr00tPolicy(
            embodiment_tag=emb_enum,
            model_path=str(tmp_overlay),
            device="cuda:0",
            strict=True,
        )
        vid_keys = list(policy.modality_configs["video"].modality_keys)
        if len(vid_keys) != 2:
            raise ValueError(f"Expected 2 video modality keys for 2-camera LIBERO evaluation, got {vid_keys}")
        st_keys = list(policy.modality_configs["state"].modality_keys)
        st_slices = _resolve_groot_state_slices(
            tmp_overlay, str(emb_enum.value), st_keys, int(samples[0]["state"].shape[0])
        )
        ac_keys = list(policy.modality_configs["action"].modality_keys)
        lang_key = policy.language_key
        dit_h = int(policy.model.action_head.config.action_horizon)
        decoded_h = len(policy.modality_configs["action"].delta_indices)
        if action_horizon > decoded_h:
            raise ValueError(
                f"Requested --action-horizon {action_horizon} exceeds GR00T decoded action horizon {decoded_h}"
            )
    finally:
        shutil.rmtree(tmp_overlay, ignore_errors=True)

    if use_compile:
        policy.model.backbone.forward = torch.compile(policy.model.backbone.forward)
        policy.model.action_head.model.forward = torch.compile(policy.model.action_head.model.forward)

    def _make_obs(s: Dict[str, Any]) -> Dict[str, Any]:
        st = s["state"]
        vid_d = _route_two_cameras(vid_keys, s["scene_rgb"][None, None, ...], s["wrist_rgb"][None, None, ...])
        return {
            "video": vid_d,
            "state": {k: st[lo:hi][None, None, :] for k, lo, hi in st_slices},
            "language": {lang_key: [[s["prompt"]]]},
        }

    def _decode_concat(act_dict: Dict[str, np.ndarray]) -> np.ndarray:
        parts = [act_dict[k][0] for k in ac_keys]
        full = np.concatenate(parts, axis=-1).astype(np.float32)
        return full[:action_horizon]

    if not use_compile:
        gen = torch.Generator().manual_seed(202615)
        fixed_eps = torch.randn(
            (1, dit_h, int(policy.model.action_head.action_dim)),
            generator=gen,
            dtype=torch.bfloat16,
        ).to("cuda:0")
        orig_randn = torch.randn
        override_hits = 0

        def _seeded_randn(*args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal override_hits
            if "size" in kwargs:
                sz = tuple(int(d) for d in kwargs["size"])
            elif len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)):
                sz = tuple(int(d) for d in args[0])
            elif args and all(isinstance(a, int) for a in args):
                sz = tuple(int(a) for a in args)
            else:
                sz = ()
            if sz == tuple(fixed_eps.shape):
                override_hits += 1
                tgt_dev = kwargs.get("device", fixed_eps.device)
                tgt_dt = kwargs.get("dtype", fixed_eps.dtype)
                return fixed_eps.to(device=tgt_dev, dtype=tgt_dt).clone()
            return orig_randn(*args, **kwargs)

        parity_actions: List[np.ndarray] = []
        torch.randn = _seeded_randn  # type: ignore[assignment]
        try:
            for s in samples:
                act_d, _ = policy.get_action(_make_obs(s))
                torch.cuda.synchronize(0)
                parity_actions.append(_decode_concat(act_d))
        finally:
            torch.randn = orig_randn  # type: ignore[assignment]
        if override_hits != len(samples):
            raise RuntimeError(f"Expected {len(samples)} seeded diffusion noise injections, got {override_hits}")
        np.savez(out_npz, actions=np.stack(parity_actions, axis=0))

    for w in range(warmup):
        _ = policy.get_action(_make_obs(samples[w % len(samples)]))
        torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)

    lats_ms: List[float] = []
    for it in range(iters):
        obs = _make_obs(samples[it % len(samples)])
        t0 = time.perf_counter()
        _ = policy.get_action(obs)
        torch.cuda.synchronize(0)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = _pct(lats_ms, 50.0)
    res = {
        "upstream_package": "NVIDIA/Isaac-GR00T@9c7e746",
        "mode": "upstream_torch_compile" if use_compile else "upstream_pytorch_eager",
        "model": model_id,
        "embodiment_tag": str(emb_enum.value),
        "state_keys": st_keys,
        "action_keys": ac_keys,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(sum(lats_ms) / len(lats_ms), 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(_pct(lats_ms, 95.0), 2),
        "p99_ms": round(_pct(lats_ms, 99.0), 2),
        "replan_hz": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
        "peak_cuda_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def _worker_duort(
    ckpt_dir: Path,
    *,
    embodiment_tag: Optional[str],
    action_horizon: int,
    samples_npz: Path,
    max_slice_ms: float,
    async_streams: str,
    warmup: int,
    iters: int,
    upstream_npz: Path,
    out_json: Path,
) -> None:
    import duort
    from duort.channel import Engine
    from duort.models.base import ModelRegistry
    from duort.models.hub import resolve_checkpoint
    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    ep_rel, samples = _read_samples_npz(samples_npz)
    upstream_acts = np.load(upstream_npz)["actions"]

    cfg, resolved_dir = resolve_checkpoint(str(ckpt_dir))
    processor = ModelRegistry.build_processor(resolved_dir, config=cfg, embodiment_tag=embodiment_tag)
    model_kw = dict(processor.model_init_kwargs())
    eff_h = int(action_horizon)
    if processor.max_action_horizon is not None and eff_h > int(processor.max_action_horizon):
        raise ValueError(
            f"Requested --action-horizon {eff_h} exceeds processor max_action_horizon {processor.max_action_horizon}"
        )
    cam_keys = list(processor.camera_keys or ())

    with Engine(
        str(resolved_dir),
        num_streams=1,
        slow_devices=[0],
        fast_devices=[0],
        fast_precision="bf16",
        max_slice_ms=float("inf"),
        rtc_inpaint=False,
        prompt=samples[0]["prompt"],
        model_kwargs=model_kw or None,
    ) as engine:
        slow_shape = engine.slow_obs_shape
        fast_shape = engine.fast_obs_shape
        assert engine._fast_spec is not None
        fast_is_noise = bool(engine._fast_spec.fast_obs_is_noise)
        stg0 = engine._slow_stage0_for_stream(0)
        slow_accepts_state = bool(processor.slow_state_input or getattr(stg0, "accepts_slow_state", False))

        def _fmt_obs(s: Dict[str, Any]) -> Dict[str, Any]:
            if cam_keys:
                return {
                    "images": _route_two_cameras(cam_keys, s["scene_rgb"], s["wrist_rgb"]),
                    "state": s["state"],
                    "prompt": s["prompt"],
                }
            return {
                "observation/image": s["scene_rgb"],
                "observation/wrist_image": s["wrist_rgb"],
                "state": s["state"],
                "prompt": s["prompt"],
            }

        def _sync_e2e(s: Dict[str, Any], fixed_noise: Optional[torch.Tensor] = None) -> torch.Tensor:
            p = processor.preprocess_observation(
                _fmt_obs(s), slow_obs_shape=slow_shape, fast_obs_shape=fast_shape, fast_obs_is_noise=fast_is_noise
            )
            assert p.slow_obs is not None
            if fixed_noise is not None:
                f_in = fixed_noise
            elif p.fast_obs is not None:
                f_in = p.fast_obs.to(device="cuda:0", dtype=torch.bfloat16).unsqueeze(0)
            else:
                f_in = None
            st_arg = [p.norm_state] if (slow_accepts_state and p.norm_state is not None) else None
            raw = engine.infer_batch(
                p.slow_obs.unsqueeze(0),
                f_in,
                prompts=[p.prompt],
                states=st_arg,
                stream_ids=[0],
                wait_slow=True,
                cpu=True,
            )[0]
            return processor.postprocess_actions(raw, horizon=eff_h, context=p.context).float()

        duort_acts: List[torch.Tensor] = []
        for i, s in enumerate(samples):
            if fast_is_noise:
                g = torch.Generator(device="cpu").manual_seed(2026 + i)
                noise = torch.randn((1, *fast_shape), generator=g, dtype=torch.float32).to("cuda:0", torch.bfloat16)
            else:
                noise = None
            duort_acts.append(_sync_e2e(s, fixed_noise=noise))

        for w in range(warmup):
            _ = _sync_e2e(samples[w % len(samples)])
        torch.cuda.reset_peak_memory_stats(0)

        lats_ms: List[float] = []
        for it in range(iters):
            s = samples[it % len(samples)]
            t0 = time.perf_counter()
            _ = _sync_e2e(s)
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
        sync_peak_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    g_range = processor.action_gripper_range
    g_thresh = 0.5 * (float(g_range[0]) + float(g_range[1])) if g_range is not None else 0.0
    cos_sims: List[float] = []
    maes: List[float] = []
    max_diffs: List[float] = []
    up_demo_maes: List[float] = []
    duo_demo_maes: List[float] = []
    grip_match = 0
    grip_tot = 0

    for i, duo_t in enumerate(duort_acts):
        up_t = torch.from_numpy(upstream_acts[i]).float()
        if duo_t.shape != up_t.shape:
            raise ValueError(f"Action shape mismatch between DuoRT {tuple(duo_t.shape)} and upstream {tuple(up_t.shape)}")
        gt_t = torch.from_numpy(samples[i]["gt_actions"][: duo_t.size(0)]).float()
        if duo_t.ndim != 2 or duo_t.shape != gt_t.shape:
            raise ValueError(
                f"Expected 2D action chunk matching LIBERO demo shape {tuple(gt_t.shape)}, got {tuple(duo_t.shape)}"
            )
        cos = F.cosine_similarity(duo_t.flatten(), up_t.flatten(), dim=0).item()
        diff = (duo_t - up_t).abs()
        cos_sims.append(cos)
        maes.append(float(diff.mean().item()))
        max_diffs.append(float(diff.max().item()))
        g_up = up_t[:, -1] >= g_thresh
        g_duo = duo_t[:, -1] >= g_thresh
        grip_match += int((g_up == g_duo).sum().item())
        grip_tot += int(g_up.numel())

        up_cmp = up_t.clone()
        duo_cmp = duo_t.clone()
        if g_range == (0.0, 1.0):
            up_cmp[:, -1] = 1.0 - 2.0 * up_cmp[:, -1]
            duo_cmp[:, -1] = 1.0 - 2.0 * duo_cmp[:, -1]
        up_demo_maes.append(float((up_cmp - gt_t).abs().mean().item()))
        duo_demo_maes.append(float((duo_cmp - gt_t).abs().mean().item()))

    with tempfile.NamedTemporaryFile(prefix="duort_async_", suffix=".json", delete=False) as tf:
        tmp_async = Path(tf.name)
    try:
        pkg_root = str(Path(duort.__file__).resolve().parents[1])
        cmd = [
            sys.executable,
            "-c",
            "import sys; r = sys.argv.pop(1); sys.path = [r] + [p for p in sys.path if p not in ('', r)]; from duort.bench import main; main()",
            pkg_root,
            "--model",
            str(resolved_dir),
            "--streams",
            async_streams,
            "--duration",
            "5.0",
            "--slow-hz",
            "2.0",
            "--fast-hz",
            "20.0",
            "--deadline-ms",
            "35.0",
            "--max-slice-ms",
            str(max_slice_ms),
            "--slow-batch-size",
            "1",
            "--precision",
            "bf16",
            "--out-json",
            str(tmp_async),
        ]
        if embodiment_tag is not None:
            cmd.extend(["--embodiment-tag", embodiment_tag])
        subprocess.run(cmd, check=True)
        async_rows = json.loads(tmp_async.read_text(encoding="utf-8"))["results"]
    finally:
        tmp_async.unlink(missing_ok=True)
    if not async_rows:
        raise RuntimeError("duort.bench returned zero async stream results")

    p50 = _pct(lats_ms, 50.0)
    res = {
        "dataset_parquet": ep_rel,
        "duort_sync_b1": {
            "warmup": warmup,
            "iters": iters,
            "mean_ms": round(sum(lats_ms) / len(lats_ms), 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(_pct(lats_ms, 95.0), 2),
            "p99_ms": round(_pct(lats_ms, 99.0), 2),
            "replan_hz": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
            "peak_cuda_gb": sync_peak_gb,
        },
        "duort_async_sweeps": async_rows,
        "parity_vs_official_upstream": {
            "action_shape": list(duort_acts[0].shape),
            "per_sample_cosine_similarity": [round(c, 6) for c in cos_sims],
            "mean_cosine_similarity": round(sum(cos_sims) / len(cos_sims), 6),
            "min_cosine_similarity": round(min(cos_sims), 6),
            "mean_mae": round(sum(maes) / len(maes), 6),
            "max_abs_error": round(max(max_diffs), 6),
            "gripper_sign_agreement_pct": round(100.0 * grip_match / max(1, grip_tot), 2),
            "official_upstream_demo_mae": round(sum(up_demo_maes) / len(up_demo_maes), 6),
            "duort_demo_mae": round(sum(duo_demo_maes) / len(duo_demo_maes), 6),
        },
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    if args.action_horizon < 1:
        raise ValueError(f"--action-horizon must be >= 1, got {args.action_horizon}")
    if args.episode_index < 0:
        raise ValueError(f"--episode-index must be >= 0, got {args.episode_index}")
    if args.num_samples < 1:
        raise ValueError(f"--num-samples must be >= 1, got {args.num_samples}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.iters < 1:
        raise ValueError(f"--iters must be >= 1, got {args.iters}")
    if not (math.isfinite(args.max_slice_ms) and args.max_slice_ms > 0.0):
        raise ValueError(f"--max-slice-ms must be finite and > 0, got {args.max_slice_ms}")
    parsed_streams = [int(x.strip()) for x in args.async_streams.split(",") if x.strip()]
    if not parsed_streams or any(s < 1 for s in parsed_streams):
        raise ValueError(f"--async-streams must contain positive integers, got {args.async_streams!r}")

    duo_py = args.duort_python
    script_path = str(Path(__file__).resolve())

    with tempfile.TemporaryDirectory(prefix="orin_upstream_cmp_") as td:
        td_p = Path(td)
        probe_j = td_p / "probe.json"
        probe_cmd = [
            duo_py,
            script_path,
            "--model",
            args.model,
            "--action-horizon",
            str(args.action_horizon),
            "--_worker",
            "probe",
            "--_out",
            str(probe_j),
        ]
        if args.embodiment_tag is not None:
            probe_cmd.extend(["--embodiment-tag", args.embodiment_tag])
        subprocess.run(probe_cmd, check=True)
        probe = json.loads(probe_j.read_text(encoding="utf-8"))
        is_groot = probe["family"] == "gr00t"
        resolved_ckpt_dir = str(probe["ckpt_dir"])
        resolved_emb = probe["embodiment_tag"] if probe["embodiment_tag"] is not None else args.embodiment_tag

        up_py = args.groot_python if is_groot else args.lerobot_python
        worker_kind = "groot" if is_groot else "lerobot"

        samples_npz = td_p / "libero_samples.npz"
        _save_real_libero_samples_npz(args.episode_index, args.num_samples, args.action_horizon, samples_npz)
        npz_p = td_p / "upstream_actions.npz"
        eager_j = td_p / "upstream_eager.json"
        comp_j = td_p / "upstream_compile.json"
        duo_j = td_p / "duort.json"

        base_flags = [
            script_path,
            "--model",
            args.model,
            "--_ckpt-dir",
            resolved_ckpt_dir,
            "--action-horizon",
            str(args.action_horizon),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--_samples-npz",
            str(samples_npz),
        ]
        if resolved_emb is not None:
            base_flags.extend(["--embodiment-tag", str(resolved_emb)])

        print(f"[1/3] Running official upstream ({worker_kind}) PyTorch BF16 Eager...", flush=True)
        subprocess.run(
            [up_py, *base_flags, "--_worker", f"{worker_kind}_eager", "--_npz", str(npz_p), "--_out", str(eager_j)],
            check=True,
        )

        up_comp: Optional[Dict[str, Any]] = None
        if not args.skip_compile:
            print(f"[2/3] Running official upstream ({worker_kind}) torch.compile BF16...", flush=True)
            subprocess.run(
                [
                    up_py,
                    *base_flags,
                    "--_worker",
                    f"{worker_kind}_compile",
                    "--_npz",
                    str(npz_p),
                    "--_out",
                    str(comp_j),
                ],
                check=True,
            )
            up_comp = json.loads(comp_j.read_text(encoding="utf-8"))
        else:
            print("[2/3] Skipping upstream torch.compile (--skip-compile)...", flush=True)

        print("[3/3] Running DuoRT BF16 (Sync B=1, Parity vs. Official Upstream, and Dual-Rate Async)...", flush=True)
        duo_cmd = [
            duo_py,
            *base_flags,
            "--max-slice-ms",
            str(args.max_slice_ms),
            "--async-streams",
            args.async_streams,
            "--_worker",
            "duort",
            "--_npz",
            str(npz_p),
            "--_out",
            str(duo_j),
        ]
        subprocess.run(duo_cmd, check=True)

        up_eager = json.loads(eager_j.read_text(encoding="utf-8"))
        duo_res = json.loads(duo_j.read_text(encoding="utf-8"))

    parity = duo_res["parity_vs_official_upstream"]
    passed = bool(
        parity["mean_cosine_similarity"] >= 0.995
        and parity["min_cosine_similarity"] >= 0.985
        and parity["gripper_sign_agreement_pct"] >= 98.0
    )
    first_async = duo_res["duort_async_sweeps"][0]
    first_s = int(first_async["streams"])
    return {
        "model": args.model,
        "episode_index": args.episode_index,
        "num_samples": args.num_samples,
        "dataset_parquet": duo_res["dataset_parquet"],
        "official_upstream_eager": up_eager,
        "official_upstream_compile": up_comp,
        "duort_sync_b1": duo_res["duort_sync_b1"],
        "duort_async_sweeps": duo_res["duort_async_sweeps"],
        "parity_vs_official_upstream": parity,
        "speedup_sync_vs_official_eager": round(up_eager["p50_ms"] / duo_res["duort_sync_b1"]["p50_ms"], 2),
        f"speedup_async{first_s}_vs_official_eager": round(up_eager["p50_ms"] / first_async["chunk_p50_ms"], 2),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DuoRT against official upstream VLA baselines on Jetson Orin")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--embodiment-tag", default=None, type=str)
    parser.add_argument("--action-horizon", default=10, type=int)
    parser.add_argument("--episode-index", default=813, type=int)
    parser.add_argument("--num-samples", default=8, type=int)
    parser.add_argument("--max-slice-ms", default=3.0, type=float)
    parser.add_argument("--async-streams", default="1,4", type=str)
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--iters", default=50, type=int)
    parser.add_argument("--skip-compile", action="store_true", help="Skip upstream torch.compile sweep")
    parser.add_argument("--out-json", default=None, type=str)
    parser.add_argument("--duort-python", default="/opt/venv/bin/python", type=str)
    parser.add_argument("--lerobot-python", default="/opt/lerobot-venv/bin/python", type=str)
    parser.add_argument("--groot-python", default="/opt/groot-venv/bin/python", type=str)
    parser.add_argument("--_worker", default=None, type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_ckpt-dir", default=None, type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_samples-npz", default=None, type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_npz", default=None, type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_out", default=None, type=str, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker is not None:
        assert args._out is not None
        out_p = Path(args._out)
        if args._worker == "probe":
            _probe_checkpoint(args.model, args.embodiment_tag, args.action_horizon, out_p)
            return
        assert args._npz is not None and args._samples_npz is not None and args._ckpt_dir is not None
        ckpt_p = Path(args._ckpt_dir)
        samples_p = Path(args._samples_npz)
        npz_p = Path(args._npz)
        if args._worker in ("lerobot_eager", "lerobot_compile"):
            _worker_lerobot(
                args.model,
                ckpt_dir=ckpt_p,
                action_horizon=args.action_horizon,
                samples_npz=samples_p,
                use_compile=(args._worker == "lerobot_compile"),
                warmup=args.warmup,
                iters=args.iters,
                out_npz=npz_p,
                out_json=out_p,
            )
        elif args._worker in ("groot_eager", "groot_compile"):
            _worker_groot(
                args.model,
                ckpt_dir=ckpt_p,
                embodiment_tag=args.embodiment_tag,
                action_horizon=args.action_horizon,
                samples_npz=samples_p,
                use_compile=(args._worker == "groot_compile"),
                warmup=args.warmup,
                iters=args.iters,
                out_npz=npz_p,
                out_json=out_p,
            )
        elif args._worker == "duort":
            _worker_duort(
                ckpt_p,
                embodiment_tag=args.embodiment_tag,
                action_horizon=args.action_horizon,
                samples_npz=samples_p,
                max_slice_ms=args.max_slice_ms,
                async_streams=args.async_streams,
                warmup=args.warmup,
                iters=args.iters,
                upstream_npz=npz_p,
                out_json=out_p,
            )
        else:
            raise ValueError(f"Unknown internal worker {args._worker!r}")
        return

    if not args.out_json:
        raise ValueError("--out-json is required")
    payload = run_comparison(args)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["passed"]:
        raise RuntimeError(f"Official-upstream parity check failed for {args.model}")


if __name__ == "__main__":
    main()
