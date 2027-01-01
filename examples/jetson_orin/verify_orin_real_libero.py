"""End-to-end real LIBERO trajectory parity, WebSocket serve, and latency verification on Jetson AGX Orin."""

from __future__ import annotations

import argparse
import asyncio
import gc
import io
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = Path(__file__).resolve().parent
# Keep installed site-packages (with compiled _duort_C) ahead of any uncompiled git checkout at _REPO_ROOT.
sys.path = [p for p in sys.path if p not in ("", str(_REPO_ROOT), str(_SCRIPT_DIR))]
sys.path.append(str(_REPO_ROOT))

from huggingface_hub import hf_hub_download
import msgpack
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import websockets

from benchmarks.baselines import eager_reference_forward
import duort
from duort.channel import Engine
from duort.models.base import ModelRegistry
from duort.models.hub import resolve_checkpoint
from duort.serve import DuoRTPolicyServer, make_msgpack_codec


def _pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((q / 100.0) * len(s))) - 1))
    return float(s[idx])


def _obs_to_bf16(obs: torch.Tensor, dev: torch.device) -> torch.Tensor:
    if obs.dtype == torch.uint8:
        return obs.to(device=dev, dtype=torch.bfloat16).mul_(1.0 / 255.0).contiguous()
    return obs.to(device=dev, dtype=torch.bfloat16).contiguous()


def _decode_parquet_image(cell: Any) -> np.ndarray:
    raw_bytes = cell["bytes"] if isinstance(cell, dict) and "bytes" in cell else cell
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_real_libero_episode_samples(
    *,
    dataset_repo: str = "physical-intelligence/libero",
    episode_index: int = 813,
    num_samples: int = 8,
    max_horizon: int = 16,
) -> Tuple[str, List[Dict[str, Any]]]:
    chunk_idx = episode_index // 1000
    ep_rel = f"data/chunk-{chunk_idx:03d}/episode_{episode_index:06d}.parquet"
    pq_path = hf_hub_download(repo_id=dataset_repo, filename=ep_rel, repo_type="dataset")
    tasks_path = hf_hub_download(repo_id=dataset_repo, filename="meta/tasks.jsonl", repo_type="dataset")

    task_map: Dict[int, str] = {}
    for ln in Path(tasks_path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            task_map[int(row["task_index"])] = str(row["task"])

    tbl = pq.read_table(pq_path)
    n_rows = tbl.num_rows
    usable = max(1, n_rows - max_horizon)
    indices = [min(usable - 1, int(round(i * (usable - 1) / max(1, num_samples - 1)))) for i in range(num_samples)]

    img_col = tbl["image"].to_pylist()
    wrist_col = tbl["wrist_image"].to_pylist()
    state_col = tbl["state"].to_pylist()
    act_col = tbl["actions"].to_pylist()
    t_idx = int(tbl["task_index"][0].as_py())
    prompt = task_map[t_idx]

    samples: List[Dict[str, Any]] = []
    for idx in indices:
        gt_chunk = np.asarray(act_col[idx : idx + max_horizon], dtype=np.float32)
        samples.append(
            {
                "frame_index": int(idx),
                "scene_rgb": _decode_parquet_image(img_col[idx]),
                "wrist_rgb": _decode_parquet_image(wrist_col[idx]),
                "state": np.asarray(state_col[idx], dtype=np.float32),
                "prompt": prompt,
                "gt_actions": gt_chunk,
            }
        )
    return ep_rel, samples


def _format_obs_for_processor(
    sample: Dict[str, Any],
    *,
    num_cams: int,
    camera_keys: Tuple[str, ...],
) -> Dict[str, Any]:
    cam_names = list(camera_keys[:num_cams]) if camera_keys else []
    while len(cam_names) < num_cams:
        cam_names.append("image" if len(cam_names) == 0 else f"wrist_image_{len(cam_names)}")

    imgs: Dict[str, np.ndarray] = {}
    has_explicit_wrist = any(
        "wrist" in k.lower() or "hand" in k.lower() or "eye_in_hand" in k.lower() for k in cam_names
    )
    for idx, k in enumerate(cam_names):
        if has_explicit_wrist:
            is_wrist = "wrist" in k.lower() or "hand" in k.lower() or "eye_in_hand" in k.lower()
        else:
            is_wrist = idx >= 1
        imgs[k] = sample["wrist_rgb"] if is_wrist else sample["scene_rgb"]

    return {
        "images": imgs,
        "state": sample["state"].astype(np.float32),
        "prompt": sample["prompt"],
    }


def _verify_ws_roundtrip(
    engine: Engine,
    *,
    model_id: str,
    processor: Any,
    action_horizon: int,
    sample_obs: Dict[str, Any],
    port: int,
) -> Dict[str, Any]:
    packer_cls, unpackb = make_msgpack_codec(msgpack, np)
    server = DuoRTPolicyServer(
        engine,
        model_id=model_id,
        processor=processor,
        action_horizon=action_horizon,
        mode="sync",
        host="127.0.0.1",
        port=port,
    )

    async def _exercise() -> Dict[str, Any]:
        srv_task = asyncio.create_task(server.run())
        try:
            ws_conn = None
            for attempt in range(50):
                try:
                    ws_conn = await websockets.connect(f"ws://127.0.0.1:{port}", max_size=None)
                    break
                except OSError:
                    if attempt == 49:
                        raise
                    await asyncio.sleep(0.05)
            assert ws_conn is not None
            async with ws_conn as ws:
                meta = unpackb(await ws.recv())
                packer = packer_cls()
                await ws.send(packer.pack(sample_obs))
                _ = unpackb(await ws.recv())
                rts_ms: List[float] = []
                last_act = None
                for _ in range(5):
                    t0 = time.perf_counter()
                    await ws.send(packer.pack(sample_obs))
                    resp = unpackb(await ws.recv())
                    rts_ms.append((time.perf_counter() - t0) * 1000.0)
                    last_act = resp["actions"]
                assert last_act is not None
                return {
                    "metadata": meta,
                    "action_shape": list(last_act.shape),
                    "finite": bool(np.isfinite(last_act).all()),
                    "ws_roundtrip_p50_ms": round(_pct(rts_ms, 50.0), 2),
                }
        finally:
            srv_task.cancel()
            try:
                await srv_task
            except asyncio.CancelledError:
                pass

    return asyncio.run(_exercise())


def verify_model(
    model_id: str,
    *,
    embodiment_tag: Optional[str],
    action_horizon: int,
    episode_index: int,
    num_samples: int,
    max_slice_ms: float,
    async_streams: List[int],
) -> Dict[str, Any]:
    torch.cuda.init()
    ep_rel, raw_samples = load_real_libero_episode_samples(
        episode_index=episode_index,
        num_samples=num_samples,
        max_horizon=action_horizon,
    )

    cfg, ckpt_dir = resolve_checkpoint(model_id)
    processor = ModelRegistry.build_processor(ckpt_dir, config=cfg, embodiment_tag=embodiment_tag)
    model_kw = dict(processor.model_init_kwargs())

    dep = ModelRegistry.build_for_engine(
        str(ckpt_dir),
        slow_devices=[[0]],
        fast_devices=[0],
        fast_precision="bf16",
        prompt=raw_samples[0]["prompt"],
        **model_kw,
    )
    dev = torch.device("cuda:0")
    slow_shape = dep.slow_obs_shape
    fast_shape = dep.fast_obs_shape
    fast_is_noise = bool(dep.fast_shards[0].fast_obs_is_noise)
    stg0 = dep.slow_replicas[0][0]
    slow_accepts_state = bool(processor.slow_state_input or getattr(stg0, "accepts_slow_state", False))
    num_cams = int(slow_shape[0]) if len(slow_shape) == 4 else 1

    obs_list = [
        _format_obs_for_processor(
            s,
            num_cams=num_cams,
            camera_keys=tuple(processor.camera_keys or ()),
        )
        for s in raw_samples
    ]
    procs_a = [
        processor.preprocess_observation(
            o, slow_obs_shape=slow_shape, fast_obs_shape=fast_shape, fast_obs_is_noise=fast_is_noise
        )
        for o in obs_list
    ]
    procs_b = [
        processor.preprocess_observation(
            o, slow_obs_shape=slow_shape, fast_obs_shape=fast_shape, fast_obs_is_noise=fast_is_noise
        )
        for o in obs_list
    ]
    matched_inputs = all(
        p1.slow_obs is not None
        and p2.slow_obs is not None
        and torch.equal(p1.slow_obs, p2.slow_obs)
        and ((p1.fast_obs is None and p2.fast_obs is None) or torch.equal(p1.fast_obs, p2.fast_obs))
        for p1, p2 in zip(procs_a, procs_b)
    )

    fixed_fast: List[torch.Tensor] = []
    for i, p in enumerate(procs_a):
        if p.fast_obs is not None:
            fixed_fast.append(_obs_to_bf16(p.fast_obs, dev))
        else:
            g = torch.Generator(device="cpu").manual_seed(2026 + i)
            fixed_fast.append(torch.randn(fast_shape, generator=g, dtype=torch.float32).to(dev, torch.bfloat16))

    eff_h = action_horizon
    if processor.max_action_horizon is not None:
        eff_h = min(int(eff_h), int(processor.max_action_horizon))

    pref_zero = torch.zeros((1, 0, dep.action_dim), dtype=torch.bfloat16, device=dev)
    pref_false = torch.zeros((1,), dtype=torch.bool, device=dev)
    fh0_reset = getattr(dep.fast_shards[0], "reset_episode", None)
    has_recurrent_state = callable(fh0_reset)

    def _run_eager_one(idx: int) -> torch.Tensor:
        p = procs_a[idx]
        assert p.slow_obs is not None
        if slow_accepts_state and p.norm_state is not None:
            stg0.set_prompt(p.prompt, state=p.norm_state)
        else:
            stg0.set_prompt(p.prompt)
        s_in = _obs_to_bf16(p.slow_obs, dev).unsqueeze(0)
        with torch.inference_mode():
            raw_c = eager_reference_forward(
                dep.slow_replicas[0],
                dep.fast_shards[0],
                dep.channel,
                s_in,
                fixed_fast[idx].unsqueeze(0),
                pref_zero,
                prefix_valid=pref_false,
            )
        out = processor.postprocess_actions(raw_c[0].detach().float().cpu(), horizon=eff_h, context=p.context)
        torch.cuda.synchronize(0)
        return out

    for _ in range(3):
        _ = _run_eager_one(0)
    eager_decoded: List[torch.Tensor] = []
    eager_lats_ms: List[float] = []
    for i in range(num_samples):
        if callable(fh0_reset):
            fh0_reset()
        t0 = time.perf_counter()
        eager_decoded.append(_run_eager_one(i))
        eager_lats_ms.append((time.perf_counter() - t0) * 1000.0)

    del dep
    gc.collect()
    torch.cuda.empty_cache()

    g_range = processor.action_gripper_range
    g_thresh = 0.5 * (float(g_range[0]) + float(g_range[1])) if g_range is not None else 0.0

    cos_sims: List[float] = []
    maes: List[float] = []
    max_abs_diffs: List[float] = []
    eager_demo_maes: List[float] = []
    duort_demo_maes: List[float] = []
    eager_demo_mses: List[float] = []
    duort_demo_mses: List[float] = []
    gripper_matches = 0
    gripper_total = 0
    duort_sync_lats_ms: List[float] = []

    with Engine(
        str(ckpt_dir),
        num_streams=2,
        slow_devices=[0],
        fast_devices=[0],
        fast_precision="bf16",
        max_slice_ms=float("inf"),
        rtc_inpaint=False,
        prompt=raw_samples[0]["prompt"],
        model_kwargs=model_kw or None,
    ) as engine:
        p0 = procs_b[0]
        assert p0.slow_obs is not None
        st0 = [p0.norm_state] if (slow_accepts_state and p0.norm_state is not None) else None
        for _ in range(5):
            _ = engine.infer_batch(
                p0.slow_obs.unsqueeze(0),
                fixed_fast[0].unsqueeze(0),
                prompts=[p0.prompt],
                states=st0,
                stream_ids=[0],
                wait_slow=True,
                cpu=True,
            )

        for i, p in enumerate(procs_b):
            assert p.slow_obs is not None
            if has_recurrent_state:
                engine.reset()
            states_arg = [p.norm_state] if (slow_accepts_state and p.norm_state is not None) else None
            t0 = time.perf_counter()
            duort_raw = engine.infer_batch(
                p.slow_obs.unsqueeze(0),
                fixed_fast[i].unsqueeze(0),
                prompts=[p.prompt],
                states=states_arg,
                stream_ids=[0],
                wait_slow=True,
                cpu=True,
            )[0]
            duort_dec = processor.postprocess_actions(duort_raw, horizon=eff_h, context=p.context)
            duort_sync_lats_ms.append((time.perf_counter() - t0) * 1000.0)

            ref_dec = eager_decoded[i]
            cos = F.cosine_similarity(duort_dec.flatten().float(), ref_dec.flatten().float(), dim=0).item()
            diff = (duort_dec.float() - ref_dec.float()).abs()
            cos_sims.append(cos)
            maes.append(float(diff.mean().item()))
            max_abs_diffs.append(float(diff.max().item()))

            g_ref = ref_dec[:, -1] >= g_thresh
            g_duo = duort_dec[:, -1] >= g_thresh
            gripper_matches += int((g_ref == g_duo).sum().item())
            gripper_total += int(g_ref.numel())

            gt_t = torch.from_numpy(raw_samples[i]["gt_actions"][: duort_dec.size(0)]).float()
            if duort_dec.size(-1) != gt_t.size(-1):
                raise ValueError(
                    f"Real-LIBERO ground truth expects 7-DoF actions, got decoded shape {tuple(duort_dec.shape)} "
                    f"for checkpoint {model_id!r}"
                )
            ref_cmp = ref_dec[: gt_t.size(0)].float().clone()
            duo_cmp = duort_dec[: gt_t.size(0)].float().clone()
            if g_range == (0.0, 1.0):
                ref_cmp[:, -1] = 1.0 - 2.0 * ref_cmp[:, -1]
                duo_cmp[:, -1] = 1.0 - 2.0 * duo_cmp[:, -1]
            eager_demo_maes.append(float((ref_cmp - gt_t).abs().mean().item()))
            duort_demo_maes.append(float((duo_cmp - gt_t).abs().mean().item()))
            eager_demo_mses.append(float(((ref_cmp - gt_t) ** 2).mean().item()))
            duort_demo_mses.append(float(((duo_cmp - gt_t) ** 2).mean().item()))

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        ws_res = _verify_ws_roundtrip(
            engine,
            model_id=model_id,
            processor=processor,
            action_horizon=eff_h,
            sample_obs=obs_list[0],
            port=port,
        )

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    with tempfile.NamedTemporaryFile(prefix="container_async_", suffix=".json", delete=False) as tf:
        tmp_async = Path(tf.name)
    try:
        pkg_root = str(Path(duort.__file__).resolve().parents[1])
        bench_cmd = [
            sys.executable,
            "-c",
            "import sys; r = sys.argv.pop(1); sys.path = [r] + [p for p in sys.path if p not in ('', r)]; from duort.bench import main; main()",
            pkg_root,
            "--model",
            model_id,
            "--streams",
            ",".join(str(n) for n in async_streams),
            "--duration",
            "4.0",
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
            bench_cmd.extend(["--embodiment-tag", embodiment_tag])
        subprocess.run(bench_cmd, check=True)
        async_rows = json.loads(tmp_async.read_text(encoding="utf-8"))["results"]
    finally:
        tmp_async.unlink(missing_ok=True)

    mean_cos = sum(cos_sims) / len(cos_sims)
    min_cos = min(cos_sims)
    gripper_pct = 100.0 * gripper_matches / max(1, gripper_total)
    return {
        "model": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "precision": "bf16",
        "real_dataset": {
            "repo": "physical-intelligence/libero",
            "parquet_file": ep_rel,
            "episode_index": episode_index,
            "task_prompt": raw_samples[0]["prompt"],
            "frame_indices": [s["frame_index"] for s in raw_samples],
            "matched_processed_inputs": matched_inputs,
        },
        "parity_vs_eager": {
            "action_shape": list(eager_decoded[0].shape),
            "gripper_threshold": g_thresh,
            "per_sample_cosine_similarity": [round(c, 6) for c in cos_sims],
            "mean_cosine_similarity": round(mean_cos, 6),
            "min_cosine_similarity": round(min_cos, 6),
            "mean_mae": round(sum(maes) / len(maes), 6),
            "max_abs_error": round(max(max_abs_diffs), 6),
            "gripper_sign_agreement_pct": round(gripper_pct, 2),
        },
        "trajectory_vs_recorded_demo": {
            "eager_avg_mae": round(sum(eager_demo_maes) / len(eager_demo_maes), 6),
            "duort_avg_mae": round(sum(duort_demo_maes) / len(duort_demo_maes), 6),
            "eager_avg_mse": round(sum(eager_demo_mses) / len(eager_demo_mses), 6),
            "duort_avg_mse": round(sum(duort_demo_mses) / len(duort_demo_mses), 6),
        },
        "latency_on_real_frames": {
            "eager_sync_p50_ms": round(_pct(eager_lats_ms, 50.0), 2),
            "duort_sync_b1_p50_ms": round(_pct(duort_sync_lats_ms, 50.0), 2),
            "duort_async_sweeps": async_rows,
        },
        "websocket_e2e_real_frame": ws_res,
        "passed": bool(
            matched_inputs and mean_cos >= 0.999 and min_cos >= 0.990 and gripper_pct >= 99.0 and ws_res["finite"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-LIBERO trajectory verification on Jetson AGX Orin")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--embodiment-tag", default=None, type=str)
    parser.add_argument("--action-horizon", default=10, type=int)
    parser.add_argument("--episode-index", default=813, type=int)
    parser.add_argument("--num-samples", default=8, type=int)
    parser.add_argument("--max-slice-ms", default=3.0, type=float)
    parser.add_argument("--async-streams", default="1,4", type=str)
    parser.add_argument("--out-json", required=True, type=str)
    args = parser.parse_args()
    if args.action_horizon < 1:
        raise ValueError(f"--action-horizon must be >= 1, got {args.action_horizon}")
    if args.num_samples < 1:
        raise ValueError(f"--num-samples must be >= 1, got {args.num_samples}")

    streams = [int(x.strip()) for x in args.async_streams.split(",") if x.strip()]
    if not streams or any(n < 1 for n in streams):
        raise ValueError(f"--async-streams must contain positive integers, got {args.async_streams!r}")
    payload = verify_model(
        args.model,
        embodiment_tag=args.embodiment_tag,
        action_horizon=args.action_horizon,
        episode_index=args.episode_index,
        num_samples=args.num_samples,
        max_slice_ms=args.max_slice_ms,
        async_streams=streams,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["passed"]:
        raise RuntimeError(f"Real-LIBERO verification failed for {args.model}")


if __name__ == "__main__":
    main()
