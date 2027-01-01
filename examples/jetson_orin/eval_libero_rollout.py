"""Closed-loop headless EGL MuJoCo LIBERO rollout evaluation on Jetson AGX Orin.

Evaluates task success rates on fixed LIBERO initial states (`libero_object`, 10 tasks)
comparing Official Upstream PyTorch (`NVIDIA/Isaac-GR00T` or `HuggingFace LeRobot`)
against DuoRT (`duort serve` msgpack-over-WebSocket policy server).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import gc
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import msgpack
import numpy as np


def _make_msgpack_codec():
    def _pack_array(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {b"__ndarray__": True, b"data": arr.tobytes(), b"dtype": arr.dtype.str, b"shape": arr.shape}
        if isinstance(obj, np.generic):
            return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
        return obj

    def _unpack_array(obj: Any) -> Any:
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    return functools.partial(msgpack.Packer, default=_pack_array), functools.partial(
        msgpack.unpackb, object_hook=_unpack_array
    )


def _route_two_cameras(keys: List[str], scene: Any, wrist: Any) -> Dict[str, Any]:
    if len(keys) != 2:
        raise ValueError(f"Expected exactly 2 camera keys for 2-camera LIBERO evaluation, got {keys}")
    is_w = [("wrist" in k.lower() or "hand" in k.lower()) for k in keys]
    if sum(is_w) == 1:
        return {keys[0]: wrist if is_w[0] else scene, keys[1]: wrist if is_w[1] else scene}
    if sum(is_w) == 2:
        raise ValueError(f"Ambiguous 2-camera wrist assignment: both keys match wrist/hand in {keys}")
    return {keys[0]: scene, keys[1]: wrist}


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(1.0 - q[3] * q[3]))
    if den < 1e-10:
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _extract_libero_obs(raw_obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scene = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
    wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8)
    xyz = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32)
    rpy = _quat2axisangle(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32))
    grip = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)
    state = np.concatenate([xyz, rpy, grip], axis=0).astype(np.float32)
    return scene, wrist, state


def _to_robosuite_action(act7: np.ndarray, *, gripper_zero_one: bool) -> np.ndarray:
    out = np.asarray(act7, dtype=np.float32).copy()
    if out.shape != (7,):
        raise ValueError(f"Expected 7-DoF LIBERO action vector, got shape {out.shape}")
    if gripper_zero_one:
        g = 2.0 * out[-1] - 1.0
        out[-1] = -float(np.sign(g)) if g != 0.0 else 1.0
    return out


def _probe_checkpoint_metadata(
    duort_python: str, model_spec: str, embodiment_tag: Optional[str]
) -> Dict[str, Any]:
    """Queries DuoRT's ModelRegistry (CPU-only) for checkpoint path, family, camera keys, embodiment, and gripper range."""
    code = (
        "import json, sys; sys.path = [p for p in sys.path if p != '']; "
        "from duort.models.base import ModelRegistry; "
        "from duort.models.hub import resolve_checkpoint; "
        "m = sys.argv[1]; emb = sys.argv[2] or None; "
        "cfg, d = resolve_checkpoint(m); "
        "p = ModelRegistry.build_processor(d, config=cfg, embodiment_tag=emb); "
        "mod = p.__class__.__module__.lower(); "
        "fam = 'gr00t' if '.gr00t' in mod else ('smolvla' if '.smolvla' in mod else ('pi05' if '.pi05' in mod else '')); "
        "cks = list(p.camera_keys or ()); "
        "print(json.dumps({"
        "'family': fam, 'cls': p.__class__.__name__, 'ckpt_dir': str(d.resolve()), "
        "'embodiment_tag': p.embodiment_tag, 'camera_keys': cks, "
        "'expected_num_cameras': p.expected_num_cameras, "
        "'gripper_zero_one': p.action_gripper_range == (0.0, 1.0)}))"
    )
    raw = subprocess.check_output(
        [duort_python, "-c", code, model_spec, embodiment_tag or ""],
        text=True,
    )
    meta = json.loads(raw.strip().splitlines()[-1])
    if not meta["family"]:
        raise ValueError(
            f"Unsupported model family {meta['cls']} for eval_libero_rollout.py (expected SmolVLA, OpenPI pi0.5, or Isaac GR00T)"
        )
    cam_keys = list(meta["camera_keys"])
    if (meta["expected_num_cameras"] not in (None, 2)) or (cam_keys and len(cam_keys) != 2):
        raise ValueError(
            f"2-camera LIBERO evaluation requires a 2-camera checkpoint, got "
            f"expected_num_cameras={meta['expected_num_cameras']}, camera_keys={cam_keys}"
        )
    return meta


def _run_suite_with_policy(
    predict_chunk_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, str, bool], np.ndarray],
    *,
    suite_name: str,
    task_ids: List[int],
    episodes_per_task: int,
    replan_steps: int,
    max_steps: int,
    settle_steps: int,
    seed: int,
    gripper_zero_one: bool,
) -> Dict[str, Any]:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    n_tasks = int(suite.n_tasks)
    for tid in task_ids:
        if tid < 0 or tid >= n_tasks:
            raise ValueError(f"Task index {tid} out of range [0, {n_tasks}) for suite {suite_name!r}")
    dummy_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    per_task: List[Dict[str, Any]] = []
    total_succ = 0
    total_eps = 0
    call_lats_ms: List[float] = []

    for tid in task_ids:
        task = suite.get_task(tid)
        prompt = str(task.language)
        init_states = suite.get_task_init_states(tid)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=256,
            camera_widths=256,
            ignore_done=True,
        )
        task_succ = 0
        try:
            for ep in range(episodes_per_task):
                env.seed(seed + tid * 100 + ep)
                env.reset()
                raw_obs = env.set_init_state(init_states[ep % len(init_states)])
                for _ in range(settle_steps):
                    raw_obs, _, _, _ = env.step(dummy_act)

                step_cnt = 0
                succeeded = False
                while step_cnt < max_steps and not succeeded:
                    scene, wrist, state = _extract_libero_obs(raw_obs)
                    t0 = time.perf_counter()
                    chunk = predict_chunk_fn(scene, wrist, state, prompt, step_cnt == 0)
                    call_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                    if chunk.ndim != 2 or len(chunk) < 1:
                        raise RuntimeError(f"Expected non-empty 2D action chunk from policy, got shape {chunk.shape}")
                    n_exec = min(replan_steps, len(chunk), max_steps - step_cnt)
                    for k in range(n_exec):
                        raw_obs, _, _, _ = env.step(
                            _to_robosuite_action(chunk[k], gripper_zero_one=gripper_zero_one)
                        )
                        step_cnt += 1
                        if env.check_success():
                            succeeded = True
                            break
                if succeeded:
                    task_succ += 1
                total_eps += 1
                print(
                    f"  [task {tid:02d} ep {ep}] {'PASS' if succeeded else 'FAIL'} "
                    f"({step_cnt} steps) - {prompt}",
                    flush=True,
                )
        finally:
            env.close()
        total_succ += task_succ
        per_task.append(
            {
                "task_id": tid,
                "task": prompt,
                "successes": task_succ,
                "episodes": episodes_per_task,
            }
        )

    s_lats = sorted(call_lats_ms)
    p50_ms = s_lats[len(s_lats) // 2] if s_lats else 0.0
    return {
        "suite": suite_name,
        "successes": total_succ,
        "episodes": total_eps,
        "success_rate_pct": round(100.0 * total_succ / max(1, total_eps), 2),
        "policy_call_p50_ms": round(float(p50_ms), 2),
        "per_task": per_task,
    }


def _eval_duort_ws(
    args: argparse.Namespace,
    task_ids: List[int],
    *,
    ckpt_dir: Path,
    embodiment_tag: Optional[str],
    camera_keys: List[str],
    gripper_zero_one: bool,
) -> Dict[str, Any]:
    import websockets

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv_cmd = [
        args.duort_python,
        "-c",
        "import sys; sys.path = [p for p in sys.path if p != '']; from duort.cli import main; main()",
        "serve",
        "--model",
        str(ckpt_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--mode",
        args.duort_mode,
        "--streams",
        "1",
        "--slow-hz",
        "5.0",
        "--fast-hz",
        "20.0",
        "--deadline-ms",
        "35.0",
        "--max-slice-ms",
        str(args.max_slice_ms),
        "--slow-batch-size",
        "1",
        "--precision",
        "bf16",
    ]
    if embodiment_tag is not None:
        srv_cmd.extend(["--embodiment-tag", embodiment_tag])

    packer_cls, unpackb = _make_msgpack_codec()
    uri = f"ws://127.0.0.1:{port}"
    loop = asyncio.new_event_loop()
    ws = None
    proc = subprocess.Popen(srv_cmd)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"duort serve exited prematurely with code {proc.returncode}")
            try:
                ws = loop.run_until_complete(
                    websockets.connect(uri, max_size=None, ping_interval=None, ping_timeout=None)
                )
                break
            except OSError:
                time.sleep(1.0)
        if ws is None:
            raise TimeoutError("Timed out waiting for duort serve on localhost")
        raw_hello = loop.run_until_complete(ws.recv())
        if isinstance(raw_hello, str):
            raise RuntimeError(f"duort serve error during handshake:\n{raw_hello}")
        _ = unpackb(raw_hello)

        def _query(
            scene: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str, is_first_step: bool
        ) -> np.ndarray:
            if camera_keys:
                payload: Dict[str, Any] = {
                    "images": _route_two_cameras(camera_keys, scene, wrist),
                    "state": state,
                    "prompt": prompt,
                }
            else:
                payload = {
                    "observation/image": scene,
                    "observation/wrist_image": wrist,
                    "state": state,
                    "prompt": prompt,
                }
            if is_first_step:
                payload["reset"] = True
            loop.run_until_complete(ws.send(packer_cls().pack(payload)))
            raw_reply = loop.run_until_complete(ws.recv())
            if isinstance(raw_reply, str):
                raise RuntimeError(f"duort serve error:\n{raw_reply}")
            resp = unpackb(raw_reply)
            return np.asarray(resp["actions"], dtype=np.float32)

        res = _run_suite_with_policy(
            _query,
            suite_name=args.suite,
            task_ids=task_ids,
            episodes_per_task=args.episodes_per_task,
            replan_steps=args.replan_steps,
            max_steps=args.max_steps,
            settle_steps=args.settle_steps,
            seed=args.seed,
            gripper_zero_one=gripper_zero_one,
        )
        res["backend"] = f"duort_{args.duort_mode}"
        return res
    finally:
        if ws is not None:
            try:
                loop.run_until_complete(ws.close())
            except Exception:
                pass
        loop.close()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _prepare_lerobot_overlay(src_dir: Path, *, use_compile: bool) -> Tuple[str, str, Path]:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in LeRobot checkpoint {src_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    policy_type = str(raw_cfg.get("type") or raw_cfg.get("model_type") or "").strip().lower()
    if policy_type not in ("smolvla", "pi05"):
        raise ValueError(f"Unsupported LeRobot policy type {policy_type!r} in {cfg_path}")

    overlay = Path(tempfile.mkdtemp(prefix="lerobot_sim_overlay_"))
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


def _eval_upstream_lerobot(
    args: argparse.Namespace, task_ids: List[int], *, ckpt_dir: Path, gripper_zero_one: bool
) -> Dict[str, Any]:
    from lerobot.policies.factory import make_pre_post_processors
    import torch

    ckpt_ref, policy_type, tmp_overlay = _prepare_lerobot_overlay(ckpt_dir, use_compile=False)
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
        raise ValueError(f"Expected exactly 2 active visual features in {args.model}, got {vis_keys}")

    def _query(
        scene: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str, is_first_step: bool
    ) -> np.ndarray:
        if is_first_step:
            policy.reset()
        scene_t = torch.from_numpy(scene).permute(2, 0, 1).float() / 255.0
        wrist_t = torch.from_numpy(wrist).permute(2, 0, 1).float() / 255.0
        obs: Dict[str, Any] = _route_two_cameras(vis_keys, scene_t, wrist_t)
        obs["observation.state"] = torch.from_numpy(state).float()
        obs["task"] = prompt
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            batch = pre(obs)
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.device.type != "cuda":
                    batch[k] = v.to("cuda:0")
            raw_chunk = policy.predict_action_chunk(batch)
            dec = post(raw_chunk)
        torch.cuda.synchronize(0)
        arr = dec.detach().float().cpu().numpy()
        return (arr[0] if arr.ndim == 3 else arr).astype(np.float32)

    try:
        res = _run_suite_with_policy(
            _query,
            suite_name=args.suite,
            task_ids=task_ids,
            episodes_per_task=args.episodes_per_task,
            replan_steps=args.replan_steps,
            max_steps=args.max_steps,
            settle_steps=args.settle_steps,
            seed=args.seed,
            gripper_zero_one=gripper_zero_one,
        )
        res["backend"] = "official_upstream_lerobot"
        return res
    finally:
        del policy, pre, post
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(conn: socket.socket, payload: bytes) -> None:
    conn.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_frame(conn: socket.socket) -> Optional[bytes]:
    hdr = _recv_exact(conn, 4)
    if hdr is None:
        return None
    (size,) = struct.unpack("!I", hdr)
    return _recv_exact(conn, size)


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


def _prepare_groot_overlay(src_dir: Path) -> Path:
    overlay = Path(tempfile.mkdtemp(prefix="groot_sim_overlay_"))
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
                sub_dst = overlay / "processor"
                sub_dst.mkdir(parents=True, exist_ok=True)
                for child in item.iterdir():
                    if child.name == "processor_config.json":
                        pcfg_d = json.loads(child.read_text(encoding="utf-8"))
                        pkw = pcfg_d.get("processor_kwargs")
                        cur_name = pkw.get("model_name") if isinstance(pkw, dict) else None
                        if cur_name in (None, "nvidia/Cosmos-Reason2-2B"):
                            pcfg_d.setdefault("processor_kwargs", {})["model_name"] = "Qwen/Qwen3-VL-2B-Instruct"
                        (sub_dst / child.name).write_text(json.dumps(pcfg_d, indent=2), encoding="utf-8")
                    else:
                        (sub_dst / child.name).symlink_to(child)
            else:
                (overlay / item.name).symlink_to(item)
    except BaseException:
        shutil.rmtree(overlay, ignore_errors=True)
        raise
    return overlay


def _eval_upstream_groot_server_worker(ckpt_dir: Path, embodiment_tag: Optional[str], port: int) -> None:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    import torch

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
        st_slices = _resolve_groot_state_slices(tmp_overlay, str(emb_enum.value), st_keys, 8)
        ac_keys = list(policy.modality_configs["action"].modality_keys)
        lang_key = policy.language_key
    finally:
        shutil.rmtree(tmp_overlay, ignore_errors=True)

    packer_cls, unpackb = _make_msgpack_codec()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        conn, _ = srv.accept()
        with conn:
            _send_frame(conn, packer_cls().pack({"backend": "isaac_gr00t"}))
            while True:
                raw = _recv_frame(conn)
                if raw is None:
                    break
                req = unpackb(raw)
                if req.get("reset") and hasattr(policy, "reset"):
                    policy.reset()
                st = req["state"]
                vid_d = _route_two_cameras(vid_keys, req["scene"][None, None, ...], req["wrist"][None, None, ...])
                obs = {
                    "video": vid_d,
                    "state": {k: st[lo:hi][None, None, :] for k, lo, hi in st_slices},
                    "language": {lang_key: [[req["prompt"]]]},
                }
                act_d, _ = policy.get_action(obs)
                torch.cuda.synchronize(0)
                full = np.concatenate([act_d[k][0] for k in ac_keys], axis=-1).astype(np.float32)
                _send_frame(conn, packer_cls().pack({"actions": full}))


def _eval_upstream_groot(
    args: argparse.Namespace,
    task_ids: List[int],
    *,
    ckpt_dir: Path,
    embodiment_tag: Optional[str],
    gripper_zero_one: bool,
) -> Dict[str, Any]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    worker_cmd = [
        args.groot_python,
        str(Path(__file__).resolve()),
        "--model",
        args.model,
        "--_ckpt-dir",
        str(ckpt_dir),
        "--_groot_server_port",
        str(port),
    ]
    if embodiment_tag is not None:
        worker_cmd.extend(["--embodiment-tag", embodiment_tag])
    packer_cls, unpackb = _make_msgpack_codec()
    proc = subprocess.Popen(worker_cmd)
    try:
        conn: Optional[socket.socket] = None
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"Isaac-GR00T worker exited with code {proc.returncode}")
            try:
                conn = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                conn.settimeout(None)
                break
            except OSError:
                time.sleep(1.0)
        if conn is None:
            raise TimeoutError("Timed out waiting for Isaac-GR00T worker")

        with conn:
            hello = _recv_frame(conn)
            if hello is None:
                raise RuntimeError("Isaac-GR00T worker closed connection during handshake")
            _ = unpackb(hello)

            def _query(
                scene: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str, is_first_step: bool
            ) -> np.ndarray:
                _send_frame(
                    conn,
                    packer_cls().pack(
                        {
                            "scene": scene,
                            "wrist": wrist,
                            "state": state,
                            "prompt": prompt,
                            "reset": bool(is_first_step),
                        }
                    ),
                )
                reply = _recv_frame(conn)
                if reply is None:
                    raise RuntimeError("Isaac-GR00T worker closed connection unexpectedly")
                resp = unpackb(reply)
                return np.asarray(resp["actions"], dtype=np.float32)

            res = _run_suite_with_policy(
                _query,
                suite_name=args.suite,
                task_ids=task_ids,
                episodes_per_task=args.episodes_per_task,
                replan_steps=args.replan_steps,
                max_steps=args.max_steps,
                settle_steps=args.settle_steps,
                seed=args.seed,
                gripper_zero_one=gripper_zero_one,
            )
            res["backend"] = "official_upstream_isaac_gr00t"
            return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop headless LIBERO rollout check on Jetson AGX Orin")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--embodiment-tag", default=None, type=str)
    parser.add_argument("--backend", choices=["duort", "upstream", "both"], default="both")
    parser.add_argument("--duort-mode", choices=["sync", "async"], default="sync")
    parser.add_argument("--suite", default="libero_object", type=str)
    parser.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9", type=str)
    parser.add_argument("--episodes-per-task", default=2, type=int)
    parser.add_argument("--replan-steps", default=5, type=int)
    parser.add_argument("--max-steps", default=300, type=int)
    parser.add_argument("--settle-steps", default=10, type=int)
    parser.add_argument("--max-slice-ms", default=15.0, type=float)
    parser.add_argument("--seed", default=21, type=int)
    parser.add_argument("--out-json", default=None, type=str)
    parser.add_argument("--duort-python", default="/opt/venv/bin/python", type=str)
    parser.add_argument("--groot-python", default="/opt/groot-venv/bin/python", type=str)
    parser.add_argument("--_ckpt-dir", default=None, type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_groot_server_port", default=None, type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._groot_server_port is not None:
        assert args._ckpt_dir is not None
        _eval_upstream_groot_server_worker(Path(args._ckpt_dir), args.embodiment_tag, args._groot_server_port)
        return

    if args.episodes_per_task < 1:
        raise ValueError(f"--episodes-per-task must be >= 1, got {args.episodes_per_task}")
    if args.replan_steps < 1:
        raise ValueError(f"--replan-steps must be >= 1, got {args.replan_steps}")
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")
    if args.settle_steps < 0:
        raise ValueError(f"--settle-steps must be >= 0, got {args.settle_steps}")
    if not (math.isfinite(args.max_slice_ms) and args.max_slice_ms > 0.0):
        raise ValueError(f"--max-slice-ms must be finite and > 0, got {args.max_slice_ms}")

    task_ids = [int(x.strip()) for x in args.tasks.split(",") if x.strip()]
    if not task_ids:
        raise ValueError("--tasks must specify at least one task index")

    meta = _probe_checkpoint_metadata(args.duort_python, args.model, args.embodiment_tag)
    is_groot = meta["family"] == "gr00t"
    resolved_ckpt = Path(meta["ckpt_dir"])
    resolved_emb = meta["embodiment_tag"] if meta["embodiment_tag"] is not None else args.embodiment_tag
    cam_keys = list(meta["camera_keys"])
    gripper_zero_one = bool(meta["gripper_zero_one"])
    out: Dict[str, Any] = {"model": args.model, "suite": args.suite, "tasks": task_ids}

    if args.backend in ("upstream", "both"):
        print(f"[LIBERO] Evaluating official upstream policy for {args.model}...", flush=True)
        out["upstream"] = (
            _eval_upstream_groot(
                args,
                task_ids,
                ckpt_dir=resolved_ckpt,
                embodiment_tag=resolved_emb,
                gripper_zero_one=gripper_zero_one,
            )
            if is_groot
            else _eval_upstream_lerobot(args, task_ids, ckpt_dir=resolved_ckpt, gripper_zero_one=gripper_zero_one)
        )

    if args.backend in ("duort", "both"):
        print(f"[LIBERO] Evaluating DuoRT ({args.duort_mode}) WebSocket policy server for {args.model}...", flush=True)
        out["duort"] = _eval_duort_ws(
            args,
            task_ids,
            ckpt_dir=resolved_ckpt,
            embodiment_tag=resolved_emb,
            camera_keys=cam_keys,
            gripper_zero_one=gripper_zero_one,
        )

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
