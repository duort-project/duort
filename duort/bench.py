"""Standalone multi-stream serving benchmark CLI ('duort bench')."""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from .channel import Engine, _CLS_COMPILE_CACHE


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((q / 100.0) * len(s))) - 1))
    return float(s[idx])


def _parse_int_list(spec: str) -> List[int]:
    out = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not out:
        raise ValueError(f"Expected non-empty integer list, got {spec!r}")
    return out


def _parse_opt_devices(spec: Optional[str]) -> Optional[List[int]]:
    if not spec:
        return None
    return _parse_int_list(spec)


def run_single_sweep(
    model: str,
    num_streams: int,
    *,
    duration_s: float,
    slow_hz: float,
    fast_hz: float,
    deadline_ms: float,
    precision: str,
    max_slice_ms: float = 2.0,
    slow_batch_size: int = 4,
    slow_devices: Optional[List[int]],
    fast_devices: Optional[List[int]],
    embodiment_tag: Optional[str] = None,
    embodiment_id: Optional[int] = None,
) -> Dict[str, Any]:
    _CLS_COMPILE_CACHE.clear()
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.init()
    torch.cuda.empty_cache()
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)

    model_kw: Dict[str, Any] = {}
    if embodiment_tag is not None:
        model_kw["embodiment_tag"] = embodiment_tag
    if embodiment_id is not None:
        model_kw["embodiment_id"] = embodiment_id
    with Engine(
        model,
        num_streams=num_streams,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        slow_rate_hz=slow_hz,
        fast_rate_hz=fast_hz,
        deadline_ms=deadline_ms,
        max_slice_ms=max_slice_ms,
        slow_batch_size=min(slow_batch_size, num_streams),
        fast_precision=precision,
        prompt="pick up the object",
        model_kwargs=model_kw or None,
    ) as engine:
        R = len(engine.active_slow_devices)
        F_cnt = len(engine.active_fast_devices)
        assert engine._fast_spec is not None
        s_obs = [
            torch.randint(
                0,
                256,
                engine.slow_obs_shape,
                dtype=torch.uint8,
                device=f"cuda:{engine.active_slow_devices[s % R][0]}",
            )
            for s in range(num_streams)
        ]
        f_obs = [
            None
            if engine._fast_spec.fast_obs_is_noise
            else torch.randn(
                engine.fast_obs_shape,
                dtype=torch.bfloat16,
                device=f"cuda:{engine.active_fast_devices[s % F_cnt]}",
            )
            for s in range(num_streams)
        ]

        t_init = engine.now_ns()
        for s in range(num_streams):
            engine.push_slow(s_obs[s], stream_id=s, t_obs_ns=t_init)
        fast_init = (
            None
            if engine._fast_spec.fast_obs_is_noise
            else torch.randn((num_streams, *engine.fast_obs_shape), dtype=torch.bfloat16)
        )
        engine.wait_ready(fast_init)

        slow_dt = 1.0 / slow_hz
        fast_dt = 1.0 / fast_hz
        poll_dt = 0.002

        # Establish steady staggered per-stream cadence before resetting measurement counters
        t_pre = time.monotonic()
        next_fast = [t_pre + (s / max(1, num_streams)) * fast_dt for s in range(num_streams)]
        while time.monotonic() - t_pre < max(0.20, 2.5 * fast_dt):
            now = time.monotonic()
            now_ns = engine.now_ns()
            for s in range(num_streams):
                if now >= next_fast[s]:
                    engine.push_fast(f_obs[s], stream_id=s, t_obs_ns=now_ns)
                    next_fast[s] = now + fast_dt
            time.sleep(0.0005)

        engine.reset_stats()

        t0 = time.monotonic()
        next_slow = [t0 + ((s + 0.5) / max(1, num_streams)) * slow_dt for s in range(num_streams)]
        next_poll = t0 + poll_dt
        underruns = 0

        while True:
            now = time.monotonic()
            if now - t0 >= duration_s:
                break
            now_ns = engine.now_ns()
            for s in range(num_streams):
                if now >= next_slow[s]:
                    engine.push_slow(s_obs[s], stream_id=s, t_obs_ns=now_ns)
                    next_slow[s] = now + slow_dt
                if now >= next_fast[s]:
                    engine.push_fast(f_obs[s], stream_id=s, t_obs_ns=now_ns)
                    next_fast[s] = now + fast_dt
            if now >= next_poll:
                _, _, _, tick_u = engine.sample_actions(now_ns, cpu=False)
                underruns += int(tick_u)
                next_poll = now + poll_dt
            time.sleep(0.0005)

        elapsed_s = max(1e-6, time.monotonic() - t0)
        telem = engine.telemetry()
        ttac = [float(x) for x in telem.fast_ttac_ms]
        served = int(telem.fast_requests_served)
        used_devs = sorted(set(engine.all_devices))
        peak_vram_gb = max(torch.cuda.max_memory_allocated(d) for d in used_devs) / (1024**3)
        total_vram_gb = sum(torch.cuda.max_memory_allocated(d) for d in used_devs) / (1024**3)
        del s_obs, f_obs

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    mean_ms = sum(ttac) / len(ttac) if ttac else 0.0
    return {
        "streams": num_streams,
        "chunk_mean_ms": round(mean_ms, 2),
        "chunk_p50_ms": round(_percentile(ttac, 50.0), 2),
        "chunk_p99_ms": round(_percentile(ttac, 99.0), 2),
        "chunks_per_sec": round(served / elapsed_s, 1),
        "underruns": underruns,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
    }


def add_bench_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        default="lerobot/smolvla_base",
        help="Hugging Face repo ID, repo:subpath (safetensors or Orbax), or local checkpoint directory",
    )
    parser.add_argument("--streams", type=str, default="1,4,8", help="Comma-separated concurrent stream counts")
    parser.add_argument("--duration", type=float, default=3.0, help="Measurement window in seconds per stream count")
    parser.add_argument("--slow-hz", type=float, default=2.0, help="Slow camera update rate in Hz (default: 2.0)")
    parser.add_argument("--fast-hz", type=float, default=20.0, help="Fast chunk request rate in Hz (default: 20.0)")
    parser.add_argument("--deadline-ms", type=float, default=25.0, help="Fast batching deadline in ms (default: 25.0)")
    parser.add_argument(
        "--max-slice-ms",
        type=float,
        default=2.0,
        help="Colocated Slow micro-slice budget in ms (default: 2.0)",
    )
    parser.add_argument(
        "--slow-batch-size",
        type=int,
        default=4,
        help="Max Slow VLM batch size per replica (default: 4)",
    )
    parser.add_argument("--precision", choices=["auto", "bf16", "fp8"], default="auto", help="Fast head precision")
    parser.add_argument(
        "--embodiment-tag",
        type=str,
        default=None,
        help="Optional embodiment or dataset tag for multi-embodiment checkpoints",
    )
    parser.add_argument("--embodiment-id", type=int, default=None, help="Optional explicit embodiment projector ID")
    parser.add_argument("--slow-devices", type=str, default=None, help="Comma-separated Slow GPU IDs (e.g. '0')")
    parser.add_argument("--fast-devices", type=str, default=None, help="Comma-separated Fast GPU IDs (e.g. '1,2,3')")
    parser.add_argument("--out-json", type=str, default=None, help="Optional output JSON path")


def run_from_args(args: argparse.Namespace) -> None:
    if args.slow_batch_size < 1:
        raise ValueError(f"--slow-batch-size must be >= 1, got {args.slow_batch_size}")
    if not torch.cuda.is_available():
        raise RuntimeError("duort bench requires at least one NVIDIA CUDA GPU")

    stream_list = _parse_int_list(args.streams)
    if not stream_list or any(n < 1 for n in stream_list):
        raise ValueError(f"--streams must contain positive integers, got {args.streams!r}")
    slow_devs = _parse_opt_devices(args.slow_devices)
    fast_devs = _parse_opt_devices(args.fast_devices)

    eff_slow = slow_devs if slow_devs is not None else [0]
    eff_fast = fast_devs if fast_devs is not None else eff_slow
    used_devs = sorted(set(eff_slow + eff_fast))
    gpu_name = torch.cuda.get_device_name(eff_fast[0])
    prec = args.precision
    if prec == "auto":
        prec = "fp8" if min(torch.cuda.get_device_capability(d) for d in eff_fast) >= (8, 9) else "bf16"

    print(
        f"[duort bench] Model: {args.model} | GPU: {len(used_devs)}x {gpu_name} | "
        f"Precision: {prec.upper()} | Slow: {args.slow_hz:g} Hz | Fast: {args.fast_hz:g} Hz",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    if len(stream_list) == 1:
        rows.append(
            run_single_sweep(
                args.model,
                stream_list[0],
                duration_s=args.duration,
                slow_hz=args.slow_hz,
                fast_hz=args.fast_hz,
                deadline_ms=args.deadline_ms,
                precision=prec,
                max_slice_ms=args.max_slice_ms,
                slow_batch_size=args.slow_batch_size,
                slow_devices=slow_devs,
                fast_devices=fast_devs,
                embodiment_tag=args.embodiment_tag,
                embodiment_id=args.embodiment_id,
            )
        )
    else:
        for n in stream_list:
            with tempfile.NamedTemporaryFile(prefix=f"duort_bench_n{n}_", suffix=".json", delete=False) as tf:
                tmp_p = pathlib.Path(tf.name)
            try:
                pkg_root = str(pathlib.Path(__file__).resolve().parents[1])
                cmd = [
                    sys.executable,
                    "-c",
                    "import sys; r = sys.argv.pop(1); sys.path = [r] + [p for p in sys.path if p not in ('', r)]; from duort.bench import main; main()",
                    pkg_root,
                    "--model",
                    args.model,
                    "--streams",
                    str(n),
                    "--duration",
                    str(args.duration),
                    "--slow-hz",
                    str(args.slow_hz),
                    "--fast-hz",
                    str(args.fast_hz),
                    "--deadline-ms",
                    str(args.deadline_ms),
                    "--max-slice-ms",
                    str(args.max_slice_ms),
                    "--slow-batch-size",
                    str(args.slow_batch_size),
                    "--precision",
                    prec,
                    "--out-json",
                    str(tmp_p),
                ]
                if args.slow_devices:
                    cmd.extend(["--slow-devices", args.slow_devices])
                if args.fast_devices:
                    cmd.extend(["--fast-devices", args.fast_devices])
                if args.embodiment_tag is not None:
                    cmd.extend(["--embodiment-tag", args.embodiment_tag])
                if args.embodiment_id is not None:
                    cmd.extend(["--embodiment-id", str(args.embodiment_id)])
                print(f"[duort bench] Running isolated sweep for streams={n}...", flush=True)
                subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
                rows.extend(json.loads(tmp_p.read_text(encoding="utf-8"))["results"])
            finally:
                tmp_p.unlink(missing_ok=True)

    print(
        "\n| Streams | Chunk Mean | Chunk P50 | Chunk P99 | Throughput | Underruns | Peak / Total VRAM |\n"
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in rows:
        print(
            f"| {r['streams']} | {r['chunk_mean_ms']:.2f} ms | {r['chunk_p50_ms']:.2f} ms | "
            f"{r['chunk_p99_ms']:.2f} ms | {r['chunks_per_sec']:.1f} chunks/s | "
            f"{r['underruns']} | {r['peak_vram_gb']:.2f} / {r['total_vram_gb']:.2f} GB |"
        )

    if args.out_json:
        payload = {
            "model": args.model,
            "gpu": gpu_name,
            "num_gpus_used": len(used_devs),
            "precision": prec,
            "slow_hz": args.slow_hz,
            "fast_hz": args.fast_hz,
            "deadline_ms": args.deadline_ms,
            "max_slice_ms": args.max_slice_ms,
            "slow_batch_size": args.slow_batch_size,
            "results": rows,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[duort bench] Saved JSON summary to {args.out_json}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="duort bench", description="Run DuoRT real-time multi-stream GPU benchmark")
    add_bench_args(parser)
    run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    main()
