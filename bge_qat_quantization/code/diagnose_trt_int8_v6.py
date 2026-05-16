"""Diagnose ORT TensorRT coverage for BGE v6 FP16 vs INT8 QDQ ONNX.

This script is intentionally a diagnostic tool, not a headline benchmark.
It answers questions that the simple throughput benchmark cannot:

- Which execution providers appear in ORT profiling events?
- How much profiled node time is TensorRT vs CUDA/CPU?
- How many TensorRT subgraphs are dumped for each mode/shape?
- Does fixed-shape pure session.run timing differ from the dynamic benchmark?

It does not enable provider fallback reporting as success. If TensorRT EP is not
registered in the session, the run is marked as failed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import site
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(r"F:\bge_qat")
ONNX_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx")
BASE_ONNX = ONNX_DIR / "model_base_sim.onnx"
INT8_ONNX = ONNX_DIR / "model_qdq_sim.onnx"
OUT_DIR = ROOT / "eval_cache" / "trt_int8_v6_diagnostics"

WORKLOADS = {
    "query_b1_s32": {"kind": "queries", "batch": 1, "seq": 32},
    "query_b8_s32": {"kind": "queries", "batch": 8, "seq": 32},
    "query_b8_s128": {"kind": "queries", "batch": 8, "seq": 128},
    "corpus_b32_s128": {"kind": "corpus", "batch": 32, "seq": 128},
    "corpus_b64_s128": {"kind": "corpus", "batch": 64, "seq": 128},
}


def setup_dll_paths() -> None:
    paths: list[str] = []
    try:
        import torch

        paths.append(str(Path(torch.__file__).parent / "lib"))
    except Exception:
        pass
    paths.extend(
        [
            r"D:\Program Files\Bin\win64",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        ]
    )
    for site_dir in site.getsitepackages():
        paths.append(str(Path(site_dir) / "tensorrt_libs"))
        paths.append(str(Path(site_dir) / "onnxruntime" / "capi"))

    for path in paths:
        if os.path.exists(path):
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(path)
                except Exception:
                    pass


setup_dll_paths()
import onnxruntime as ort  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return values[idx]


def provider_options(
    cache_dir: Path,
    batch: int,
    seq: int,
    fp16: bool,
    int8: bool,
    dump_subgraphs: bool,
) -> dict[str, Any]:
    shape = f"input_ids:{batch}x{seq},attention_mask:{batch}x{seq},token_type_ids:{batch}x{seq}"
    return {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_dump_subgraphs": dump_subgraphs,
        "trt_detailed_build_log": False,
        # min=opt=max makes this a fixed-shape engine/profile diagnostic.
        "trt_profile_min_shapes": shape,
        "trt_profile_opt_shapes": shape,
        "trt_profile_max_shapes": shape,
    }


def make_session(
    onnx_path: Path,
    mode: str,
    workload: str,
    batch: int,
    seq: int,
    dump_subgraphs: bool,
    clean_cache: bool,
) -> tuple[ort.InferenceSession, Path, dict[str, Any]]:
    run_dir = OUT_DIR / mode / workload
    cache_dir = run_dir / "engine_cache"
    profile_dir = run_dir / "ort_profile"
    subgraph_dir = run_dir / "subgraphs"
    if clean_cache and run_dir.exists():
        shutil.rmtree(run_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(parents=True, exist_ok=True)
    subgraph_dir.mkdir(parents=True, exist_ok=True)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_profiling = True
    opts.profile_file_prefix = str(profile_dir / f"{mode}_{workload}")

    trt_opts = provider_options(
        cache_dir=cache_dir,
        batch=batch,
        seq=seq,
        fp16=True,
        int8=(mode == "int8_qdq"),
        dump_subgraphs=dump_subgraphs,
    )
    providers = [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]

    old_cwd = Path.cwd()
    os.chdir(subgraph_dir)
    try:
        session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
    finally:
        os.chdir(old_cwd)

    actual = session.get_providers()
    if "TensorrtExecutionProvider" not in actual:
        raise RuntimeError(f"{mode}/{workload} did not register TensorRT EP: {actual}")
    return session, subgraph_dir, trt_opts


def prepare_inputs(session: ort.InferenceSession, batch: int, seq: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed=batch * 1000 + seq)
    input_ids = rng.integers(999, 30522, size=(batch, seq), dtype=np.int64)
    if seq >= 1:
        input_ids[:, 0] = 101
    if seq >= 2:
        input_ids[:, -1] = 102
    encoded = {
        "input_ids": input_ids,
        "attention_mask": np.ones((batch, seq), dtype=np.int64),
        "token_type_ids": np.zeros((batch, seq), dtype=np.int64),
    }
    inputs: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        if inp.name in encoded:
            inputs[inp.name] = encoded[inp.name].astype(np.int64)
        elif inp.name == "token_type_ids":
            inputs[inp.name] = np.zeros((batch, seq), dtype=np.int64)
        else:
            raise RuntimeError(f"Cannot provide required ONNX input {inp.name}")
    return inputs


def run_pure_session_benchmark(
    session: ort.InferenceSession,
    inputs: dict[str, np.ndarray],
    warmup: int,
    runs: int,
) -> dict[str, float]:
    for _ in range(warmup):
        session.run(None, inputs)

    times: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, inputs)
        times.append(time.perf_counter() - started)

    batch = next(iter(inputs.values())).shape[0]
    mean_s = statistics.mean(times)
    return {
        "runs": float(runs),
        "batch": float(batch),
        "mean_ms": mean_s * 1000.0,
        "p50_ms": statistics.median(times) * 1000.0,
        "p95_ms": percentile(times, 0.95) * 1000.0,
        "texts_per_second": batch / mean_s,
    }


def parse_profile(profile_path: Path) -> dict[str, Any]:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    node_events = [e for e in events if e.get("cat") == "Node" and "dur" in e]
    by_provider: dict[str, dict[str, float]] = {}
    by_op: dict[str, dict[str, float]] = {}

    for event in node_events:
        args = event.get("args", {})
        provider = args.get("provider") or args.get("execution_provider") or "unknown"
        op_name = args.get("op_name") or args.get("op_name", "") or event.get("name", "unknown")
        dur_us = float(event.get("dur", 0.0))
        item = by_provider.setdefault(provider, {"count": 0.0, "dur_ms": 0.0})
        item["count"] += 1.0
        item["dur_ms"] += dur_us / 1000.0
        op_item = by_op.setdefault(f"{provider}::{op_name}", {"count": 0.0, "dur_ms": 0.0})
        op_item["count"] += 1.0
        op_item["dur_ms"] += dur_us / 1000.0

    total_ms = sum(v["dur_ms"] for v in by_provider.values())
    provider_rows = []
    for provider, stats in sorted(by_provider.items(), key=lambda kv: kv[1]["dur_ms"], reverse=True):
        provider_rows.append(
            {
                "provider": provider,
                "count": int(stats["count"]),
                "dur_ms": stats["dur_ms"],
                "dur_pct": (stats["dur_ms"] / total_ms * 100.0) if total_ms else 0.0,
            }
        )

    top_ops = [
        {"key": key, "count": int(v["count"]), "dur_ms": v["dur_ms"]}
        for key, v in sorted(by_op.items(), key=lambda kv: kv[1]["dur_ms"], reverse=True)[:20]
    ]
    return {
        "profile_path": str(profile_path),
        "node_event_count": len(node_events),
        "total_node_dur_ms": total_ms,
        "providers": provider_rows,
        "top_ops": top_ops,
    }


def list_subgraphs(subgraph_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "name": path.name,
            "bytes": path.stat().st_size,
        }
        for path in sorted(subgraph_dir.glob("*.onnx"))
    ]


def run_one(
    mode: str,
    workload: str,
    warmup: int,
    runs: int,
    dump_subgraphs: bool,
    clean_cache: bool,
) -> dict[str, Any]:
    spec = WORKLOADS[workload]
    onnx_path = BASE_ONNX if mode == "fp16_base" else INT8_ONNX
    session, subgraph_dir, trt_opts = make_session(
        onnx_path=onnx_path,
        mode=mode,
        workload=workload,
        batch=int(spec["batch"]),
        seq=int(spec["seq"]),
        dump_subgraphs=dump_subgraphs,
        clean_cache=clean_cache,
    )
    provider_options_report = session.get_provider_options()
    inputs = prepare_inputs(session, int(spec["batch"]), int(spec["seq"]))
    bench = run_pure_session_benchmark(session, inputs, warmup=warmup, runs=runs)
    profile_path = Path(session.end_profiling())
    result = {
        "mode": mode,
        "workload": workload,
        "onnx_path": str(onnx_path),
        "actual_providers": session.get_providers(),
        "session_provider_options": provider_options_report,
        "requested_trt_options": trt_opts,
        "benchmark": bench,
        "profile": parse_profile(profile_path),
        "subgraphs": list_subgraphs(subgraph_dir),
    }
    del session
    return result


def trtexec_commands() -> dict[str, list[str]]:
    trtexec = shutil.which("trtexec") or shutil.which("trtexec.exe")
    commands: dict[str, list[str]] = {}
    for name, spec in WORKLOADS.items():
        batch = int(spec["batch"])
        seq = int(spec["seq"])
        shape = f"input_ids:{batch}x{seq},attention_mask:{batch}x{seq},token_type_ids:{batch}x{seq}"
        out_dir = OUT_DIR / "trtexec_layerinfo"
        commands[f"fp16_base_{name}"] = [
            trtexec or "trtexec",
            f"--onnx={BASE_ONNX}",
            "--fp16",
            f"--shapes={shape}",
            "--dumpLayerInfo",
            f"--exportLayerInfo={out_dir / ('fp16_base_' + name + '_layers.json')}",
            "--dumpProfile",
            f"--exportProfile={out_dir / ('fp16_base_' + name + '_profile.json')}",
        ]
        commands[f"int8_qdq_{name}"] = [
            trtexec or "trtexec",
            f"--onnx={INT8_ONNX}",
            "--fp16",
            "--int8",
            f"--shapes={shape}",
            "--dumpLayerInfo",
            f"--exportLayerInfo={out_dir / ('int8_qdq_' + name + '_layers.json')}",
            "--dumpProfile",
            f"--exportProfile={out_dir / ('int8_qdq_' + name + '_profile.json')}",
        ]
    return commands


def write_markdown(report: dict[str, Any], output_md: Path) -> None:
    lines = ["# v6 ORT TensorRT INT8 Diagnostics", ""]
    lines.append("This is a diagnostic report, not the final speed claim.")
    lines.append("")
    lines.append("## ORT Profile Summary")
    lines.append("")
    lines.append("| Mode | Workload | Providers | TRT subgraphs | Mean ms | Texts/s | Profile provider time |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for item in report.get("runs", []):
        providers = ", ".join(item["actual_providers"])
        provider_time = ", ".join(
            f"{p['provider']} {p['dur_pct']:.1f}%/{p['count']}"
            for p in item["profile"]["providers"]
        )
        lines.append(
            f"| {item['mode']} | {item['workload']} | `{providers}` | "
            f"{len(item['subgraphs'])} | {item['benchmark']['mean_ms']:.3f} | "
            f"{item['benchmark']['texts_per_second']:.1f} | {provider_time} |"
        )

    lines.append("")
    lines.append("## Top Profile Ops")
    for item in report.get("runs", []):
        lines.append("")
        lines.append(f"### {item['mode']} / {item['workload']}")
        lines.append("")
        lines.append("| Provider::Op | Count | Duration ms |")
        lines.append("|---|---:|---:|")
        for op in item["profile"]["top_ops"][:10]:
            lines.append(f"| `{op['key']}` | {op['count']} | {op['dur_ms']:.3f} |")

    lines.append("")
    lines.append("## trtexec LayerInfo Commands")
    lines.append("")
    if report["trtexec_available"]:
        lines.append("`trtexec` was found on PATH. Commands can be run with `--run-trtexec` in a later pass.")
    else:
        lines.append("`trtexec` was not found on PATH, so commands are recorded but not executed.")
    lines.append("")
    for name, cmd in report["trtexec_commands"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append("```powershell")
        lines.append(" ".join(f"\"{x}\"" if " " in x else x for x in cmd))
        lines.append("```")
        lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", nargs="+", default=["query_b8_s32", "corpus_b64_s128"], choices=sorted(WORKLOADS))
    parser.add_argument("--modes", nargs="+", default=["fp16_base", "int8_qdq"], choices=["fp16_base", "int8_qdq"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--dump-subgraphs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clean-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-json", type=Path, default=OUT_DIR / "diagnostics.json")
    parser.add_argument("--output-md", type=Path, default=OUT_DIR / "diagnostics.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "ort_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "workloads": {k: WORKLOADS[k] for k in args.workloads},
        "runs": [],
        "trtexec_available": bool(shutil.which("trtexec") or shutil.which("trtexec.exe")),
        "trtexec_commands": trtexec_commands(),
    }

    for workload in args.workloads:
        for mode in args.modes:
            print(f"Running {mode} / {workload}", flush=True)
            item = run_one(
                mode=mode,
                workload=workload,
                warmup=args.warmup,
                runs=args.runs,
                dump_subgraphs=args.dump_subgraphs,
                clean_cache=args.clean_cache,
            )
            report["runs"].append(item)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
