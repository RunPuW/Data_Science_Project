"""Verify TensorRT INT8 layer-level precision for QDQ ONNX model.

Two-layer verification:
  A. trtexec — ONNX parser, engine build, layer precision/tactic analysis
  B. ORT TensorRT EP — subgraph partition, provider assignment, fallback check

Usage:
  python verify_trt_int8.py
  python verify_trt_int8.py --onnx-path F:/path/to/model_qdq.onnx
"""
from __future__ import annotations

import argparse
import os
import re
import site
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Ensure CUDA/cuDNN DLLs are findable (torch ships cudnn64_9.dll)
# ---------------------------------------------------------------------------
try:
    import torch
    _torch_lib = str(Path(torch.__file__).parent / "lib")
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_torch_lib)
except Exception:
    pass


# ---------------------------------------------------------------------------
# A. trtexec verification
# ---------------------------------------------------------------------------

def find_trtexec() -> Path | None:
    """Try to find trtexec in common locations."""
    candidates = [
        "trtexec",  # PATH
    ]
    # Check site-packages tensorrt_libs.
    for site_dir in site.getsitepackages():
        trt_libs = Path(site_dir) / "tensorrt_libs"
        if trt_libs.exists():
            exe = trt_libs / "trtexec.exe"
            if exe.exists():
                candidates.insert(0, str(exe))
            exe2 = trt_libs / "trtexec"
            if exe2.exists():
                candidates.insert(0, str(exe2))
    # Check tensorrt package bin.
    for site_dir in site.getsitepackages():
        trt_bin = Path(site_dir) / "tensorrt" / "bin"
        if trt_bin.exists():
            for f in trt_bin.glob("trtexec*"):
                candidates.insert(0, str(f))

    for candidate in candidates:
        try:
            result = subprocess.run(
                [candidate, "--help"],
                capture_output=True, timeout=10,
            )
            if result.returncode == 0:
                return Path(candidate)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return None


def run_trtexec_verification(
    onnx_path: Path,
    engine_path: Path | None = None,
    seq_len: int = 128,
) -> dict[str, Any]:
    """Run trtexec to build INT8 engine and analyze layer precision."""
    trtexec = find_trtexec()
    if trtexec is None:
        print("WARNING: trtexec not found. Skipping trtexec verification.")
        print("  Install TensorRT or add trtexec to PATH.")
        return {"status": "skipped", "reason": "trtexec not found"}

    if engine_path is None:
        engine_path = onnx_path.with_suffix(".engine")

    cmd = [
        str(trtexec),
        f"--onnx={onnx_path}",
        "--int8",
        "--fp16",
        "--verbose",
        f"--saveEngine={engine_path}",
        "--profilingVerbosity=detailed",
        f"--minShapes=input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}",
        f"--optShapes=input_ids:32x{seq_len},attention_mask:32x{seq_len},token_type_ids:32x{seq_len}",
        f"--maxShapes=input_ids:128x{seq_len},attention_mask:128x{seq_len},token_type_ids:128x{seq_len}",
    ]

    print(f"\n=== trtexec verification ===")
    print(f"Command: {' '.join(cmd[:6])}...")
    print("(This may take several minutes for first build)\n")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minutes max
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "reason": "trtexec build exceeded 10 minutes"}

    output = result.stdout + result.stderr
    report: dict[str, Any] = {
        "status": "success" if result.returncode == 0 else "failed",
        "returncode": result.returncode,
    }

    if result.returncode != 0:
        # Extract error lines.
        error_lines = [
            line for line in output.split("\n")
            if "error" in line.lower() or "unsupported" in line.lower()
        ]
        report["errors"] = error_lines[:20]
        print(f"trtexec FAILED (returncode={result.returncode})")
        for line in error_lines[:10]:
            print(f"  {line}")
        return report

    # Analyze layer precision from verbose output.
    int8_layers = 0
    fp16_layers = 0
    fp32_layers = 0
    gemm_int8 = 0
    gemm_total = 0

    for line in output.split("\n"):
        lower = line.lower()
        if "precision" in lower or "tactic" in lower:
            if "int8" in lower:
                int8_layers += 1
                if "gemm" in lower or "matmul" in lower:
                    gemm_int8 += 1
            elif "fp16" in lower or "half" in lower:
                fp16_layers += 1
            elif "fp32" in lower or "float" in lower:
                fp32_layers += 1
            if "gemm" in lower or "matmul" in lower:
                gemm_total += 1

    # Parse throughput.
    throughput = None
    latency = None
    for line in output.split("\n"):
        if "Throughput" in line:
            match = re.search(r"([\d.]+)\s*qps", line)
            if match:
                throughput = float(match.group(1))
        if "mean" in line.lower() and "ms" in line.lower() and "GPU Compute" in line:
            match = re.search(r"([\d.]+)\s*ms", line)
            if match:
                latency = float(match.group(1))

    report.update({
        "int8_layers": int8_layers,
        "fp16_layers": fp16_layers,
        "fp32_layers": fp32_layers,
        "gemm_int8": gemm_int8,
        "gemm_total": gemm_total,
        "throughput_qps": throughput,
        "latency_ms": latency,
        "engine_path": str(engine_path),
        "engine_size_mb": engine_path.stat().st_size / 1e6 if engine_path.exists() else None,
    })

    print(f"\ntrtexec Results:")
    print(f"  Build: SUCCESS")
    print(f"  Engine: {engine_path} ({report['engine_size_mb']:.1f} MB)" if report["engine_size_mb"] else "")
    print(f"  INT8 layers: {int8_layers}")
    print(f"  FP16 layers: {fp16_layers}")
    print(f"  FP32 layers: {fp32_layers}")
    print(f"  GEMM/MatMul INT8: {gemm_int8} / {gemm_total}")
    if throughput:
        print(f"  Throughput: {throughput:.1f} qps")
    if latency:
        print(f"  Mean latency: {latency:.2f} ms")

    if gemm_int8 == 0 and gemm_total > 0:
        print("\n  ⚠️  WARNING: No GEMM/MatMul layers using INT8 tactic!")
        print("  QDQ nodes may not be forming correct patterns for TensorRT.")

    return report


# ---------------------------------------------------------------------------
# B. ORT TensorRT EP verification
# ---------------------------------------------------------------------------

def run_ort_verification(
    onnx_path: Path,
    seq_len: int = 128,
    engine_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify ONNX Runtime TensorRT EP loads and uses INT8."""
    for site_dir in site.getsitepackages():
        tensorrt_libs = Path(site_dir) / "tensorrt_libs"
        if tensorrt_libs.exists():
            os.environ["PATH"] = f"{tensorrt_libs}{os.pathsep}" + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(tensorrt_libs))

    import onnxruntime as ort

    if engine_cache_dir is None:
        engine_cache_dir = onnx_path.parent / "trt_cache_verify"
    engine_cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== ORT TensorRT EP verification ===")
    print(f"  Available providers: {ort.get_available_providers()}")

    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        print("  ERROR: TensorrtExecutionProvider not available!")
        return {"status": "failed", "reason": "TensorRT EP not available"}

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    trt_options = {
        "device_id": 0,
        "trt_fp16_enable": True,
        "trt_int8_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(engine_cache_dir),
        "trt_timing_cache_enable": True,
        "trt_profile_min_shapes": f"input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}",
        "trt_profile_opt_shapes": f"input_ids:32x{seq_len},attention_mask:32x{seq_len},token_type_ids:32x{seq_len}",
        "trt_profile_max_shapes": f"input_ids:128x{seq_len},attention_mask:128x{seq_len},token_type_ids:128x{seq_len}",
    }

    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]

    try:
        session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_options, providers=providers,
        )
    except Exception as e:
        print(f"  ERROR creating session: {e}")
        return {"status": "failed", "reason": str(e)}

    actual_providers = session.get_providers()
    print(f"  Actual providers: {actual_providers}")

    # Check if TensorRT is actually being used.
    trt_used = "TensorrtExecutionProvider" in actual_providers
    cuda_fallback = "CUDAExecutionProvider" in actual_providers
    cpu_fallback = "CPUExecutionProvider" in actual_providers

    # Run a test inference.
    dummy_ids = np.ones((1, seq_len), dtype=np.int64)
    dummy_mask = np.ones((1, seq_len), dtype=np.int64)
    dummy_types = np.zeros((1, seq_len), dtype=np.int64)

    inputs = {
        "input_ids": dummy_ids,
        "attention_mask": dummy_mask,
        "token_type_ids": dummy_types,
    }

    try:
        output = session.run(None, inputs)
        embedding = output[0]
        print(f"  Test inference OK: output shape={embedding.shape}, dtype={embedding.dtype}")
        # Verify output is normalized.
        norm = np.linalg.norm(embedding, axis=-1)
        print(f"  Output L2 norm: {norm[0]:.4f} (should be ~1.0)")
    except Exception as e:
        print(f"  ERROR during inference: {e}")
        return {"status": "failed", "reason": f"Inference failed: {e}"}

    report = {
        "status": "success",
        "trt_used": trt_used,
        "cuda_fallback": cuda_fallback,
        "cpu_fallback": cpu_fallback,
        "actual_providers": actual_providers,
        "output_shape": list(embedding.shape),
        "output_norm": float(norm[0]),
    }

    print(f"\n  ORT Verification:")
    print(f"    TensorRT EP active: {'YES' if trt_used else 'NO'}")
    print(f"    CUDA fallback present: {'WARN: Yes' if cuda_fallback else 'No'}")
    print(f"    CPU fallback present: {'WARN: Yes' if cpu_fallback else 'No'}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify TensorRT INT8 for QDQ ONNX.")
    p.add_argument(
        "--onnx-path",
        type=Path,
        default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq.onnx"),
    )
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--skip-trtexec", action="store_true")
    p.add_argument("--skip-ort", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.onnx_path.exists():
        print(f"ERROR: ONNX file not found: {args.onnx_path}")
        return 1

    results: dict[str, Any] = {}

    if not args.skip_trtexec:
        results["trtexec"] = run_trtexec_verification(
            args.onnx_path, seq_len=args.seq_len,
        )

    if not args.skip_ort:
        results["ort"] = run_ort_verification(
            args.onnx_path, seq_len=args.seq_len,
        )

    # Summary.
    print(f"\n{'='*60}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*60}")
    for layer, report in results.items():
        status = report.get("status", "unknown")
        icon = "OK" if status == "success" else "FAIL" if status == "failed" else "WARN"
        print(f"  [{icon}] {layer}: {status}")
        if layer == "trtexec" and status == "success":
            g = report.get("gemm_int8", 0)
            t = report.get("gemm_total", 0)
            print(f"     GEMM INT8: {g}/{t}")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
