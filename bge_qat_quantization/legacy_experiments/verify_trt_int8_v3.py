"""TensorRT INT8 verification for v2-fix and v3 QDQ ONNX models.

This script is for tomorrow's experiments. It does not train or export.
It verifies G5/G6:
  * trtexec can parse/build the QDQ model.
  * --dumpLayerInfo is captured.
  * GEMM/MatMul INT8 usage is summarized.
  * ORT TensorRT EP can execute the model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import site
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded.onnx")
DEFAULT_REPORT = Path(r"F:\bge_qat\eval_cache\v3_trt_int8_verify.json")


def add_runtime_dll_paths() -> None:
    try:
        import torch

        torch_lib = Path(torch.__file__).parent / "lib"
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass

    for site_dir in site.getsitepackages():
        trt_libs = Path(site_dir) / "tensorrt_libs"
        if trt_libs.exists():
            os.environ["PATH"] = str(trt_libs) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(trt_libs))


def find_trtexec() -> Path | None:
    candidates = ["trtexec"]
    for site_dir in site.getsitepackages():
        for rel in ("tensorrt_libs", "tensorrt/bin"):
            path = Path(site_dir) / rel
            if path.exists():
                candidates.extend(str(item) for item in path.glob("trtexec*"))
    for candidate in candidates:
        try:
            result = subprocess.run([str(candidate), "--help"], capture_output=True, timeout=10)
            if result.returncode == 0:
                return Path(candidate)
        except Exception:
            continue
    return None


def parse_layer_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        payload = json.loads(text)
    except Exception:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("Layers"), list):
        matmul_layers = []
        matmul_int8_layers = []
        int8_layers = []
        fp16_layers = []
        for layer in payload["Layers"]:
            layer_text = json.dumps(layer, ensure_ascii=False)
            tactic = str(layer.get("TacticName", ""))
            is_matmul_like = bool(
                re.search(r"(matmul|gemm|fullyconnected|\bfc\b|_fc)", layer_text, flags=re.IGNORECASE)
            )
            is_int8 = bool(re.search(r"(int8|i8)", tactic, flags=re.IGNORECASE)) or "Int8" in layer_text
            is_fp16 = "Half" in layer_text or "FP16" in layer_text or "Float16" in layer_text
            if is_int8:
                int8_layers.append(layer)
            if is_fp16:
                fp16_layers.append(layer)
            if is_matmul_like:
                matmul_layers.append(layer)
                if is_int8:
                    matmul_int8_layers.append(layer)
        return {
            "exists": True,
            "format": "json",
            "layer_count": len(payload["Layers"]),
            "int8_layer_count": len(int8_layers),
            "fp16_layer_count": len(fp16_layers),
            "matmul_like_count": len(matmul_layers),
            "matmul_like_int8_count": len(matmul_int8_layers),
            "matmul_like_int8_ratio": len(matmul_int8_layers) / max(len(matmul_layers), 1),
            "g6_pass": len(matmul_layers) > 0 and len(matmul_int8_layers) / max(len(matmul_layers), 1) >= 0.90,
            "sample_int8_layers": [
                {
                    "name": layer.get("Name"),
                    "type": layer.get("LayerType"),
                    "tactic": str(layer.get("TacticName", ""))[:160],
                }
                for layer in int8_layers[:20]
            ],
            "sample_matmul_layers": [
                {
                    "name": layer.get("Name"),
                    "type": layer.get("LayerType"),
                    "tactic": str(layer.get("TacticName", ""))[:160],
                    "int8": layer in matmul_int8_layers,
                }
                for layer in matmul_layers[:20]
            ],
        }

    lines = text.splitlines()
    int8_lines = [line for line in lines if "Int8" in line or "INT8" in line or "int8" in line]
    fp16_lines = [line for line in lines if "FP16" in line or "Half" in line or "Float16" in line]
    matmul_lines = [
        line
        for line in lines
        if re.search(r"(matmul|gemm|fullyconnected|convolution)", line, flags=re.IGNORECASE)
    ]
    matmul_int8 = [
        line
        for line in matmul_lines
        if re.search(r"(int8|Int8|INT8)", line)
    ]
    return {
        "exists": True,
        "line_count": len(lines),
        "int8_line_count": len(int8_lines),
        "fp16_line_count": len(fp16_lines),
        "matmul_like_count": len(matmul_lines),
        "matmul_like_int8_count": len(matmul_int8),
        "g6_pass": len(matmul_lines) > 0 and len(matmul_int8) / max(len(matmul_lines), 1) >= 0.90,
        "sample_int8_lines": int8_lines[:20],
        "sample_matmul_lines": matmul_lines[:20],
    }


def run_python_trt_inspector(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import tensorrt as trt
    except Exception as exc:
        return {"status": "skipped", "reason": f"TensorRT Python unavailable: {exc}"}

    logger = trt.Logger(trt.Logger.WARNING)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    builder = trt.Builder(logger)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)

    onnx_bytes = args.onnx_path.read_bytes()
    if not parser.parse(onnx_bytes):
        errors = []
        for index in range(parser.num_errors):
            errors.append(str(parser.get_error(index)))
        return {"status": "failed", "stage": "parse", "errors": errors[:80]}

    config = builder.create_builder_config()
    if hasattr(config, "profiling_verbosity") and hasattr(trt, "ProfilingVerbosity"):
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    if hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    if hasattr(trt, "MemoryPoolType"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)

    profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        if len(tensor.shape) == 2:
            profile.set_shape(
                tensor.name,
                (1, args.seq_len),
                (32, args.seq_len),
                (128, args.seq_len),
            )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return {"status": "failed", "stage": "build", "reason": "build_serialized_network returned None"}

    args.engine_path.parent.mkdir(parents=True, exist_ok=True)
    args.engine_path.write_bytes(bytes(serialized))

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        return {"status": "failed", "stage": "deserialize", "reason": "deserialize_cuda_engine returned None"}

    inspector = engine.create_engine_inspector()
    info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    args.layer_info.parent.mkdir(parents=True, exist_ok=True)
    args.layer_info.write_text(info, encoding="utf-8")

    return {
        "status": "success",
        "engine_path": str(args.engine_path),
        "engine_size_mb": args.engine_path.stat().st_size / 1e6,
        "layer_info_path": str(args.layer_info),
        "layer_info": parse_layer_info(args.layer_info),
    }


def run_trtexec(args: argparse.Namespace) -> dict[str, Any]:
    trtexec = find_trtexec()
    if trtexec is None:
        return {"status": "skipped", "reason": "trtexec not found"}

    args.engine_path.parent.mkdir(parents=True, exist_ok=True)
    args.layer_info.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(trtexec),
        f"--onnx={args.onnx_path}",
        "--int8",
        "--fp16",
        "--verbose",
        "--dumpLayerInfo",
        f"--exportLayerInfo={args.layer_info}",
        "--profilingVerbosity=detailed",
        f"--saveEngine={args.engine_path}",
        f"--minShapes=input_ids:1x{args.seq_len},attention_mask:1x{args.seq_len},token_type_ids:1x{args.seq_len}",
        f"--optShapes=input_ids:32x{args.seq_len},attention_mask:32x{args.seq_len},token_type_ids:32x{args.seq_len}",
        f"--maxShapes=input_ids:128x{args.seq_len},attention_mask:128x{args.seq_len},token_type_ids:128x{args.seq_len}",
    ]
    print("Running trtexec verification command:")
    print(" ".join(cmd[:8]) + " ...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=args.trtexec_timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_seconds": args.trtexec_timeout}

    output = result.stdout + result.stderr
    warning_lines = [
        line
        for line in output.splitlines()
        if "warning" in line.lower()
        or "invalid precision" in line.lower()
        or "fallback" in line.lower()
    ][:80]
    error_lines = [
        line
        for line in output.splitlines()
        if "error" in line.lower() or "unsupported" in line.lower()
    ][:80]

    report = {
        "status": "success" if result.returncode == 0 else "failed",
        "returncode": result.returncode,
        "engine_path": str(args.engine_path),
        "engine_size_mb": args.engine_path.stat().st_size / 1e6 if args.engine_path.exists() else None,
        "layer_info_path": str(args.layer_info),
        "warnings": warning_lines,
        "errors": error_lines,
        "layer_info": parse_layer_info(args.layer_info),
    }
    return report


def run_ort(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        return {"status": "failed", "reason": "TensorRT EP unavailable"}

    args.ort_cache_dir.mkdir(parents=True, exist_ok=True)
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [
        (
            "TensorrtExecutionProvider",
            {
                "device_id": 0,
                "trt_fp16_enable": True,
                "trt_int8_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(args.ort_cache_dir),
                "trt_timing_cache_enable": True,
                "trt_profile_min_shapes": f"input_ids:1x{args.seq_len},attention_mask:1x{args.seq_len},token_type_ids:1x{args.seq_len}",
                "trt_profile_opt_shapes": f"input_ids:32x{args.seq_len},attention_mask:32x{args.seq_len},token_type_ids:32x{args.seq_len}",
                "trt_profile_max_shapes": f"input_ids:128x{args.seq_len},attention_mask:128x{args.seq_len},token_type_ids:128x{args.seq_len}",
            },
        ),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(args.onnx_path), sess_options, providers=providers)
    dummy = {
        "input_ids": np.ones((1, args.seq_len), dtype=np.int64),
        "attention_mask": np.ones((1, args.seq_len), dtype=np.int64),
        "token_type_ids": np.zeros((1, args.seq_len), dtype=np.int64),
    }
    output = session.run(None, dummy)[0]
    norm = np.linalg.norm(output, axis=-1)
    return {
        "status": "success",
        "providers": session.get_providers(),
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "output_l2_norm": float(norm[0]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify TensorRT INT8 QDQ model.")
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--engine-path", type=Path, default=Path(r"F:\bge_qat\eval_cache\v3_trt_int8.engine"))
    parser.add_argument("--layer-info", type=Path, default=Path(r"F:\bge_qat\eval_cache\v3_trt_layer_info.json"))
    parser.add_argument("--ort-cache-dir", type=Path, default=Path(r"F:\bge_qat\eval_cache\v3_trt_ort_cache"))
    parser.add_argument("--skip-trtexec", action="store_true")
    parser.add_argument("--skip-python-trt", action="store_true")
    parser.add_argument("--skip-ort", action="store_true")
    parser.add_argument("--trtexec-timeout", type=int, default=1200)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    add_runtime_dll_paths()
    if not args.onnx_path.exists():
        raise FileNotFoundError(args.onnx_path)

    report: dict[str, Any] = {"onnx_path": str(args.onnx_path), "seq_len": args.seq_len}
    if not args.skip_trtexec:
        report["trtexec"] = run_trtexec(args)
    if (
        not args.skip_python_trt
        and report.get("trtexec", {}).get("status") in (None, "skipped", "failed", "timeout")
    ):
        report["python_trt_inspector"] = run_python_trt_inspector(args)
    if not args.skip_ort:
        report["ort"] = run_ort(args)

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved TensorRT INT8 verification report: {args.report_json}")
    layer_info = (
        report.get("trtexec", {}).get("layer_info")
        or report.get("python_trt_inspector", {}).get("layer_info")
        or {}
    )
    if layer_info.get("g6_pass") is False:
        print("G6 status: FAIL/PARTIAL. Inspect layer_info and warnings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
