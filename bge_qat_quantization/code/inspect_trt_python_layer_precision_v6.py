"""Build fixed-shape TensorRT engines and inspect v6 layer precision.

This is Phase A evidence for v6 deployment.  It is deliberately stricter than
"TensorRT EP registered": the script builds FP16 and INT8/QDQ engines with
fixed min=opt=max profiles, asks TensorRT for detailed layer information, and
tries to quantify whether target MatMul/Gemm layers are actually represented as
INT8 in the final engine.

If TensorRT hides a fused subgraph behind opaque ForeignNode entries, the script
marks the evidence as not-proven instead of treating that as success.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import site
import time
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\bge_qat")
ONNX_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx")
BASE_ONNX = ONNX_DIR / "model_base_sim.onnx"
INT8_ONNX = ONNX_DIR / "model_qdq_sim.onnx"
OUT_DIR = ROOT / "eval_cache" / "trt_python_layerinfo_v6"
SKIP_QUANT_LAYERS = {2, 8, 9}

WORKLOADS = {
    "query_b1_s32": {"batch": 1, "seq": 32},
    "query_b8_s32": {"batch": 8, "seq": 32},
    "query_b8_s128": {"batch": 8, "seq": 128},
    "corpus_b32_s128": {"batch": 32, "seq": 128},
    "corpus_b64_s128": {"batch": 64, "seq": 128},
}


def setup_dll_paths() -> None:
    paths: list[str] = [
        r"D:\Program Files\Bin\win64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
    ]
    try:
        import torch

        paths.append(str(Path(torch.__file__).parent / "lib"))
    except Exception:
        pass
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

import onnx  # noqa: E402
import tensorrt as trt  # noqa: E402


def layer_idx_from_name(name: str) -> int | None:
    match = re.search(r"(?:layer|Layer)[\._/](\d+)", name)
    return int(match.group(1)) if match else None


def is_skipped_layer_name(name: str) -> bool:
    idx = layer_idx_from_name(name)
    return idx in SKIP_QUANT_LAYERS if idx is not None else False


def normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def onnx_quant_target_summary(onnx_path: Path) -> dict[str, Any]:
    model = onnx.load(str(onnx_path))
    producer = {out: node for node in model.graph.node for out in node.output}

    def from_dq(value: str) -> bool:
        node = producer.get(value)
        return bool(node and node.op_type == "DequantizeLinear")

    targets: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    all_linear: list[dict[str, Any]] = []
    qdq_nodes = {"QuantizeLinear": 0, "DequantizeLinear": 0}

    for node in model.graph.node:
        if node.op_type in qdq_nodes:
            qdq_nodes[node.op_type] += 1
        if node.op_type not in {"MatMul", "Gemm"}:
            continue
        item = {
            "name": node.name,
            "op_type": node.op_type,
            "layer_idx": layer_idx_from_name(node.name),
            "has_dq_input": any(from_dq(inp) for inp in node.input),
        }
        all_linear.append(item)
        if item["has_dq_input"]:
            if is_skipped_layer_name(node.name):
                skipped.append(item)
            else:
                targets.append(item)

    return {
        "onnx_path": str(onnx_path),
        "all_matmul_gemm": len(all_linear),
        "target_quantized_matmul_gemm": len(targets),
        "skipped_quantized_matmul_gemm": len(skipped),
        "qdq_nodes": qdq_nodes,
        "target_names": targets,
        "skipped_names": skipped,
    }


def collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        items: list[str] = []
        for key, sub_value in value.items():
            items.append(str(key))
            items.extend(collect_strings(sub_value))
        return items
    if isinstance(value, list):
        items: list[str] = []
        for sub_value in value:
            items.extend(collect_strings(sub_value))
        return items
    if value is None:
        return []
    return [str(value)]


def explicit_precision(layer: dict[str, Any]) -> str | None:
    preferred = {
        "precision",
        "compute precision",
        "parameter precision",
        "layer precision",
        "implementation precision",
    }

    def walk(obj: Any) -> str | None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if str(key).strip().lower() in preferred and isinstance(value, str):
                    return value
                found = walk(value)
                if found:
                    return found
        elif isinstance(obj, list):
            for value in obj:
                found = walk(value)
                if found:
                    return found
        return None

    return walk(layer)


def classify_precision(text: str) -> str:
    lower = text.lower()
    if "int8" in lower or "kint8" in lower:
        return "INT8"
    if "fp8" in lower:
        return "FP8"
    if "fp16" in lower or "half" in lower or "khalf" in lower:
        return "FP16"
    if "fp32" in lower or "float" in lower or "kfloat" in lower:
        return "FP32"
    return "UNKNOWN"


def load_layer_info(raw: str) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return [], {"raw_text_preview": raw[:4096]}, False
    if isinstance(parsed, dict):
        layers = parsed.get("Layers") or parsed.get("layers") or []
        if isinstance(layers, list):
            return [x for x in layers if isinstance(x, dict)], parsed, True
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)], {"Layers": parsed}, True
    return [], {"raw_json": parsed}, True


def summarize_layer_info(raw: str, target_names: list[dict[str, Any]]) -> dict[str, Any]:
    layers, parsed, is_json = load_layer_info(raw)
    target_norms = {
        normalize_name(item["name"]): item["name"]
        for item in target_names
        if item.get("name")
    }
    precision_counts: dict[str, int] = {}
    explicit_counts: dict[str, int] = {}
    matmul_like_counts: dict[str, int] = {}
    target_name_hits: dict[str, str] = {}
    int8_target_name_hits: dict[str, str] = {}
    int8_matmul_occurrences = 0
    total_matmul_occurrences = 0
    layer_rows: list[dict[str, Any]] = []

    for index, layer in enumerate(layers):
        strings = collect_strings(layer)
        text = " ".join(strings)
        name = str(layer.get("Name") or layer.get("name") or f"layer_{index}")
        layer_type = str(layer.get("LayerType") or layer.get("layerType") or layer.get("Type") or "")
        explicit = explicit_precision(layer)
        precision = classify_precision(explicit or text)
        explicit_class = classify_precision(explicit or "")
        precision_counts[precision] = precision_counts.get(precision, 0) + 1
        if explicit:
            explicit_counts[explicit_class] = explicit_counts.get(explicit_class, 0) + 1

        search_text = f"{name} {layer_type} {text}"
        matmul_occ = len(re.findall(r"\b(MatMul|Gemm|MatrixMultiply|FullyConnected)\b", search_text, flags=re.I))
        if matmul_occ == 0 and re.search(r"matmul|gemm|matrixmultiply|fullyconnected", search_text, flags=re.I):
            matmul_occ = 1
        if matmul_occ:
            total_matmul_occurrences += matmul_occ
            matmul_like_counts[precision] = matmul_like_counts.get(precision, 0) + matmul_occ
            if precision == "INT8":
                int8_matmul_occurrences += matmul_occ

        norm_text = normalize_name(search_text)
        matched_targets = []
        for norm, original in target_norms.items():
            if norm and norm in norm_text:
                matched_targets.append(original)
                target_name_hits[original] = precision
                if precision == "INT8":
                    int8_target_name_hits[original] = precision

        layer_rows.append(
            {
                "index": index,
                "name": name,
                "type": layer_type,
                "precision": precision,
                "explicit_precision": explicit,
                "matmul_occurrences": matmul_occ,
                "matched_target_count": len(matched_targets),
            }
        )

    target_count = len(target_names)
    name_hit_count = len(target_name_hits)
    int8_name_hit_count = len(int8_target_name_hits)
    occurrence_coverage = int8_matmul_occurrences / target_count if target_count else 0.0
    name_coverage = int8_name_hit_count / target_count if target_count else 0.0

    # Prefer exact target-name mapping when available; otherwise use occurrence
    # counts as a weaker heuristic.  If neither mapping is possible, do not
    # claim coverage.
    if target_count and name_hit_count >= max(1, math.ceil(0.5 * target_count)):
        coverage_ratio = name_coverage
        coverage_basis = "target_name_mapping"
    elif target_count and total_matmul_occurrences > 0:
        coverage_ratio = min(1.0, occurrence_coverage)
        coverage_basis = "matmul_name_occurrence_heuristic"
    else:
        coverage_ratio = 0.0
        coverage_basis = "not_mapped"

    if coverage_basis == "not_mapped":
        coverage_label = "not_proven"
    elif coverage_ratio >= 0.85:
        coverage_label = "high"
    elif coverage_ratio >= 0.70:
        coverage_label = "substantial"
    else:
        coverage_label = "partial"

    return {
        "inspector_json": is_json,
        "layer_count": len(layers),
        "precision_counts": precision_counts,
        "explicit_precision_counts": explicit_counts,
        "matmul_like_precision_counts": matmul_like_counts,
        "total_matmul_occurrences": total_matmul_occurrences,
        "int8_matmul_occurrences": int8_matmul_occurrences,
        "target_name_hit_count": name_hit_count,
        "int8_target_name_hit_count": int8_name_hit_count,
        "coverage_basis": coverage_basis,
        "coverage_ratio": coverage_ratio,
        "coverage_label": coverage_label,
        "layers_preview": layer_rows[:50],
        "raw_top_level_keys": list(parsed.keys()) if isinstance(parsed, dict) else [],
    }


class TrtLogger(trt.ILogger):
    def __init__(self, min_severity: trt.ILogger.Severity) -> None:
        super().__init__()
        self.min_severity = min_severity
        self.messages: list[dict[str, str]] = []

    def log(self, severity: trt.ILogger.Severity, msg: str) -> None:
        if severity <= self.min_severity:
            self.messages.append({"severity": str(severity), "message": msg})
            print(f"[TensorRT {severity}] {msg}", flush=True)


def build_or_load_engine(
    onnx_path: Path,
    mode: str,
    workload: str,
    batch: int,
    seq: int,
    out_dir: Path,
    workspace_gb: float,
    rebuild: bool,
    verbose: bool,
) -> dict[str, Any]:
    run_dir = out_dir / mode / workload
    run_dir.mkdir(parents=True, exist_ok=True)
    engine_path = run_dir / f"{mode}_{workload}.engine"
    inspector_path = run_dir / f"{mode}_{workload}_layers.json"
    build_log_path = run_dir / f"{mode}_{workload}_build_log.json"

    logger = TrtLogger(trt.ILogger.VERBOSE if verbose else trt.ILogger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")

    build_started = time.perf_counter()
    if engine_path.exists() and not rebuild:
        serialized = engine_path.read_bytes()
        build_seconds = 0.0
        built = False
    else:
        builder = trt.Builder(logger)
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flag)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.set_flag(trt.BuilderFlag.FP16)
        if mode == "int8_qdq":
            config.set_flag(trt.BuilderFlag.INT8)

        profile = builder.create_optimization_profile()
        for idx in range(network.num_inputs):
            inp = network.get_input(idx)
            shape = tuple(batch if dim == -1 and pos == 0 else seq if dim == -1 else int(dim) for pos, dim in enumerate(inp.shape))
            if len(shape) == 2:
                shape = (batch, seq)
            profile.set_shape(inp.name, shape, shape, shape)
        config.add_optimization_profile(profile)

        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("TensorRT engine build returned None")
        serialized = bytes(serialized_engine)
        engine_path.write_bytes(serialized)
        build_seconds = time.perf_counter() - build_started
        built = True

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError(f"Failed to deserialize engine {engine_path}")

    inspector = engine.create_engine_inspector()
    raw_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    inspector_path.write_text(raw_info, encoding="utf-8")
    log_messages = logger.messages
    if not built and not log_messages and build_log_path.exists():
        try:
            log_messages = json.loads(build_log_path.read_text(encoding="utf-8"))
        except Exception:
            log_messages = []
    if built or logger.messages or not build_log_path.exists():
        build_log_path.write_text(json.dumps(logger.messages, indent=2), encoding="utf-8")

    warning_text = "\n".join(item.get("message", "") for item in log_messages)
    invalid_precision_warnings = len(re.findall(r"invalid precision", warning_text, flags=re.I))
    return {
        "engine_path": str(engine_path),
        "engine_bytes": engine_path.stat().st_size,
        "inspector_path": str(inspector_path),
        "build_log_path": str(build_log_path),
        "built": built,
        "build_seconds": build_seconds,
        "num_layers": engine.num_layers,
        "num_io_tensors": engine.num_io_tensors,
        "invalid_precision_warnings": invalid_precision_warnings,
        "build_log_reused": bool(not built and log_messages and not logger.messages),
        "trt_logger_messages": len(log_messages),
        "inspector_raw": raw_info,
    }


def run_one(args: argparse.Namespace, mode: str, workload: str, target_summary: dict[str, Any]) -> dict[str, Any]:
    spec = WORKLOADS[workload]
    onnx_path = BASE_ONNX if mode == "fp16_base" else INT8_ONNX
    engine = build_or_load_engine(
        onnx_path=onnx_path,
        mode=mode,
        workload=workload,
        batch=int(spec["batch"]),
        seq=int(spec["seq"]),
        out_dir=args.output_dir,
        workspace_gb=args.workspace_gb,
        rebuild=args.rebuild,
        verbose=args.verbose_trt_log,
    )
    layer_summary = summarize_layer_info(engine.pop("inspector_raw"), target_summary["target_names"])
    return {
        "mode": mode,
        "workload": workload,
        "onnx_path": str(onnx_path),
        "shape": {"batch": int(spec["batch"]), "seq": int(spec["seq"])},
        "engine": engine,
        "layer_precision": layer_summary,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = ["# v6 TensorRT Python Layer Precision Inspection", ""]
    lines.append("This is Phase A deployment evidence. It does not treat engine build success as proof of INT8 coverage.")
    lines.append(
        "The coverage labels describe TensorRT inspector precision tags, not a final proof of kernel tactic precision."
    )
    lines.append("")
    lines.append("## ONNX Quantized Target Summary")
    lines.append("")
    q = report["onnx_quant_targets"]
    lines.append(f"- Target quantized MatMul/Gemm, excluding layers 2/8/9: `{q['target_quantized_matmul_gemm']}`")
    lines.append(f"- Skipped quantized MatMul/Gemm in layers 2/8/9: `{q['skipped_quantized_matmul_gemm']}`")
    lines.append(f"- QDQ nodes: Q=`{q['qdq_nodes']['QuantizeLinear']}`, DQ=`{q['qdq_nodes']['DequantizeLinear']}`")
    lines.append("")
    lines.append("## Coverage Thresholds")
    lines.append("")
    lines.append("- `high`: INT8 coverage >= 85% of target quantized MatMul/Gemm.")
    lines.append("- `substantial`: INT8 coverage >= 70% and < 85%.")
    lines.append("- `partial`: INT8 coverage < 70%.")
    lines.append("- `not_proven`: TensorRT inspector did not expose mappable precision evidence.")
    lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append("| Mode | Workload | Engine MB | Built | Build s | TRT layers | Precision counts | MatMul-like counts | Coverage | Basis | Invalid precision warnings |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---:|---|---:|")
    for item in report["runs"]:
        engine = item["engine"]
        lp = item["layer_precision"]
        lines.append(
            f"| {item['mode']} | {item['workload']} | {engine['engine_bytes'] / 1e6:.1f} | "
            f"{engine['built']} | {engine['build_seconds']:.1f} | {engine['num_layers']} | "
            f"`{lp['precision_counts']}` | `{lp['matmul_like_precision_counts']}` | "
            f"{lp['coverage_label']} ({lp['coverage_ratio']:.1%}) | {lp['coverage_basis']} | "
            f"{engine['invalid_precision_warnings']} |"
        )
    lines.append("")
    lines.append("## Interpretation Rule")
    lines.append("")
    lines.append(
        "If INT8 precision-tag coverage is high but `invalid precision Int8` warnings remain, report it as: "
        "high inspector INT8 tagging with unresolved kernel/tactic-level risk. Do not claim stable INT8 speedup "
        "without trtexec tactic/layer evidence or equivalent profiler proof."
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=sorted(WORKLOADS))
    parser.add_argument("--modes", nargs="+", default=["fp16_base", "int8_qdq"], choices=["fp16_base", "int8_qdq"])
    parser.add_argument("--workspace-gb", type=float, default=8.0)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--verbose-trt-log", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--output-json", type=Path, default=OUT_DIR / "layer_precision_report.json")
    parser.add_argument("--output-md", type=Path, default=OUT_DIR / "layer_precision_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_summary = onnx_quant_target_summary(INT8_ONNX)
    report: dict[str, Any] = {
        "tensorrt_version": trt.__version__,
        "base_onnx": str(BASE_ONNX),
        "int8_onnx": str(INT8_ONNX),
        "skipped_layers": sorted(SKIP_QUANT_LAYERS),
        "onnx_quant_targets": target_summary,
        "runs": [],
    }
    for workload in args.workloads:
        for mode in args.modes:
            print(f"Inspecting {mode} / {workload}", flush=True)
            report["runs"].append(run_one(args, mode, workload, target_summary))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
