from __future__ import annotations

import argparse
import json
import os
import site
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from qat_bge_base_en_v15 import pool_embeddings


for site_dir in site.getsitepackages():
    tensorrt_libs = Path(site_dir) / "tensorrt_libs"
    if tensorrt_libs.exists():
        os.environ["PATH"] = f"{tensorrt_libs}{os.pathsep}" + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(tensorrt_libs))

import onnxruntime as ort


BASE_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
QAT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-int8")
BASE_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5\onnx\model.onnx")
QAT_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5-qat-int8\onnx\model.onnx")
HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
OUTPUT_JSON = Path(r"F:\bge_qat\eval_cache\ort_encoding_benchmark.json")
OUTPUT_MD = Path(r"F:\bge_qat\eval_cache\ort_encoding_benchmark.md")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_hotpotqa_texts(hotpotqa_dir: Path, num_queries: int, num_corpus: int) -> dict[str, list[str]]:
    queries: list[str] = []
    with (hotpotqa_dir / "queries.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries.append(QUERY_PREFIX + str(row["text"]))
            if len(queries) >= num_queries:
                break

    corpus: list[str] = []
    with (hotpotqa_dir / "corpus.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            corpus.append(f"{row.get('title') or ''} {row.get('text') or ''}".strip())
            if len(corpus) >= num_corpus:
                break
    return {"queries": queries, "corpus": corpus}


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def p95(values: list[float]) -> float:
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values)


def normalize_cls(last_hidden_state: np.ndarray) -> np.ndarray:
    embeddings = last_hidden_state[:, 0].astype(np.float32)
    norm = np.linalg.norm(embeddings, ord=2, axis=1, keepdims=True)
    return embeddings / np.maximum(norm, 1e-12)


@torch.inference_mode()
def torch_encode(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_seq_length: int,
    precision: str,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    if device.type == "cuda" and precision != "fp32":
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        context = torch.amp.autocast(device_type="cuda", dtype=dtype)
    else:
        context = torch.amp.autocast(device_type="cuda", enabled=False)
    with context:
        output = model(**encoded)
        embeddings = pool_embeddings(
            output.last_hidden_state,
            encoded["attention_mask"],
            pooling="cls",
        )
    return F.normalize(embeddings.float(), p=2, dim=-1)


def ort_encode(
    session: ort.InferenceSession,
    tokenizer: Any,
    texts: list[str],
    max_seq_length: int,
) -> np.ndarray:
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_seq_length,
        return_tensors="np",
    )
    inputs = {
        inp.name: encoded[inp.name].astype(np.int64)
        for inp in session.get_inputs()
        if inp.name in encoded
    }
    output = session.run(None, inputs)[0]
    return normalize_cls(output)


def benchmark_callable(
    fn: Any,
    texts: list[str],
    batch_size: int,
    warmup_batches: int,
) -> dict[str, float]:
    warmup = min(warmup_batches, max(1, len(texts) // batch_size))
    for start in range(0, warmup * batch_size, batch_size):
        fn(texts[start : start + batch_size])
    sync()

    batch_times: list[float] = []
    total = 0
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_started = time.perf_counter()
        fn(batch)
        sync()
        batch_times.append(time.perf_counter() - batch_started)
        total += len(batch)
    elapsed = time.perf_counter() - started
    return {
        "batch_size": float(batch_size),
        "num_texts": float(total),
        "total_seconds": elapsed,
        "texts_per_second": total / elapsed,
        "ms_per_text": elapsed * 1000.0 / total,
        "mean_batch_ms": statistics.mean(batch_times) * 1000.0,
        "p50_batch_ms": statistics.median(batch_times) * 1000.0,
        "p95_batch_ms": p95(batch_times) * 1000.0,
    }


def make_trt_options(args: argparse.Namespace, name: str, fp16: bool, int8: bool) -> tuple[str, dict[str, Any]]:
    cache_dir = args.engine_cache_dir / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    return (
        "TensorrtExecutionProvider",
        {
            "device_id": 0,
            "trt_fp16_enable": fp16,
            "trt_int8_enable": int8,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
            "trt_timing_cache_enable": True,
            "trt_profile_min_shapes": f"input_ids:1x{args.max_seq_length},attention_mask:1x{args.max_seq_length},token_type_ids:1x{args.max_seq_length}",
            "trt_profile_opt_shapes": f"input_ids:32x{args.max_seq_length},attention_mask:32x{args.max_seq_length},token_type_ids:32x{args.max_seq_length}",
            "trt_profile_max_shapes": f"input_ids:128x{args.max_seq_length},attention_mask:128x{args.max_seq_length},token_type_ids:128x{args.max_seq_length}",
        },
    )


def create_ort_session(mode: str, onnx_path: Path, args: argparse.Namespace) -> ort.InferenceSession:
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if mode == "onnx_cuda":
        providers: list[Any] = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    elif mode == "onnx_trt_fp16":
        cache_name = f"{onnx_path.parent.parent.name}_{onnx_path.stem}_fp16"
        providers = [
            make_trt_options(args, cache_name, fp16=True, int8=False),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    elif mode == "onnx_trt_int8":
        cache_name = f"{onnx_path.parent.parent.name}_{onnx_path.stem}_int8"
        providers = [
            make_trt_options(args, cache_name, fp16=True, int8=True),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    else:
        raise ValueError(mode)
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)
    print(f"{mode} actual providers for {onnx_path}: {session.get_providers()}")
    return session


def run_mode(mode: str, texts: dict[str, list[str]], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if mode == "torch_base_bf16":
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(args.base_model_dir, local_files_only=True).to(device).eval()
        fn = lambda batch: torch_encode(model, tokenizer, batch, device, args.max_seq_length, args.precision)
    elif mode == "torch_qat_bf16":
        tokenizer = AutoTokenizer.from_pretrained(args.qat_model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(args.qat_model_dir, local_files_only=True).to(device).eval()
        fn = lambda batch: torch_encode(model, tokenizer, batch, device, args.max_seq_length, args.precision)
    elif mode in {"onnx_cuda_base", "onnx_trt_fp16_base", "onnx_trt_int8_base"}:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, local_files_only=True)
        ort_mode = mode.removesuffix("_base").replace("onnx_", "onnx_")
        if ort_mode == "onnx_trt_fp16":
            session_mode = "onnx_trt_fp16"
        elif ort_mode == "onnx_trt_int8":
            session_mode = "onnx_trt_int8"
        else:
            session_mode = "onnx_cuda"
        session = create_ort_session(session_mode, args.base_onnx, args)
        fn = lambda batch: ort_encode(session, tokenizer, batch, args.max_seq_length)
    elif mode in {"onnx_cuda_qat", "onnx_trt_fp16_qat", "onnx_trt_int8_qat"}:
        tokenizer = AutoTokenizer.from_pretrained(args.qat_model_dir, local_files_only=True)
        session_mode = "onnx_cuda" if mode == "onnx_cuda_qat" else ("onnx_trt_fp16" if "fp16" in mode else "onnx_trt_int8")
        session = create_ort_session(session_mode, args.qat_onnx, args)
        fn = lambda batch: ort_encode(session, tokenizer, batch, args.max_seq_length)
    else:
        raise ValueError(mode)

    result: dict[str, Any] = {"mode": mode, "benchmarks": {}}
    for workload, workload_texts in texts.items():
        rows: list[dict[str, float]] = []
        for batch_size in args.batch_sizes:
            print(f"Benchmarking mode={mode} workload={workload} batch_size={batch_size}")
            rows.append(benchmark_callable(fn, workload_texts, batch_size, args.warmup_batches))
        result["benchmarks"][workload] = rows
    return result


def markdown(payload: dict[str, Any]) -> str:
    lines = ["# ORT / TensorRT Encoding Benchmark", ""]
    for workload in ("queries", "corpus"):
        lines.append(f"## {workload}")
        lines.append("")
        lines.append("| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for mode_result in payload["modes"]:
            for row in mode_result["benchmarks"].get(workload, []):
                lines.append(
                    f"| {mode_result['mode']} | {int(row['batch_size'])} | "
                    f"{row['texts_per_second']:.2f} | {row['ms_per_text']:.3f} | "
                    f"{row['p50_batch_ms']:.2f} | {row['p95_batch_ms']:.2f} |"
                )
        lines.append("")
        lines.append(f"## {workload} Speedup vs torch_base_bf16")
        lines.append("")
        lines.append("| Mode | Batch | Speedup |")
        lines.append("|---|---:|---:|")
        base = {
            int(row["batch_size"]): row["texts_per_second"]
            for mode_result in payload["modes"]
            if mode_result["mode"] == "torch_base_bf16"
            for row in mode_result["benchmarks"].get(workload, [])
        }
        for mode_result in payload["modes"]:
            if mode_result["mode"] == "torch_base_bf16":
                continue
            for row in mode_result["benchmarks"].get(workload, []):
                batch = int(row["batch_size"])
                if batch in base:
                    lines.append(
                        f"| {mode_result['mode']} | {batch} | "
                        f"{row['texts_per_second'] / base[batch]:.3f}x |"
                    )
        lines.append("")
    if payload["errors"]:
        lines.append("## Errors")
        lines.append("")
        for mode, error in payload["errors"].items():
            lines.append(f"- `{mode}`: `{error}`")
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime CUDA/TensorRT.")
    parser.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    parser.add_argument("--qat-model-dir", type=Path, default=QAT_MODEL_DIR)
    parser.add_argument("--base-onnx", type=Path, default=BASE_ONNX)
    parser.add_argument("--qat-onnx", type=Path, default=QAT_ONNX)
    parser.add_argument("--hotpotqa-dir", type=Path, default=HOTPOTQA_DIR)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=Path(str(OUTPUT_JSON).replace(".json", ".md")))
    parser.add_argument("--engine-cache-dir", type=Path, default=Path(r"F:\bge_qat\eval_cache\trt_engines"))
    parser.add_argument(
        "--modes",
        default="torch_base_bf16,torch_qat_bf16,onnx_cuda_base,onnx_trt_fp16_base,onnx_cuda_qat,onnx_trt_fp16_qat",
    )
    parser.add_argument("--batch-sizes", default="1,8,32,64,128")
    parser.add_argument("--num-queries", type=int, default=256)
    parser.add_argument("--num-corpus", type=int, default=1024)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--warmup-batches", type=int, default=3)
    args = parser.parse_args()
    args.modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    args.batch_sizes = [int(item) for item in args.batch_sizes.split(",") if item.strip()]
    return args


def main() -> int:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"ORT providers: {ort.get_available_providers()}")

    texts = load_hotpotqa_texts(args.hotpotqa_dir, args.num_queries, args.num_corpus)
    payload: dict[str, Any] = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "ort_providers": ort.get_available_providers(),
        "base_onnx": str(args.base_onnx),
        "qat_onnx": str(args.qat_onnx),
        "max_seq_length": args.max_seq_length,
        "num_queries": len(texts["queries"]),
        "num_corpus": len(texts["corpus"]),
        "batch_sizes": args.batch_sizes,
        "modes": [],
        "errors": {},
    }
    for mode in args.modes:
        try:
            payload["modes"].append(run_mode(mode, texts, args, device))
        except Exception as exc:  # noqa: BLE001
            payload["errors"][mode] = repr(exc)
            print(f"Mode failed: {mode}: {exc}")
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
