"""Encoding benchmark matrix for v2-fix and v3 INT8 experiments.

This script is intentionally matrix-driven. It reports:
  * PyTorch BF16 base
  * TensorRT FP16 base
  * v2 INT8
  * v2-fix INT8
  * v3 smoothquant-only INT8
  * v3 core INT8
  * v3 full INT8
  * optional v3 FP16 ablations

It does not call export or train. Missing ONNX paths are skipped and recorded.
"""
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


BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")
HOTPOTQA = Path(r"F:\bge_qat\hotpotqa")
OUTPUT_JSON = Path(r"F:\bge_qat\eval_cache\v3_int8_encoding_benchmark.json")
OUTPUT_MD = Path(r"F:\bge_qat\eval_cache\v3_int8_encoding_benchmark.md")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def add_runtime_dll_paths() -> None:
    torch_lib = Path(torch.__file__).parent / "lib"
    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(torch_lib))
    for site_dir in site.getsitepackages():
        trt_libs = Path(site_dir) / "tensorrt_libs"
        if trt_libs.exists():
            os.environ["PATH"] = str(trt_libs) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(trt_libs))


add_runtime_dll_paths()
import onnxruntime as ort


def load_texts(hotpotqa_dir: Path, num_queries: int, num_corpus: int) -> dict[str, list[str]]:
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
            corpus.append(f"{row.get('title', '')} {row.get('text', '')}".strip())
            if len(corpus) >= num_corpus:
                break
    return {"queries": queries, "corpus": corpus}


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def p95(values: list[float]) -> float:
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values) if values else 0.0


@torch.inference_mode()
def torch_encode_batch(model: Any, tokenizer: Any, texts: list[str], device: torch.device, seq_len: int) -> np.ndarray:
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(**encoded)
        emb = output.last_hidden_state[:, 0]
    return F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()


def ort_encode_batch(session: ort.InferenceSession, tokenizer: Any, texts: list[str], seq_len: int) -> np.ndarray:
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    inputs = {
        item.name: encoded[item.name].astype(np.int64)
        for item in session.get_inputs()
        if item.name in encoded
    }
    return session.run(None, inputs)[0]


def benchmark(fn: Any, texts: list[str], batch_size: int, warmup_batches: int) -> dict[str, float]:
    for start in range(0, min(len(texts), warmup_batches * batch_size), batch_size):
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
        "texts_per_second": total / max(elapsed, 1e-9),
        "ms_per_text": elapsed * 1000.0 / max(total, 1),
        "p50_batch_ms": statistics.median(batch_times) * 1000.0 if batch_times else 0.0,
        "p95_batch_ms": p95(batch_times) * 1000.0,
    }


def make_trt_session(
    onnx_path: Path,
    cache_dir: Path,
    fp16: bool,
    int8: bool,
    seq_len: int,
) -> ort.InferenceSession:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [
        (
            "TensorrtExecutionProvider",
            {
                "device_id": 0,
                "trt_fp16_enable": fp16,
                "trt_int8_enable": int8,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
                "trt_timing_cache_enable": True,
                "trt_profile_min_shapes": f"input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}",
                "trt_profile_opt_shapes": f"input_ids:32x{seq_len},attention_mask:32x{seq_len},token_type_ids:32x{seq_len}",
                "trt_profile_max_shapes": f"input_ids:128x{seq_len},attention_mask:128x{seq_len},token_type_ids:128x{seq_len}",
            },
        ),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(onnx_path), sess_options, providers=providers)
    print(f"Session for {onnx_path.name}: {session.get_providers()}")
    return session


def run_mode(mode: dict[str, Any], texts: dict[str, list[str]], tokenizer: Any, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if mode["kind"] == "torch_base":
        model = AutoModel.from_pretrained(args.base_model, local_files_only=True).to(device).eval()
        fn = lambda batch: torch_encode_batch(model, tokenizer, batch, device, args.seq_len)
    else:
        onnx_path = Path(mode["onnx"])
        if not onnx_path.exists():
            raise FileNotFoundError(onnx_path)
        session = make_trt_session(
            onnx_path,
            args.engine_cache_dir / mode["name"],
            fp16=mode.get("fp16", True),
            int8=mode.get("int8", False),
            seq_len=args.seq_len,
        )
        fn = lambda batch: ort_encode_batch(session, tokenizer, batch, args.seq_len)

    result: dict[str, Any] = {"mode": mode["name"], "benchmarks": {}}
    for workload in ("queries", "corpus"):
        rows = []
        batch_sizes = args.query_batch_sizes if workload == "queries" else args.corpus_batch_sizes
        for batch_size in batch_sizes:
            print(f"Benchmarking mode={mode['name']} workload={workload} batch={batch_size}")
            rows.append(benchmark(fn, texts[workload], batch_size, args.warmup_batches))
        result["benchmarks"][workload] = rows
    return result


def cosine_gate(
    base_model: Any,
    tokenizer: Any,
    session: ort.InferenceSession,
    texts: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    base_rows = []
    test_rows = []
    sample = texts[: args.cosine_samples]
    for start in range(0, len(sample), args.cosine_batch_size):
        batch = sample[start : start + args.cosine_batch_size]
        base_rows.append(torch_encode_batch(base_model, tokenizer, batch, device, args.seq_len))
        test_rows.append(ort_encode_batch(session, tokenizer, batch, args.seq_len))
    base = np.concatenate(base_rows)
    test = np.concatenate(test_rows)
    cos = np.sum(base * test, axis=1)
    return {
        "mean": float(np.mean(cos)),
        "p5": float(np.percentile(cos, 5)),
        "p50": float(np.percentile(cos, 50)),
        "min": float(np.min(cos)),
        "samples": float(len(cos)),
        "g7_pass": bool(np.mean(cos) >= 0.985 and np.percentile(cos, 5) >= 0.970),
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = ["# BGE INT8 Encoding Benchmark v3", ""]
    for workload in ("queries", "corpus"):
        lines.append(f"## {workload}")
        lines.append("")
        lines.append("| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms | Speedup vs torch BF16 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        base = {}
        for mode in payload["modes"]:
            if mode["mode"] == "torch_base_bf16":
                for row in mode["benchmarks"].get(workload, []):
                    base[int(row["batch_size"])] = row["texts_per_second"]
        for mode in payload["modes"]:
            for row in mode["benchmarks"].get(workload, []):
                batch = int(row["batch_size"])
                speedup = row["texts_per_second"] / base.get(batch, row["texts_per_second"])
                lines.append(
                    f"| {mode['mode']} | {batch} | {row['texts_per_second']:.1f} | "
                    f"{row['ms_per_text']:.3f} | {row['p50_batch_ms']:.2f} | "
                    f"{row['p95_batch_ms']:.2f} | {speedup:.3f}x |"
                )
        lines.append("")
    if payload.get("cosine"):
        lines.append("## G7 Cosine")
        lines.append("")
        lines.append("| Mode | Mean | P5 | Min | Gate |")
        lines.append("|---|---:|---:|---:|---|")
        for mode, row in payload["cosine"].items():
            lines.append(
                f"| {mode} | {row['mean']:.4f} | {row['p5']:.4f} | "
                f"{row['min']:.4f} | {'PASS' if row['g7_pass'] else 'FAIL'} |"
            )
        lines.append("")
    if payload.get("errors"):
        lines.append("## Errors")
        lines.append("")
        for name, error in payload["errors"].items():
            lines.append(f"- `{name}`: `{error}`")
    return "\n".join(lines)


def parse_modes(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {"name": "torch_base_bf16", "kind": "torch_base"},
        {"name": "trt_fp16_base", "kind": "onnx", "onnx": args.base_onnx, "fp16": True, "int8": False},
        {"name": "v2_int8", "kind": "onnx", "onnx": args.v2_onnx, "fp16": True, "int8": True},
        {"name": "v2_fix_int8", "kind": "onnx", "onnx": args.v2_fix_onnx, "fp16": True, "int8": True},
        {"name": "v3_smoothquant_only_int8", "kind": "onnx", "onnx": args.v3_smoothquant_only_onnx, "fp16": True, "int8": True},
        {"name": "v3_core_int8", "kind": "onnx", "onnx": args.v3_core_onnx, "fp16": True, "int8": True},
        {"name": "v3_full_int8", "kind": "onnx", "onnx": args.v3_full_onnx, "fp16": True, "int8": True},
        {"name": "v3_full_fp16_ablation", "kind": "onnx", "onnx": args.v3_full_onnx, "fp16": True, "int8": False},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark v3 INT8 encoding modes.")
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--hotpotqa-dir", type=Path, default=HOTPOTQA)
    parser.add_argument("--base-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_base.onnx"))
    parser.add_argument("--v2-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq.onnx"))
    parser.add_argument("--v2-fix-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq_folded_sim.onnx"))
    parser.add_argument("--v3-smoothquant-only-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-sq-only-int8\onnx\model_qdq_folded_sim.onnx"))
    parser.add_argument("--v3-core-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8\onnx\model_qdq_folded_sim.onnx"))
    parser.add_argument("--v3-full-onnx", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded_sim.onnx"))
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    parser.add_argument("--engine-cache-dir", type=Path, default=Path(r"F:\bge_qat\eval_cache\v3_trt_engines"))
    parser.add_argument("--num-queries", type=int, default=512)
    parser.add_argument("--num-corpus", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--query-batch-sizes", type=lambda s: [int(x) for x in s.split(",")], default=[1, 8])
    parser.add_argument("--corpus-batch-sizes", type=lambda s: [int(x) for x in s.split(",")], default=[32, 64, 128])
    parser.add_argument("--warmup-batches", type=int, default=50)
    parser.add_argument("--cosine-samples", type=int, default=200)
    parser.add_argument("--cosine-batch-size", type=int, default=16)
    parser.add_argument("--skip-cosine", action="store_true")
    parser.add_argument("--modes", default="all", help="Comma-separated mode names or 'all'.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"ORT providers: {ort.get_available_providers()}")

    texts = load_texts(args.hotpotqa_dir, args.num_queries, args.num_corpus)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    requested = None if args.modes == "all" else {item.strip() for item in args.modes.split(",") if item.strip()}
    payload: dict[str, Any] = {"modes": [], "errors": {}, "cosine": {}}

    for mode in parse_modes(args):
        if requested is not None and mode["name"] not in requested:
            continue
        try:
            payload["modes"].append(run_mode(mode, texts, tokenizer, args, device))
        except Exception as exc:  # noqa: BLE001
            payload["errors"][mode["name"]] = repr(exc)
            print(f"Mode failed: {mode['name']}: {exc}")
        finally:
            torch.cuda.empty_cache()

    if not args.skip_cosine:
        base_model = AutoModel.from_pretrained(args.base_model, local_files_only=True).to(device).eval()
        for mode in parse_modes(args):
            if mode["kind"] != "onnx" or not mode.get("int8"):
                continue
            if requested is not None and mode["name"] not in requested:
                continue
            onnx_path = Path(mode["onnx"])
            if not onnx_path.exists():
                continue
            try:
                session = make_trt_session(
                    onnx_path,
                    args.engine_cache_dir / f"{mode['name']}_cosine",
                    fp16=True,
                    int8=True,
                    seq_len=args.seq_len,
                )
                payload["cosine"][mode["name"]] = cosine_gate(
                    base_model, tokenizer, session, texts["queries"], args, device,
                )
            except Exception as exc:  # noqa: BLE001
                payload["errors"][f"{mode['name']}_cosine"] = repr(exc)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
