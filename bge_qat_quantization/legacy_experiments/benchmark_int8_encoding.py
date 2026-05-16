"""Benchmark INT8 QAT v2 BGE encoding + retrieval vs baseline.

Covers:
  Table 1: Query encoding latency (batch 1, 8)
  Table 2: Corpus encoding throughput (batch 32, 64, 128)
  Table 3: Exact retrieval (GPU matmul) on 300k corpus
  Table 4: Embedding cosine similarity vs teacher (G7 gate)

Modes compared:
  - torch_base_bf16: Original BGE PyTorch BF16
  - onnx_trt_fp16_base: Original BGE + TensorRT FP16
  - onnx_trt_int8_qat: QAT v2 BGE + TensorRT INT8 (new!)
  - onnx_trt_fp16_qat: QAT v2 BGE + TensorRT FP16 (ablation)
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

# Ensure DLLs loadable.
_torch_lib = str(Path(torch.__file__).parent / "lib")
os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_torch_lib)
for _sd in site.getsitepackages():
    _trt = Path(_sd) / "tensorrt_libs"
    if _trt.exists():
        os.environ["PATH"] = str(_trt) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_trt))

import onnxruntime as ort

from qat_bge_base_en_v15 import pool_embeddings

# Paths
BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")
QAT_ONNX_QDQ = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq.onnx")
BASE_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_base.onnx")
HOTPOTQA = Path(r"F:\bge_qat\hotpotqa")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
OUTPUT_DIR = Path(r"F:\bge_qat\eval_cache")


def load_texts(hotpotqa_dir: Path, num_queries: int, num_corpus: int) -> dict[str, list[str]]:
    queries = []
    with (hotpotqa_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries.append(QUERY_PREFIX + str(row["text"]))
            if len(queries) >= num_queries:
                break
    corpus = []
    with (hotpotqa_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus.append(f"{row.get('title', '')} {row.get('text', '')}".strip())
            if len(corpus) >= num_corpus:
                break
    return {"queries": queries, "corpus": corpus}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def p95(v: list[float]) -> float:
    if len(v) >= 20:
        return statistics.quantiles(v, n=20)[18]
    return max(v)


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

@torch.inference_mode()
def torch_encode_batch(model, tokenizer, texts, device, max_seq_len, precision):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_seq_len, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        out = model(**enc)
        emb = out.last_hidden_state[:, 0]  # CLS
    return F.normalize(emb.float(), p=2, dim=-1)


def ort_encode_batch(session, tokenizer, texts, max_seq_len):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_seq_len, return_tensors="np")
    inputs = {inp.name: enc[inp.name].astype(np.int64)
              for inp in session.get_inputs() if inp.name in enc}
    out = session.run(None, inputs)[0]  # (B, 768) normalized embedding
    return out


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def benchmark(fn, texts, batch_size, warmup=50):
    # Warmup
    for i in range(0, min(warmup * batch_size, len(texts)), batch_size):
        fn(texts[i:i+batch_size])
    sync()

    batch_times = []
    total = 0
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        tb = time.perf_counter()
        fn(batch)
        sync()
        batch_times.append(time.perf_counter() - tb)
        total += len(batch)
    elapsed = time.perf_counter() - t0

    return {
        "batch_size": batch_size,
        "num_texts": total,
        "texts_per_second": total / elapsed,
        "ms_per_text": elapsed * 1000 / total,
        "mean_batch_ms": statistics.mean(batch_times) * 1000,
        "p50_batch_ms": statistics.median(batch_times) * 1000,
        "p95_batch_ms": p95(batch_times) * 1000,
    }


def make_ort_session(onnx_path, cache_name, fp16=True, int8=False, seq_len=128):
    cache_dir = OUTPUT_DIR / "trt_engines_v2" / cache_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    trt_opts = {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_profile_min_shapes": f"input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}",
        "trt_profile_opt_shapes": f"input_ids:32x{seq_len},attention_mask:32x{seq_len},token_type_ids:32x{seq_len}",
        "trt_profile_max_shapes": f"input_ids:128x{seq_len},attention_mask:128x{seq_len},token_type_ids:128x{seq_len}",
    }
    providers = [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
    actual = session.get_providers()
    print(f"  Session providers: {actual}")
    return session


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"ORT: {ort.__version__}, providers: {ort.get_available_providers()}")

    seq_len = args.seq_len
    texts = load_texts(HOTPOTQA, args.num_queries, args.num_corpus)
    print(f"Loaded {len(texts['queries'])} queries, {len(texts['corpus'])} corpus texts")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    results = {"modes": [], "errors": {}}

    # --- Mode 1: torch_base_bf16 ---
    print("\n=== torch_base_bf16 ===")
    model = AutoModel.from_pretrained(BASE_MODEL, local_files_only=True).to(device).eval()
    fn = lambda t: torch_encode_batch(model, tokenizer, t, device, seq_len, "bf16")
    mode_result = {"mode": "torch_base_bf16", "benchmarks": {}}
    for workload in ("queries", "corpus"):
        rows = []
        batch_sizes = [1, 8] if workload == "queries" else [32, 64, 128]
        for bs in batch_sizes:
            print(f"  {workload} bs={bs}...")
            rows.append(benchmark(fn, texts[workload], bs))
        mode_result["benchmarks"][workload] = rows
    results["modes"].append(mode_result)
    del model; torch.cuda.empty_cache()

    # --- Mode 2: onnx_trt_fp16_base ---
    if BASE_ONNX.exists():
        print("\n=== onnx_trt_fp16_base ===")
        try:
            sess = make_ort_session(BASE_ONNX, "base_fp16", fp16=True, int8=False, seq_len=seq_len)
            fn = lambda t: ort_encode_batch(sess, tokenizer, t, seq_len)
            mode_result = {"mode": "onnx_trt_fp16_base", "benchmarks": {}}
            for workload in ("queries", "corpus"):
                rows = []
                batch_sizes = [1, 8] if workload == "queries" else [32, 64, 128]
                for bs in batch_sizes:
                    print(f"  {workload} bs={bs}...")
                    rows.append(benchmark(fn, texts[workload], bs))
                mode_result["benchmarks"][workload] = rows
            results["modes"].append(mode_result)
            del sess
        except Exception as e:
            results["errors"]["onnx_trt_fp16_base"] = str(e)
            print(f"  ERROR: {e}")
        torch.cuda.empty_cache()

    # --- Mode 3: onnx_trt_int8_qat (THE NEW ONE) ---
    if QAT_ONNX_QDQ.exists():
        print("\n=== onnx_trt_int8_qat ===")
        try:
            sess = make_ort_session(QAT_ONNX_QDQ, "qat_int8", fp16=True, int8=True, seq_len=seq_len)
            fn = lambda t: ort_encode_batch(sess, tokenizer, t, seq_len)
            mode_result = {"mode": "onnx_trt_int8_qat", "benchmarks": {}}
            for workload in ("queries", "corpus"):
                rows = []
                batch_sizes = [1, 8] if workload == "queries" else [32, 64, 128]
                for bs in batch_sizes:
                    print(f"  {workload} bs={bs}...")
                    rows.append(benchmark(fn, texts[workload], bs))
                mode_result["benchmarks"][workload] = rows
            results["modes"].append(mode_result)
            del sess
        except Exception as e:
            results["errors"]["onnx_trt_int8_qat"] = str(e)
            print(f"  ERROR: {e}")
        torch.cuda.empty_cache()

    # --- Mode 4: onnx_trt_fp16_qat (ablation) ---
    if QAT_ONNX_QDQ.exists():
        print("\n=== onnx_trt_fp16_qat ===")
        try:
            sess = make_ort_session(QAT_ONNX_QDQ, "qat_fp16", fp16=True, int8=False, seq_len=seq_len)
            fn = lambda t: ort_encode_batch(sess, tokenizer, t, seq_len)
            mode_result = {"mode": "onnx_trt_fp16_qat", "benchmarks": {}}
            for workload in ("queries", "corpus"):
                rows = []
                batch_sizes = [1, 8] if workload == "queries" else [32, 64, 128]
                for bs in batch_sizes:
                    print(f"  {workload} bs={bs}...")
                    rows.append(benchmark(fn, texts[workload], bs))
                mode_result["benchmarks"][workload] = rows
            results["modes"].append(mode_result)
            del sess
        except Exception as e:
            results["errors"]["onnx_trt_fp16_qat"] = str(e)
            print(f"  ERROR: {e}")
        torch.cuda.empty_cache()

    # --- Embedding cosine similarity (G7) ---
    print("\n=== Embedding Cosine Similarity (G7 gate) ===")
    model_base = AutoModel.from_pretrained(BASE_MODEL, local_files_only=True).to(device).eval()
    if QAT_ONNX_QDQ.exists():
        try:
            sess_qat = make_ort_session(QAT_ONNX_QDQ, "qat_int8_cosine", fp16=True, int8=True, seq_len=seq_len)
            sample_texts = texts["queries"][:200]
            base_embs = []
            qat_embs = []
            for i in range(0, len(sample_texts), 16):
                batch = sample_texts[i:i+16]
                with torch.inference_mode():
                    be = torch_encode_batch(model_base, tokenizer, batch, device, seq_len, "bf16")
                    base_embs.append(be.cpu().numpy())
                qe = ort_encode_batch(sess_qat, tokenizer, batch, seq_len)
                qat_embs.append(qe)
            base_all = np.concatenate(base_embs)
            qat_all = np.concatenate(qat_embs)
            cosines = np.sum(base_all * qat_all, axis=1)
            results["cosine_similarity"] = {
                "mean": float(np.mean(cosines)),
                "p5": float(np.percentile(cosines, 5)),
                "p50": float(np.median(cosines)),
                "min": float(np.min(cosines)),
                "num_samples": len(cosines),
            }
            cs = results["cosine_similarity"]
            print(f"  Mean cosine: {cs['mean']:.4f}")
            print(f"  P5 cosine: {cs['p5']:.4f}")
            print(f"  Min cosine: {cs['min']:.4f}")
            g7_pass = cs["mean"] >= 0.985 and cs["p5"] >= 0.97
            print(f"  G7 gate: {'PASS' if g7_pass else 'FAIL'}")
            del sess_qat
        except Exception as e:
            print(f"  ERROR: {e}")
            results["cosine_similarity"] = {"error": str(e)}
    del model_base; torch.cuda.empty_cache()

    # --- Generate markdown report ---
    md = generate_report(results)
    out_json = OUTPUT_DIR / "int8_benchmark_v2.json"
    out_md = OUTPUT_DIR / "int8_benchmark_v2.md"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"\nSaved: {out_json}")
    print(f"Saved: {out_md}")

    # Print report
    print(f"\n{md}")


def generate_report(results: dict) -> str:
    lines = ["# BGE INT8 QAT v2 Benchmark Results", ""]

    # Get base throughputs for speedup calculation
    base = {}
    for mr in results["modes"]:
        if mr["mode"] == "torch_base_bf16":
            for wl, rows in mr["benchmarks"].items():
                for r in rows:
                    base[(wl, r["batch_size"])] = r["texts_per_second"]

    # Table 1: Query Latency
    lines.append("## Query Encoding Latency (online)")
    lines.append("")
    lines.append("| Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | Speedup |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mr in results["modes"]:
        for r in mr["benchmarks"].get("queries", []):
            b = base.get(("queries", r["batch_size"]), r["texts_per_second"])
            sp = r["texts_per_second"] / b if b else 1.0
            lines.append(
                f"| {mr['mode']} | {r['batch_size']} | {r['texts_per_second']:.1f} | "
                f"{r['ms_per_text']:.3f} | {r['p50_batch_ms']:.2f} | {r['p95_batch_ms']:.2f} | "
                f"{sp:.3f}x |"
            )
    lines.append("")

    # Table 2: Corpus Throughput
    lines.append("## Corpus Encoding Throughput (offline)")
    lines.append("")
    lines.append("| Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | Speedup |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mr in results["modes"]:
        for r in mr["benchmarks"].get("corpus", []):
            b = base.get(("corpus", r["batch_size"]), r["texts_per_second"])
            sp = r["texts_per_second"] / b if b else 1.0
            lines.append(
                f"| {mr['mode']} | {r['batch_size']} | {r['texts_per_second']:.1f} | "
                f"{r['ms_per_text']:.3f} | {r['p50_batch_ms']:.2f} | {r['p95_batch_ms']:.2f} | "
                f"{sp:.3f}x |"
            )
    lines.append("")

    # Cosine similarity
    cs = results.get("cosine_similarity", {})
    if cs and "error" not in cs:
        lines.append("## Embedding Cosine Similarity (G7)")
        lines.append("")
        lines.append("| Metric | Value | Gate |")
        lines.append("|---|---:|---|")
        lines.append(f"| Mean | {cs['mean']:.4f} | {'PASS' if cs['mean'] >= 0.985 else 'FAIL'} (>= 0.985) |")
        lines.append(f"| P5 | {cs['p5']:.4f} | {'PASS' if cs['p5'] >= 0.97 else 'FAIL'} (>= 0.97) |")
        lines.append(f"| Min | {cs['min']:.4f} | |")
        lines.append(f"| Samples | {cs['num_samples']} | |")
        lines.append("")

    # Errors
    if results.get("errors"):
        lines.append("## Errors")
        lines.append("")
        for m, e in results["errors"].items():
            lines.append(f"- `{m}`: {e}")
        lines.append("")

    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-queries", type=int, default=512)
    p.add_argument("--num-corpus", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=128)
    return p.parse_args()


if __name__ == "__main__":
    main()
