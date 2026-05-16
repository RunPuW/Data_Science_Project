"""Evaluate existing seq512 ONNX/TensorRT v6 corpus embeddings on full HotpotQA.

This script reuses the existing `v6_full_corpus_768_f16.memmap` produced by
`encode_full_corpus_v6.py` instead of re-encoding the 5.2M corpus. It rebuilds
the missing corpus id memmap, re-encodes only the test queries with the same
ONNX QDQ TensorRT path at seq_len=512, and runs full exact-search quality.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_hotpotqa import (  # noqa: E402
    DEFAULT_QUERY_PREFIX,
    compute_metrics,
    exact_search,
    iter_corpus,
    load_queries,
    read_qrels,
)
from eval_hotpotqa_v6 import OnnxQDQEncoder  # noqa: E402


DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")
DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000")
DEFAULT_TOKENIZER_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_ONNX_QDQ = DEFAULT_MODEL_DIR / "onnx" / "model_qdq_sim.onnx"
DEFAULT_CORPUS_EMB = DEFAULT_CACHE_DIR / "v6_full_corpus_768_f16.memmap"


def infer_count(path: Path, dim: int) -> int:
    item_size = np.dtype(np.float16).itemsize
    size = path.stat().st_size
    if size % (dim * item_size) != 0:
        raise ValueError(f"Unexpected memmap size for {path}: {size}")
    return size // (dim * item_size)


def build_encoder_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        tokenizer_dir=args.tokenizer_dir,
        max_seq_length=args.max_seq_length,
        dim=args.dim,
        engine_cache_dir=args.engine_cache_dir,
        trt_profile_batch_size=args.trt_profile_batch_size,
        onnx_qdq=args.onnx_qdq,
    )


def ensure_corpus_ids(args: argparse.Namespace, corpus_count: int) -> np.memmap:
    if args.corpus_ids.exists() and args.corpus_ids.stat().st_size == corpus_count * np.dtype(np.uint64).itemsize:
        return np.memmap(args.corpus_ids, dtype=np.uint64, mode="r", shape=(corpus_count,))

    ids = np.memmap(args.corpus_ids, dtype=np.uint64, mode="w+", shape=(corpus_count,))
    written = 0
    started = time.perf_counter()
    for doc_id, _text in iter_corpus(args.hotpotqa_dir / "corpus.jsonl", None):
        if written >= corpus_count:
            break
        ids[written] = np.uint64(doc_id)
        written += 1
        if written % args.log_every_docs == 0:
            elapsed = time.perf_counter() - started
            print(f"Built corpus ids: {written}/{corpus_count} ({written / max(elapsed, 1e-9):.1f} ids/s)")
    ids.flush()
    if written != corpus_count:
        raise RuntimeError(f"Corpus id count mismatch: wrote {written}, expected {corpus_count}")
    return np.memmap(args.corpus_ids, dtype=np.uint64, mode="r", shape=(corpus_count,))


def load_first_corpus_texts(args: argparse.Namespace, limit: int) -> list[str]:
    texts: list[str] = []
    for _doc_id, text in iter_corpus(args.hotpotqa_dir / "corpus.jsonl", limit):
        texts.append(text)
    return texts


def verify_existing_corpus(args: argparse.Namespace, encoder: OnnxQDQEncoder, corpus_emb: np.memmap) -> dict[str, Any]:
    if args.verify_first_docs <= 0:
        return {"enabled": False}
    texts = load_first_corpus_texts(args, args.verify_first_docs)
    fresh = encoder.encode(texts).astype(np.float32)
    cached = np.asarray(corpus_emb[: len(texts)]).astype(np.float32)
    fresh /= np.maximum(np.linalg.norm(fresh, axis=1, keepdims=True), 1e-12)
    cached /= np.maximum(np.linalg.norm(cached, axis=1, keepdims=True), 1e-12)
    cos = np.sum(fresh * cached, axis=1)
    report = {
        "enabled": True,
        "count": len(texts),
        "mean_cosine": float(np.mean(cos)),
        "min_cosine": float(np.min(cos)),
        "p1_cosine": float(np.percentile(cos, 1)),
    }
    print(f"Corpus cache verification: {report}")
    if report["mean_cosine"] < args.verify_mean_cosine_threshold:
        raise RuntimeError(
            "Existing corpus cache does not match fresh ONNX/TRT seq512 encoding: "
            f"mean cosine {report['mean_cosine']:.6f} < {args.verify_mean_cosine_threshold:.6f}"
        )
    return report


def ensure_query_embeddings(
    args: argparse.Namespace,
    encoder: OnnxQDQEncoder,
    query_ids: list[str],
    query_texts: list[str],
) -> tuple[np.memmap, dict[str, Any]]:
    if args.query_meta.exists() and args.query_emb.exists() and not args.rebuild_queries:
        meta = json.loads(args.query_meta.read_text(encoding="utf-8"))
        emb = np.memmap(args.query_emb, dtype=np.float16, mode="r", shape=(meta["count"], meta["dim"]))
        return emb, meta

    count = len(query_ids)
    emb = np.memmap(args.query_emb, dtype=np.float16, mode="w+", shape=(count, args.dim))
    started = time.perf_counter()
    for start in range(0, count, args.query_batch_size):
        end = min(start + args.query_batch_size, count)
        batch = [args.query_prefix + text for text in query_texts[start:end]]
        emb[start:end] = encoder.encode(batch)
        if end % 1024 < args.query_batch_size:
            elapsed = time.perf_counter() - started
            print(f"Encoded queries: {end}/{count} ({end / max(elapsed, 1e-9):.1f} q/s)")
    emb.flush()
    elapsed = time.perf_counter() - started
    meta = {
        "count": count,
        "dim": args.dim,
        "encoder": "onnx_qdq_trt",
        "onnx_qdq": str(args.onnx_qdq),
        "max_seq_length": args.max_seq_length,
        "query_ids": query_ids,
        "queries_per_second": count / max(elapsed, 1e-9),
    }
    args.query_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return np.memmap(args.query_emb, dtype=np.float16, mode="r", shape=(count, args.dim)), meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", default="v6_trt_int8_seq512_reuse")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--onnx-qdq", type=Path, default=DEFAULT_ONNX_QDQ)
    parser.add_argument("--engine-cache-dir", type=Path, default=DEFAULT_CACHE_DIR / "v6_full_hotpotqa_trt_cache" / "seq512_b64")
    parser.add_argument("--existing-corpus-emb", type=Path, default=DEFAULT_CORPUS_EMB)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--trt-profile-batch-size", type=int, default=64)
    parser.add_argument("--query-batch-size", type=int, default=64)
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--verify-first-docs", type=int, default=64)
    parser.add_argument("--verify-mean-cosine-threshold", type=float, default=0.999)
    parser.add_argument("--rebuild-queries", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--log-every-docs", type=int, default=500000)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.corpus_ids = args.cache_dir / f"{args.cache_prefix}_corpus_ids.u64.memmap"
    args.query_emb = args.cache_dir / f"{args.cache_prefix}_query_768_f16.memmap"
    args.query_meta = args.cache_dir / f"{args.cache_prefix}_query_meta.json"
    args.metrics = args.cache_dir / f"{args.cache_prefix}_hotpotqa_{args.qrels_split}_metrics.json"
    return args


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Existing corpus embedding: {args.existing_corpus_emb}")

    corpus_count = infer_count(args.existing_corpus_emb, args.dim)
    corpus_emb = np.memmap(args.existing_corpus_emb, dtype=np.float16, mode="r", shape=(corpus_count, args.dim))
    corpus_ids = ensure_corpus_ids(args, corpus_count)

    encoder = OnnxQDQEncoder(build_encoder_args(args), "onnx_qdq_trt")
    verification = verify_existing_corpus(args, encoder, corpus_emb)

    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, None)
    query_emb, query_meta = ensure_query_embeddings(args, encoder, query_ids, query_texts)

    payload: dict[str, Any] = {
        "encoder": "onnx_qdq_trt",
        "onnx_qdq": str(args.onnx_qdq),
        "existing_corpus_emb": str(args.existing_corpus_emb),
        "cache_prefix": args.cache_prefix,
        "max_seq_length": args.max_seq_length,
        "corpus_count": corpus_count,
        "query_meta": {k: v for k, v in query_meta.items() if k != "query_ids"},
        "corpus_cache_verification": verification,
    }

    if not args.skip_search:
        started = time.perf_counter()
        top_indices = exact_search(np.asarray(query_emb), corpus_emb, args.top_k, device, args)
        elapsed = time.perf_counter() - started
        top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
        metrics = compute_metrics(query_ids, top_doc_ids, qrels)
        payload["exact_search"] = {
            "seconds": elapsed,
            "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
            "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        }
        payload["metrics"] = metrics
        print(json.dumps({"metrics": metrics, "exact_search": payload["exact_search"]}, indent=2))

    args.metrics.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics/report: {args.metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
