"""MRL retrieval benchmark for v3 embeddings.

Approved G10 target:
  stage 1: 256-dim INT8 ANN recall with usearch
  stage 2: full 768-dim rerank over stage-1 candidates

This script intentionally does not fall back to Chroma/fp32. If usearch is
missing, it fails clearly so the dependency can be installed explicitly.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval_hotpotqa import compute_metrics, read_qrels


DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_OUTPUT_JSON = Path(r"F:\bge_qat\eval_cache\v3_mrl_retrieval.json")
DEFAULT_OUTPUT_MD = Path(r"F:\bge_qat\eval_cache\v3_mrl_retrieval.md")


def load_memmap(path: Path, dtype: str, shape: tuple[int, ...]) -> np.memmap:
    return np.memmap(path, dtype=np.dtype(dtype), mode="r", shape=shape)


def load_meta(meta_path: Path, limit: int | None) -> tuple[int, int]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    count = int(meta["count"])
    dim = int(meta["dim"])
    if limit is not None:
        count = min(count, limit)
    return count, dim


def load_query_ids(hotpotqa_dir: Path, split: str, limit: int | None) -> list[str]:
    qrels = read_qrels(hotpotqa_dir / "qrels" / f"{split}.tsv")
    ids: list[str] = []
    with (hotpotqa_dir / "queries.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid not in qrels:
                continue
            ids.append(qid)
            if limit is not None and len(ids) >= limit:
                break
    return ids


def quantize_unit_embeddings_int8(vectors: np.ndarray) -> np.ndarray:
    clipped = np.clip(vectors, -1.0, 1.0)
    return np.rint(clipped * 127.0).astype(np.int8)


def p95(values: list[float]) -> float:
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values) if values else 0.0


def build_usearch_index(args: argparse.Namespace, vectors_i8: np.ndarray) -> Any:
    try:
        from usearch.index import Index
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "usearch is required for G10. Install it explicitly; do not fall back to Chroma/fp32."
        ) from exc

    index = Index(
        ndim=vectors_i8.shape[1],
        metric=args.metric,
        dtype="i8",
        connectivity=args.connectivity,
        expansion_add=args.expansion_add,
        expansion_search=args.expansion_search,
    )
    keys = np.arange(vectors_i8.shape[0], dtype=np.uint64)
    start = time.perf_counter()
    for offset in range(0, vectors_i8.shape[0], args.add_batch_size):
        end = min(offset + args.add_batch_size, vectors_i8.shape[0])
        index.add(keys[offset:end], vectors_i8[offset:end])
        if end % args.log_every < args.add_batch_size or end == vectors_i8.shape[0]:
            elapsed = time.perf_counter() - start
            print(f"Added {end}/{vectors_i8.shape[0]} vectors ({end / max(elapsed, 1e-9):.1f} rows/s)")
    return index


def search_usearch(index: Any, queries_i8: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, float]]:
    rows: list[np.ndarray] = []
    batch_times: list[float] = []
    started = time.perf_counter()
    for offset in range(0, queries_i8.shape[0], args.search_batch_size):
        batch = queries_i8[offset : offset + args.search_batch_size]
        batch_started = time.perf_counter()
        matches = index.search(batch, args.candidate_k)
        batch_times.append(time.perf_counter() - batch_started)
        keys = np.asarray(matches.keys, dtype=np.int64)
        if keys.ndim == 1:
            keys = keys.reshape(batch.shape[0], -1)
        rows.append(keys)
    elapsed = time.perf_counter() - started
    candidates = np.concatenate(rows, axis=0)
    stats = {
        "ann_seconds": elapsed,
        "ann_qps": queries_i8.shape[0] / max(elapsed, 1e-9),
        "ann_ms_per_query": elapsed * 1000.0 / max(queries_i8.shape[0], 1),
        "ann_p50_batch_ms": statistics.median(batch_times) * 1000.0 if batch_times else 0.0,
        "ann_p95_batch_ms": p95(batch_times) * 1000.0,
    }
    return candidates, stats


@torch.inference_mode()
def rerank_full_dim(
    query_full: np.ndarray,
    corpus_full: np.ndarray,
    candidates: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    query_tensor = torch.from_numpy(np.asarray(query_full, dtype=np.float16)).to(device)
    top_doc_rows: list[np.ndarray] = []
    batch_times: list[float] = []
    started = time.perf_counter()

    for offset in range(0, query_tensor.shape[0], args.rerank_batch_size):
        end = min(offset + args.rerank_batch_size, query_tensor.shape[0])
        q = query_tensor[offset:end].float()
        cand = candidates[offset:end]
        batch_started = time.perf_counter()
        batch_result = []
        for row_idx, candidate_indices in enumerate(cand):
            docs = np.asarray(corpus_full[candidate_indices], dtype=np.float16)
            doc_tensor = torch.from_numpy(docs).to(device).float()
            scores = q[row_idx : row_idx + 1] @ doc_tensor.T
            k = min(args.top_k, scores.shape[1])
            _, order = torch.topk(scores, k=k, dim=1)
            batch_result.append(candidate_indices[order.cpu().numpy()[0]])
        batch_times.append(time.perf_counter() - batch_started)
        top_doc_rows.extend(np.asarray(batch_result, dtype=np.int64))
    elapsed = time.perf_counter() - started
    return np.asarray(top_doc_rows, dtype=np.int64), {
        "rerank_seconds": elapsed,
        "rerank_qps": query_tensor.shape[0] / max(elapsed, 1e-9),
        "rerank_ms_per_query": elapsed * 1000.0 / max(query_tensor.shape[0], 1),
        "rerank_p50_batch_ms": statistics.median(batch_times) * 1000.0 if batch_times else 0.0,
        "rerank_p95_batch_ms": p95(batch_times) * 1000.0,
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = ["# V3 MRL Retrieval Benchmark", ""]
    lines.append("## Storage")
    lines.append("")
    lines.append("| Item | GB |")
    lines.append("|---|---:|")
    for key, value in payload["storage"].items():
        lines.append(f"| {key} | {value / (1024**3):.3f} |")
    lines.append("")
    lines.append("## Speed")
    lines.append("")
    lines.append("| Stage | QPS | ms/query | P50 batch ms | P95 batch ms |")
    lines.append("|---|---:|---:|---:|---:|")
    ann = payload["ann"]
    rerank = payload["rerank"]
    lines.append(
        f"| 256d INT8 usearch ANN | {ann['ann_qps']:.2f} | {ann['ann_ms_per_query']:.3f} | "
        f"{ann['ann_p50_batch_ms']:.2f} | {ann['ann_p95_batch_ms']:.2f} |"
    )
    lines.append(
        f"| 768d rerank | {rerank['rerank_qps']:.2f} | {rerank['rerank_ms_per_query']:.3f} | "
        f"{rerank['rerank_p50_batch_ms']:.2f} | {rerank['rerank_p95_batch_ms']:.2f} |"
    )
    lines.append("")
    lines.append("## Quality")
    lines.append("")
    lines.append("| NDCG@10 | NDCG@100 | Recall@100 | MRR |")
    lines.append("|---:|---:|---:|---:|")
    m = payload["metrics"]
    lines.append(f"| {m['NDCG@10']:.4f} | {m['NDCG@100']:.4f} | {m['Recall@100']:.4f} | {m['MRR']:.4f} |")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MRL 256d INT8 ANN + 768d rerank.")
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--corpus-embeddings", type=Path, required=True)
    parser.add_argument("--corpus-ids", type=Path, required=True)
    parser.add_argument("--corpus-meta", type=Path, required=True)
    parser.add_argument("--query-embeddings", type=Path, required=True)
    parser.add_argument("--query-meta", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--limit-corpus", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--truncate-dim", type=int, default=256)
    parser.add_argument("--candidate-k", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--metric", default="cos")
    parser.add_argument("--connectivity", type=int, default=16)
    parser.add_argument("--expansion-add", type=int, default=128)
    parser.add_argument("--expansion-search", type=int, default=64)
    parser.add_argument("--add-batch-size", type=int, default=50000)
    parser.add_argument("--search-batch-size", type=int, default=128)
    parser.add_argument("--rerank-batch-size", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=500000)
    parser.add_argument("--save-index", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    corpus_count, dim = load_meta(args.corpus_meta, args.limit_corpus)
    query_count, query_dim = load_meta(args.query_meta, args.limit_queries)
    if dim != query_dim:
        raise ValueError(f"Corpus/query dim mismatch: {dim} vs {query_dim}")
    if args.truncate_dim > dim:
        raise ValueError(f"truncate_dim={args.truncate_dim} > dim={dim}")

    corpus = load_memmap(args.corpus_embeddings, "float16", (corpus_count, dim))
    corpus_ids = load_memmap(args.corpus_ids, "uint64", (corpus_count,))
    queries = load_memmap(args.query_embeddings, "float16", (query_count, dim))
    query_ids = load_query_ids(args.hotpotqa_dir, args.qrels_split, args.limit_queries)
    if len(query_ids) != query_count:
        raise ValueError(f"query id count mismatch: {len(query_ids)} vs {query_count}")

    corpus_256_i8 = quantize_unit_embeddings_int8(np.asarray(corpus[:, : args.truncate_dim], dtype=np.float32))
    query_256_i8 = quantize_unit_embeddings_int8(np.asarray(queries[:, : args.truncate_dim], dtype=np.float32))

    index = build_usearch_index(args, corpus_256_i8)
    if args.save_index is not None:
        args.save_index.parent.mkdir(parents=True, exist_ok=True)
        index.save(str(args.save_index))

    candidates, ann_stats = search_usearch(index, query_256_i8, args)
    top_indices, rerank_stats = rerank_full_dim(np.asarray(queries), corpus, candidates, args)
    top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)

    storage = {
        "768d_fp32_dense_estimate": corpus_count * dim * 4,
        "768d_fp16_dense_cache": corpus_count * dim * 2,
        "256d_int8_vectors": corpus_count * args.truncate_dim,
    }
    if args.save_index is not None and args.save_index.exists():
        storage["usearch_index_file"] = args.save_index.stat().st_size

    payload = {
        "corpus_count": corpus_count,
        "query_count": query_count,
        "dim": dim,
        "truncate_dim": args.truncate_dim,
        "candidate_k": args.candidate_k,
        "top_k": args.top_k,
        "storage": storage,
        "ann": ann_stats,
        "rerank": rerank_stats,
        "metrics": metrics,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
