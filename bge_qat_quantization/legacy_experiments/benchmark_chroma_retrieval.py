from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import torch
from chromadb.config import Settings

from eval_hotpotqa import (
    DEFAULT_QUERY_PREFIX,
    compute_metrics,
    encode_queries,
    exact_search,
    load_model,
    load_queries,
    read_qrels,
)


DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-int8")
DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")
DEFAULT_CORPUS_EMB = DEFAULT_CACHE_DIR / "qat_int8_1000steps_hotpotqa_test.emb.f16.memmap"
DEFAULT_CORPUS_IDS = DEFAULT_CACHE_DIR / "qat_int8_1000steps_hotpotqa_test.ids.u64.memmap"
DEFAULT_CORPUS_META = DEFAULT_CACHE_DIR / "qat_int8_1000steps_hotpotqa_test.meta.json"
DEFAULT_PERSIST_DIR = DEFAULT_CACHE_DIR / "chroma_qat_100k"
DEFAULT_OUTPUT_JSON = DEFAULT_CACHE_DIR / "chroma_retrieval_benchmark.json"
DEFAULT_OUTPUT_MD = DEFAULT_CACHE_DIR / "chroma_retrieval_benchmark.md"


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def load_corpus_cache(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    meta = json.loads(args.corpus_meta.read_text(encoding="utf-8"))
    dim = int(meta["dim"])
    total = int(meta["count"])
    count = min(total, args.limit_corpus) if args.limit_corpus else total
    embeddings = np.memmap(args.corpus_embeddings, dtype=np.float16, mode="r", shape=(total, dim))[:count]
    ids = np.memmap(args.corpus_ids, dtype=np.uint64, mode="r", shape=(total,))[:count]
    return embeddings, ids, meta | {"loaded_count": count, "source_count": total, "dim": dim}


def query_cache_path(args: argparse.Namespace) -> Path:
    model_name = str(args.model_dir).replace("\\", "_").replace("/", "_").replace(":", "")
    limit = "full" if args.limit_queries is None else str(args.limit_queries)
    return args.cache_dir / f"{model_name}_hotpotqa_{args.qrels_split}_queries_{limit}.f16.npy"


def load_or_encode_queries(args: argparse.Namespace, device: torch.device) -> tuple[list[str], np.ndarray, dict[str, set[int]]]:
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, args.limit_queries)
    cache_path = args.query_embeddings_npy or query_cache_path(args)
    if cache_path.exists() and not args.rebuild_query_cache:
        query_embeddings = np.load(cache_path)
        if query_embeddings.shape[0] != len(query_ids):
            raise ValueError(
                f"Query cache row count mismatch: {cache_path} has {query_embeddings.shape[0]}, "
                f"expected {len(query_ids)}. Use --rebuild-query-cache."
            )
        return query_ids, query_embeddings.astype(np.float16, copy=False), qrels

    model, tokenizer = load_model(args, device)
    started = time.perf_counter()
    query_embeddings = encode_queries(model, tokenizer, query_texts, device, args)
    elapsed = time.perf_counter() - started
    print(f"Encoded {len(query_ids)} queries in {elapsed:.2f}s ({len(query_ids) / max(elapsed, 1e-9):.2f} q/s)")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, query_embeddings.astype(np.float16))
    print(f"Saved query embeddings: {cache_path}")
    return query_ids, query_embeddings.astype(np.float16, copy=False), qrels


def run_exact(
    args: argparse.Namespace,
    query_ids: list[str],
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    corpus_ids: np.ndarray,
    qrels: dict[str, set[int]],
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    top_indices = exact_search(query_embeddings, corpus_embeddings, args.top_k, device, args)
    elapsed = time.perf_counter() - started
    top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
    return {
        "engine": "torch_gpu_exact_fp16",
        "queries": len(query_ids),
        "corpus": int(corpus_embeddings.shape[0]),
        "total_seconds": elapsed,
        "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
        "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        "metrics": compute_metrics(query_ids, top_doc_ids, qrels),
    }


def chroma_client(args: argparse.Namespace) -> Any:
    args.persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(args.persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def recreate_collection_if_needed(client: Any, args: argparse.Namespace) -> Any:
    existing_names = [collection.name for collection in client.list_collections()]
    if args.collection_name in existing_names and args.recreate:
        print(f"Deleting existing Chroma collection: {args.collection_name}")
        client.delete_collection(args.collection_name)
    metadata = {
        "hnsw:space": args.hnsw_space,
        "hnsw:M": args.hnsw_m,
        "hnsw:construction_ef": args.hnsw_construction_ef,
        "hnsw:search_ef": max(args.hnsw_search_ef, args.top_k),
        "hnsw:num_threads": args.hnsw_threads,
    }
    return client.get_or_create_collection(
        args.collection_name,
        metadata=metadata,
        embedding_function=None,
    )


def add_vectors(collection: Any, embeddings: np.ndarray, ids: np.ndarray, args: argparse.Namespace) -> dict[str, Any]:
    existing = int(collection.count())
    total = int(embeddings.shape[0])
    if existing >= total and not args.force_insert:
        print(f"Chroma collection already has {existing} rows, skipping add.")
        return {"existing": existing, "added": 0, "seconds": 0.0, "rows_per_second": None}

    started = time.perf_counter()
    added = 0
    for start in range(0, total, args.add_batch_size):
        end = min(start + args.add_batch_size, total)
        vectors = np.asarray(embeddings[start:end], dtype=np.float32)
        batch_ids = [str(int(item)) for item in np.asarray(ids[start:end], dtype=np.uint64)]
        collection.add(ids=batch_ids, embeddings=vectors)
        added += len(batch_ids)
        if added % args.log_every_rows < len(batch_ids) or added == total:
            elapsed = time.perf_counter() - started
            print(f"Added {added}/{total} vectors to Chroma ({added / max(elapsed, 1e-9):.1f} rows/s)")
    elapsed = time.perf_counter() - started
    return {
        "existing": existing,
        "added": added,
        "seconds": elapsed,
        "rows_per_second": added / max(elapsed, 1e-9),
    }


def query_chroma(
    collection: Any,
    args: argparse.Namespace,
    query_ids: list[str],
    query_embeddings: np.ndarray,
    qrels: dict[str, set[int]],
) -> dict[str, Any]:
    warmup = min(args.warmup_queries, len(query_ids))
    if warmup:
        collection.query(
            query_embeddings=np.asarray(query_embeddings[:warmup], dtype=np.float32),
            n_results=args.top_k,
            include=[],
        )

    batch_times: list[float] = []
    rows: list[list[int]] = []
    started = time.perf_counter()
    for start in range(0, len(query_ids), args.search_batch_size):
        end = min(start + args.search_batch_size, len(query_ids))
        batch = np.asarray(query_embeddings[start:end], dtype=np.float32)
        batch_started = time.perf_counter()
        result = collection.query(query_embeddings=batch, n_results=args.top_k, include=[])
        batch_times.append(time.perf_counter() - batch_started)
        rows.extend([[int(item) for item in ids] for ids in result["ids"]])
    elapsed = time.perf_counter() - started
    top_doc_ids = np.asarray(rows, dtype=np.uint64)
    return {
        "engine": "chroma_local_hnsw",
        "queries": len(query_ids),
        "corpus": int(collection.count()),
        "total_seconds": elapsed,
        "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
        "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        "p50_batch_ms": statistics.median(batch_times) * 1000.0 if batch_times else 0.0,
        "p95_batch_ms": p95(batch_times) * 1000.0,
        "metrics": compute_metrics(query_ids, top_doc_ids, qrels),
    }


def storage_estimate(count: int, dim: int) -> dict[str, float]:
    fp32 = count * dim * 4
    fp16 = count * dim * 2
    return {
        "fp32_vector_bytes": float(fp32),
        "fp16_vector_bytes": float(fp16),
        "fp32_vector_gb": fp32 / (1024**3),
        "fp16_vector_gb": fp16 / (1024**3),
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = [f"# Chroma Retrieval Benchmark: {payload['label']}", ""]
    lines.append("## Storage")
    lines.append("")
    lines.append("| Item | GB |")
    lines.append("|---|---:|")
    lines.append(f"| Raw fp32 vectors estimate | {payload['storage_estimate']['fp32_vector_gb']:.3f} |")
    lines.append(f"| Raw fp16 source cache | {payload['storage_estimate']['fp16_vector_gb']:.3f} |")
    lines.append(f"| Chroma persist dir actual | {payload['chroma_disk_bytes'] / (1024**3):.3f} |")
    lines.append("")

    lines.append("## Speed")
    lines.append("")
    lines.append("| Engine | Corpus | QPS | ms/query | P50 batch ms | P95 batch ms | Speedup vs exact |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    exact = payload.get("exact")
    chroma = payload.get("chroma")
    if exact:
        lines.append(
            f"| {exact['engine']} | {exact['corpus']} | {exact['queries_per_second']:.2f} | "
            f"{exact['ms_per_query']:.3f} |  |  | 1.000x |"
        )
    if chroma:
        speedup = chroma["queries_per_second"] / exact["queries_per_second"] if exact else 0.0
        lines.append(
            f"| {chroma['engine']} | {chroma['corpus']} | {chroma['queries_per_second']:.2f} | "
            f"{chroma['ms_per_query']:.3f} | {chroma['p50_batch_ms']:.2f} | "
            f"{chroma['p95_batch_ms']:.2f} | {speedup:.3f}x |"
        )
    lines.append("")

    lines.append("## Metrics")
    lines.append("")
    lines.append("| Engine | NDCG@10 | NDCG@100 | Recall@100 | MRR |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in [exact, chroma]:
        if not row:
            continue
        metrics = row["metrics"]
        lines.append(
            f"| {row['engine']} | {metrics.get('NDCG@10', 0.0):.4f} | "
            f"{metrics.get('NDCG@100', 0.0):.4f} | {metrics.get('Recall@100', 0.0):.4f} | "
            f"{metrics.get('MRR', 0.0):.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local Chroma HNSW retrieval.")
    parser.add_argument("--label", default="qat_100k")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--corpus-embeddings", type=Path, default=DEFAULT_CORPUS_EMB)
    parser.add_argument("--corpus-ids", type=Path, default=DEFAULT_CORPUS_IDS)
    parser.add_argument("--corpus-meta", type=Path, default=DEFAULT_CORPUS_META)
    parser.add_argument("--query-embeddings-npy", type=Path, default=None)
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_PERSIST_DIR)
    parser.add_argument("--collection-name", default="hotpotqa")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--limit-corpus", type=int, default=100000)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--rebuild-query-cache", action="store_true")
    parser.add_argument("--run-exact", action="store_true")
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)

    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--force-insert", action="store_true")
    parser.add_argument("--add-batch-size", type=int, default=1000)
    parser.add_argument("--search-batch-size", type=int, default=64)
    parser.add_argument("--warmup-queries", type=int, default=128)
    parser.add_argument("--log-every-rows", type=int, default=50000)
    parser.add_argument("--hnsw-space", choices=("cosine", "ip", "l2"), default="cosine")
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-construction-ef", type=int, default=200)
    parser.add_argument("--hnsw-search-ef", type=int, default=128)
    parser.add_argument("--hnsw-threads", type=int, default=0)

    parser.add_argument("--simulate-qat", action="store_true")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--act-group-size", type=int, default=128)
    parser.add_argument("--weight-block-size", type=int, default=128)
    parser.add_argument("--include-pooler", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    corpus_embeddings, corpus_ids, corpus_meta = load_corpus_cache(args)
    query_ids, query_embeddings, qrels = load_or_encode_queries(args, device)

    payload: dict[str, Any] = {
        "label": args.label,
        "model_dir": str(args.model_dir),
        "persist_dir": str(args.persist_dir),
        "collection_name": args.collection_name,
        "corpus_meta": corpus_meta,
        "query_count": len(query_ids),
        "storage_estimate": storage_estimate(int(corpus_embeddings.shape[0]), int(corpus_meta["dim"])),
        "exact": None,
        "chroma": None,
    }

    if args.run_exact:
        print("Running local exact fp16 baseline")
        payload["exact"] = run_exact(args, query_ids, query_embeddings, corpus_embeddings, corpus_ids, qrels, device)

    client = chroma_client(args)
    collection = recreate_collection_if_needed(client, args)
    payload["add"] = add_vectors(collection, corpus_embeddings, corpus_ids, args)
    payload["chroma"] = query_chroma(collection, args, query_ids, query_embeddings, qrels)
    payload["chroma_disk_bytes"] = dir_size_bytes(args.persist_dir)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
