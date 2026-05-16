from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
DEFAULT_OUTPUT_JSON = DEFAULT_CACHE_DIR / "retrieval_acceleration_benchmark.json"
DEFAULT_OUTPUT_MD = DEFAULT_CACHE_DIR / "retrieval_acceleration_benchmark.md"


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_corpus_cache(args: argparse.Namespace) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    meta = json.loads(args.corpus_meta.read_text(encoding="utf-8"))
    dim = int(meta["dim"])
    total = int(meta["count"])
    count = min(total, args.limit_corpus) if args.limit_corpus else total
    embeddings = np.memmap(args.corpus_embeddings, dtype=np.float16, mode="r", shape=(total, dim))[:count]
    ids = np.memmap(args.corpus_ids, dtype=np.uint64, mode="r", shape=(total,))[:count]
    meta = meta | {"loaded_count": count, "source_count": total, "dim": dim}
    return embeddings, ids, meta


def query_cache_path(args: argparse.Namespace) -> Path:
    model_name = str(args.model_dir).replace("\\", "_").replace("/", "_").replace(":", "")
    split = args.qrels_split
    limit = "full" if args.limit_queries is None else str(args.limit_queries)
    return args.cache_dir / f"{model_name}_hotpotqa_{split}_queries_{limit}.f16.npy"


def load_or_encode_queries(args: argparse.Namespace, device: torch.device) -> tuple[list[str], np.ndarray, dict[str, set[int]]]:
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, args.limit_queries)
    cache_path = args.query_embeddings_npy or query_cache_path(args)
    if cache_path.exists() and not args.rebuild_query_cache:
        query_embeddings = np.load(cache_path)
        if query_embeddings.shape[0] != len(query_ids):
            raise ValueError(
                f"Query cache row count mismatch: {cache_path} has {query_embeddings.shape[0]}, "
                f"expected {len(query_ids)}. Pass --rebuild-query-cache."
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


def run_local_exact(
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
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)
    return {
        "name": "local_exact_fp16",
        "engine": "torch_gemm_exact",
        "index_type": "exact",
        "queries": len(query_ids),
        "corpus": int(corpus_embeddings.shape[0]),
        "top_k": args.top_k,
        "total_seconds": elapsed,
        "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
        "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        "metrics": metrics,
    }


def index_params(index_type: str, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    index_type = index_type.upper()
    if index_type == "FLAT":
        return (
            {"index_type": "FLAT", "metric_type": "IP", "params": {}},
            {"metric_type": "IP", "params": {}},
        )
    if index_type == "HNSW":
        ef = max(args.hnsw_ef, args.top_k)
        return (
            {
                "index_type": "HNSW",
                "metric_type": "IP",
                "params": {"M": args.hnsw_m, "efConstruction": args.hnsw_ef_construction},
            },
            {"metric_type": "IP", "params": {"ef": ef}},
        )
    if index_type == "IVF_FLAT":
        return (
            {"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": args.ivf_nlist}},
            {"metric_type": "IP", "params": {"nprobe": args.ivf_nprobe}},
        )
    if index_type == "IVF_PQ":
        return (
            {
                "index_type": "IVF_PQ",
                "metric_type": "IP",
                "params": {"nlist": args.ivf_nlist, "m": args.pq_m, "nbits": args.pq_nbits},
            },
            {"metric_type": "IP", "params": {"nprobe": args.ivf_nprobe}},
        )
    raise ValueError(f"Unsupported Milvus index type: {index_type}")


def connect_milvus(args: argparse.Namespace) -> Any:
    from pymilvus import MilvusClient

    uri = args.milvus_uri or os.environ.get("MILVUS_URI")
    host = args.milvus_host or os.environ.get("MILVUS_HOST")
    port = args.milvus_port or os.environ.get("MILVUS_PORT")
    token = args.milvus_token or os.environ.get("MILVUS_TOKEN")
    db_name = args.milvus_db_name or os.environ.get("MILVUS_DB_NAME")
    if not uri:
        if not host:
            raise ValueError("Set --milvus-uri or MILVUS_URI, or set --milvus-host/--milvus-port.")
        uri = f"http://{host}:{port or '19530'}"
    kwargs: dict[str, Any] = {"uri": uri}
    if token:
        kwargs["token"] = token
    print(f"Connecting Milvus: uri={uri}, db={db_name or '<default>'}")
    client = MilvusClient(**kwargs)
    if db_name:
        databases = client.list_databases(timeout=args.db_timeout)
        if db_name not in databases:
            if not args.create_database:
                raise ValueError(
                    f"Milvus database does not exist: {db_name}. "
                    "Pass --create-database if you want the script to create it."
                )
            print(f"Creating Milvus database: {db_name}")
            client.create_database(db_name=db_name, timeout=args.db_timeout)
        client.use_database(db_name)
    return client


def collection_name(prefix: str, index_type: str, count: int) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in prefix)
    return f"{safe}_{index_type.lower()}_{count}"


def create_collection(client: Any, name: str, dim: int, index_type: str, args: argparse.Namespace) -> None:
    from pymilvus import DataType, MilvusClient

    if client.has_collection(name):
        if args.recreate_collection:
            print(f"Dropping existing collection: {name}")
            client.drop_collection(name)
        else:
            print(f"Using existing collection: {name}")
            return

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=dim)
    client.create_collection(collection_name=name, schema=schema, consistency_level=args.consistency_level)

    create_params, _ = index_params(index_type, args)
    params = MilvusClient.prepare_index_params()
    params.add_index(
        field_name="embedding",
        index_type=create_params["index_type"],
        metric_type=create_params["metric_type"],
        params=create_params["params"],
    )
    print(f"Creating index for {name}: {create_params}")
    client.create_index(collection_name=name, index_params=params, timeout=args.index_timeout)


def insert_corpus(client: Any, name: str, embeddings: np.ndarray, ids: np.ndarray, args: argparse.Namespace) -> dict[str, Any]:
    stats = client.get_collection_stats(name)
    existing = int(stats.get("row_count", 0) or 0)
    if existing >= embeddings.shape[0] and not args.force_insert:
        print(f"Collection already has {existing} rows, skipping insert: {name}")
        return {"inserted": 0, "existing": existing, "seconds": 0.0, "rows_per_second": None}

    started = time.perf_counter()
    inserted = 0
    total = int(embeddings.shape[0])
    for start in range(0, total, args.insert_batch_size):
        end = min(start + args.insert_batch_size, total)
        vectors = np.asarray(embeddings[start:end], dtype=np.float32)
        batch_ids = np.asarray(ids[start:end], dtype=np.int64)
        data = [
            {"id": int(doc_id), "embedding": vector.tolist()}
            for doc_id, vector in zip(batch_ids, vectors, strict=True)
        ]
        client.insert(collection_name=name, data=data, timeout=args.insert_timeout)
        inserted += len(data)
        if inserted % args.log_every_rows < len(data) or inserted == total:
            elapsed = time.perf_counter() - started
            print(f"Inserted {inserted}/{total} into {name} ({inserted / max(elapsed, 1e-9):.1f} rows/s)")
    client.flush(collection_name=name, timeout=args.flush_timeout)
    elapsed = time.perf_counter() - started
    return {
        "inserted": inserted,
        "existing": existing,
        "seconds": elapsed,
        "rows_per_second": inserted / max(elapsed, 1e-9),
    }


def hit_id(hit: Any) -> int:
    if isinstance(hit, dict):
        if "id" in hit:
            return int(hit["id"])
        entity = hit.get("entity") or {}
        if "id" in entity:
            return int(entity["id"])
    if hasattr(hit, "id"):
        return int(hit.id)
    raise ValueError(f"Cannot parse Milvus hit id: {hit!r}")


def search_milvus(
    client: Any,
    name: str,
    index_type: str,
    query_ids: list[str],
    query_embeddings: np.ndarray,
    qrels: dict[str, set[int]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    _, search_params = index_params(index_type, args)
    client.load_collection(collection_name=name, timeout=args.load_timeout)

    warmup_queries = min(args.warmup_queries, len(query_ids))
    if warmup_queries:
        warmup_vectors = np.asarray(query_embeddings[:warmup_queries], dtype=np.float32).tolist()
        client.search(
            collection_name=name,
            data=warmup_vectors,
            anns_field="embedding",
            limit=args.top_k,
            search_params=search_params,
            output_fields=["id"],
            timeout=args.search_timeout,
        )

    batch_times: list[float] = []
    rows: list[list[int]] = []
    started = time.perf_counter()
    for start in range(0, len(query_ids), args.search_batch_size):
        end = min(start + args.search_batch_size, len(query_ids))
        vectors = np.asarray(query_embeddings[start:end], dtype=np.float32).tolist()
        batch_started = time.perf_counter()
        result = client.search(
            collection_name=name,
            data=vectors,
            anns_field="embedding",
            limit=args.top_k,
            search_params=search_params,
            output_fields=["id"],
            timeout=args.search_timeout,
        )
        batch_times.append(time.perf_counter() - batch_started)
        rows.extend([[hit_id(hit) for hit in hits] for hits in result])
    elapsed = time.perf_counter() - started

    top_doc_ids = np.asarray(rows, dtype=np.uint64)
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)
    return {
        "collection": name,
        "index_type": index_type,
        "search_params": search_params,
        "queries": len(query_ids),
        "top_k": args.top_k,
        "total_seconds": elapsed,
        "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
        "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        "p50_batch_ms": statistics.median(batch_times) * 1000.0 if batch_times else 0.0,
        "p95_batch_ms": p95(batch_times) * 1000.0,
        "metrics": metrics,
    }


def theoretical_storage(corpus_count: int, dim: int, args: argparse.Namespace) -> dict[str, Any]:
    fp32 = corpus_count * dim * 4
    fp16 = corpus_count * dim * 2
    int8 = corpus_count * dim
    binary = corpus_count * dim / 8
    pq = corpus_count * args.pq_m * args.pq_nbits / 8
    return {
        "corpus_count": corpus_count,
        "dim": dim,
        "fp32_vector_bytes": fp32,
        "fp16_vector_bytes": fp16,
        "int8_scalar_vector_bytes": int8,
        "binary_vector_bytes": binary,
        "ivf_pq_code_bytes_estimate": pq,
        "int8_vs_fp32_ratio": int8 / fp32,
        "fp16_vs_fp32_ratio": fp16 / fp32,
        "binary_vs_fp32_ratio": binary / fp32,
        "ivf_pq_vs_fp32_ratio_estimate": pq / fp32,
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = ["# Retrieval Acceleration Benchmark", ""]
    lines.append("## Storage Estimate")
    lines.append("")
    storage = payload["storage_estimate"]
    lines.append("| Layout | Size GB | Ratio vs fp32 |")
    lines.append("|---|---:|---:|")
    fp32 = storage["fp32_vector_bytes"]
    for key, label in [
        ("fp32_vector_bytes", "fp32 dense vectors"),
        ("fp16_vector_bytes", "fp16 dense vectors"),
        ("int8_scalar_vector_bytes", "int8 scalar vectors"),
        ("ivf_pq_code_bytes_estimate", "IVF_PQ codes estimate"),
        ("binary_vector_bytes", "binary vectors"),
    ]:
        value = storage[key]
        lines.append(f"| {label} | {value / (1024 ** 3):.3f} | {value / fp32:.4f} |")
    lines.append("")

    if payload.get("local_exact"):
        row = payload["local_exact"]
        lines.append("## Local Exact Baseline")
        lines.append("")
        lines.append("| Engine | Corpus | QPS | ms/query | NDCG@10 | Recall@100 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        metrics = row["metrics"]
        lines.append(
            f"| {row['engine']} | {row['corpus']} | {row['queries_per_second']:.2f} | "
            f"{row['ms_per_query']:.3f} | {metrics.get('NDCG@10', 0.0):.4f} | "
            f"{metrics.get('Recall@100', 0.0):.4f} |"
        )
        lines.append("")

    if payload.get("milvus"):
        lines.append("## Milvus Search")
        lines.append("")
        lines.append("| Collection | Index | QPS | Speedup vs exact | ms/query | P50 batch ms | P95 batch ms | NDCG@10 | Recall@100 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        exact_qps = payload.get("local_exact", {}).get("queries_per_second")
        for row in payload["milvus"]:
            metrics = row["search"]["metrics"]
            speedup = row["search"]["queries_per_second"] / exact_qps if exact_qps else 0.0
            lines.append(
                f"| {row['collection']} | {row['index_type']} | {row['search']['queries_per_second']:.2f} | "
                f"{speedup:.3f}x | {row['search']['ms_per_query']:.3f} | "
                f"{row['search']['p50_batch_ms']:.2f} | {row['search']['p95_batch_ms']:.2f} | "
                f"{metrics.get('NDCG@10', 0.0):.4f} | {metrics.get('Recall@100', 0.0):.4f} |"
            )
        lines.append("")

    if payload.get("errors"):
        lines.append("## Errors")
        lines.append("")
        for item in payload["errors"]:
            lines.append(f"- `{item['name']}`: `{item['error']}`")
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark exact and Milvus ANN retrieval acceleration.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--corpus-embeddings", type=Path, default=DEFAULT_CORPUS_EMB)
    parser.add_argument("--corpus-ids", type=Path, default=DEFAULT_CORPUS_IDS)
    parser.add_argument("--corpus-meta", type=Path, default=DEFAULT_CORPUS_META)
    parser.add_argument("--query-embeddings-npy", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--limit-corpus", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--rebuild-query-cache", action="store_true")

    parser.add_argument("--run-local-exact", action="store_true")
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)

    parser.add_argument("--run-milvus", action="store_true")
    parser.add_argument("--milvus-uri", default=None)
    parser.add_argument("--milvus-host", default=None)
    parser.add_argument("--milvus-port", default=None)
    parser.add_argument("--milvus-token", default=None)
    parser.add_argument("--milvus-db-name", default=None)
    parser.add_argument("--create-database", action="store_true")
    parser.add_argument("--db-timeout", type=float, default=60.0)
    parser.add_argument("--collection-prefix", default="bge_qat_hotpotqa")
    parser.add_argument("--index-types", default="HNSW,IVF_FLAT,IVF_PQ")
    parser.add_argument("--recreate-collection", action="store_true")
    parser.add_argument("--drop-after-run", action="store_true")
    parser.add_argument("--force-insert", action="store_true")
    parser.add_argument("--max-milvus-fp32-gb", type=float, default=2.0)
    parser.add_argument("--allow-large-milvus-upload", action="store_true")
    parser.add_argument("--insert-batch-size", type=int, default=1024)
    parser.add_argument("--search-batch-size", type=int, default=64)
    parser.add_argument("--warmup-queries", type=int, default=128)
    parser.add_argument("--log-every-rows", type=int, default=100000)
    parser.add_argument("--consistency-level", default="Bounded")
    parser.add_argument("--insert-timeout", type=float, default=120.0)
    parser.add_argument("--index-timeout", type=float, default=None)
    parser.add_argument("--flush-timeout", type=float, default=None)
    parser.add_argument("--load-timeout", type=float, default=None)
    parser.add_argument("--search-timeout", type=float, default=120.0)

    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef", type=int, default=32)
    parser.add_argument("--ivf-nlist", type=int, default=16384)
    parser.add_argument("--ivf-nprobe", type=int, default=8)
    parser.add_argument("--pq-m", type=int, default=64)
    parser.add_argument("--pq-nbits", type=int, default=8)

    parser.add_argument("--simulate-qat", action="store_true")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--act-group-size", type=int, default=128)
    parser.add_argument("--weight-block-size", type=int, default=128)
    parser.add_argument("--include-pooler", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    corpus_embeddings, corpus_ids, corpus_meta = load_corpus_cache(args)
    query_ids, query_embeddings, qrels = load_or_encode_queries(args, device)
    payload: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "hotpotqa_dir": str(args.hotpotqa_dir),
        "corpus_embeddings": str(args.corpus_embeddings),
        "corpus_ids": str(args.corpus_ids),
        "corpus_meta": corpus_meta,
        "query_count": len(query_ids),
        "top_k": args.top_k,
        "storage_estimate": theoretical_storage(int(corpus_embeddings.shape[0]), int(corpus_meta["dim"]), args),
        "local_exact": None,
        "milvus": [],
        "errors": [],
    }

    if args.run_local_exact:
        print("Running local exact fp16 baseline")
        payload["local_exact"] = run_local_exact(
            args,
            query_ids,
            query_embeddings,
            corpus_embeddings,
            corpus_ids,
            qrels,
            device,
        )

    if args.run_milvus:
        fp32_gb = payload["storage_estimate"]["fp32_vector_bytes"] / (1024**3)
        if fp32_gb > args.max_milvus_fp32_gb and not args.allow_large_milvus_upload:
            raise ValueError(
                f"Refusing to upload {fp32_gb:.2f}GB of raw fp32 vectors to Milvus. "
                f"Current limit is {args.max_milvus_fp32_gb:.2f}GB; reduce --limit-corpus "
                "or pass --allow-large-milvus-upload."
            )
        client = connect_milvus(args)
        for index_type in parse_csv(args.index_types):
            name = collection_name(args.collection_prefix, index_type, int(corpus_embeddings.shape[0]))
            try:
                print(f"Preparing Milvus collection={name}, index={index_type}")
                create_collection(client, name, int(corpus_meta["dim"]), index_type, args)
                insert_info = insert_corpus(client, name, corpus_embeddings, corpus_ids, args)
                search_info = search_milvus(client, name, index_type, query_ids, query_embeddings, qrels, args)
                payload["milvus"].append(
                    {
                        "collection": name,
                        "index_type": index_type,
                        "insert": insert_info,
                        "search": search_info,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                payload["errors"].append({"name": f"milvus_{index_type}", "error": repr(exc)})
                print(f"Milvus index failed: {index_type}: {exc}")
            finally:
                if args.drop_after_run:
                    try:
                        if client.has_collection(name):
                            print(f"Dropping Milvus collection after run: {name}")
                            client.drop_collection(name)
                    except Exception as exc:  # noqa: BLE001
                        payload["errors"].append({"name": f"drop_{name}", "error": repr(exc)})
                        print(f"Milvus drop failed: {name}: {exc}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
