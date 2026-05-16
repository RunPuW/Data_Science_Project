from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from qat_bge_base_en_v15 import pool_embeddings, replace_linear_modules


DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "model"


def read_qrels(path: Path) -> dict[str, set[int]]:
    qrels: dict[str, set[int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.rstrip("\n").split("\t")
            if line_number == 1 and parts[:3] == ["query-id", "corpus-id", "score"]:
                continue
            if len(parts) < 3:
                continue
            qid, doc_id, score = parts[:3]
            if int(float(score)) <= 0:
                continue
            qrels.setdefault(qid, set()).add(int(doc_id))
    return qrels


def load_queries(path: Path, qrels: dict[str, set[int]], limit: int | None) -> tuple[list[str], list[str]]:
    query_ids: list[str] = []
    query_texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid not in qrels:
                continue
            query_ids.append(qid)
            query_texts.append(str(row["text"]))
            if limit is not None and len(query_ids) >= limit:
                break
    return query_ids, query_texts


def iter_corpus(path: Path, limit: int | None = None) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            row = json.loads(line)
            title = str(row.get("title") or "")
            text = str(row.get("text") or "")
            joined = f"{title} {text}".strip()
            yield int(row["_id"]), joined


def count_corpus(path: Path, limit: int | None) -> int:
    if limit is not None:
        count = 0
        with path.open("rb") as handle:
            for count, _ in enumerate(handle, start=1):
                if count >= limit:
                    return limit
        return count

    count = 0
    with path.open("rb") as handle:
        for count, _ in enumerate(handle, start=1):
            pass
    return count


def build_autocast(precision: str, device: torch.device) -> Any:
    if device.type != "cuda" or precision == "fp32":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def encode_texts(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_seq_length: int,
    pooling: str,
    precision: str,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with build_autocast(precision, device):
        output = model(**encoded)
        embeddings = pool_embeddings(
            output.last_hidden_state,
            encoded["attention_mask"],
            pooling=pooling,
        )
    return F.normalize(embeddings.float(), p=2, dim=-1)


def load_model(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True)
    if args.simulate_qat:
        config_path = args.model_dir / "qat_quant_config.json"
        qat_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        replaced = replace_linear_modules(
            model,
            act_bits=int(qat_config.get("act_bits", args.act_bits)),
            weight_bits=int(qat_config.get("weight_bits", args.weight_bits)),
            act_group_size=int(qat_config.get("act_group_size", args.act_group_size)),
            weight_block_size=int(qat_config.get("weight_block_size", args.weight_block_size)),
            include_pooler=args.include_pooler,
        )
        print(f"Simulating QAT fake quant for Linear modules: {len(replaced)}")
    model.to(device)
    model.eval()
    return model, tokenizer


def cache_paths(args: argparse.Namespace, dim: int) -> tuple[Path, Path, Path]:
    name = args.cache_name
    if name is None:
        model_name = slugify(str(args.model_dir).replace(":", ""))
        limit = "full" if args.limit_corpus is None else str(args.limit_corpus)
        name = f"{model_name}_hotpotqa_len{args.max_seq_length}_{args.pooling}_{limit}_d{dim}"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    return (
        args.cache_dir / f"{name}.emb.f16.memmap",
        args.cache_dir / f"{name}.ids.u64.memmap",
        args.cache_dir / f"{name}.meta.json",
    )


def ensure_corpus_cache(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    args: argparse.Namespace,
    dim: int,
) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    emb_path, ids_path, meta_path = cache_paths(args, dim)
    if meta_path.exists() and emb_path.exists() and ids_path.exists() and not args.rebuild_cache:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.memmap(emb_path, dtype=np.float16, mode="r", shape=(meta["count"], dim))
        ids = np.memmap(ids_path, dtype=np.uint64, mode="r", shape=(meta["count"],))
        print(f"Loaded corpus embedding cache: {emb_path}")
        return embeddings, ids, meta

    corpus_path = args.hotpotqa_dir / "corpus.jsonl"
    count = count_corpus(corpus_path, args.limit_corpus)
    print(f"Encoding corpus documents: {count}")
    embeddings = np.memmap(emb_path, dtype=np.float16, mode="w+", shape=(count, dim))
    ids = np.memmap(ids_path, dtype=np.uint64, mode="w+", shape=(count,))

    written = 0
    batch_ids: list[int] = []
    batch_texts: list[str] = []
    start_time = time.time()
    for doc_id, text in iter_corpus(corpus_path, limit=args.limit_corpus):
        batch_ids.append(doc_id)
        batch_texts.append(text)
        if len(batch_texts) >= args.corpus_batch_size:
            encoded = encode_texts(
                model,
                tokenizer,
                batch_texts,
                device,
                args.max_seq_length,
                args.pooling,
                args.precision,
            )
            end = written + len(batch_texts)
            embeddings[written:end] = encoded.cpu().numpy().astype(np.float16)
            ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
            written = end
            if written % args.log_every_docs < len(batch_texts):
                elapsed = max(time.time() - start_time, 1e-6)
                print(f"Encoded corpus docs: {written}/{count} ({written / elapsed:.1f} docs/s)")
            batch_ids.clear()
            batch_texts.clear()

    if batch_texts:
        encoded = encode_texts(
            model,
            tokenizer,
            batch_texts,
            device,
            args.max_seq_length,
            args.pooling,
            args.precision,
        )
        end = written + len(batch_texts)
        embeddings[written:end] = encoded.cpu().numpy().astype(np.float16)
        ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
        written = end

    embeddings.flush()
    ids.flush()
    meta = {
        "count": written,
        "dim": dim,
        "model_dir": str(args.model_dir),
        "hotpotqa_dir": str(args.hotpotqa_dir),
        "max_seq_length": args.max_seq_length,
        "pooling": args.pooling,
        "precision": args.precision,
        "simulate_qat": args.simulate_qat,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    embeddings = np.memmap(emb_path, dtype=np.float16, mode="r", shape=(written, dim))
    ids = np.memmap(ids_path, dtype=np.uint64, mode="r", shape=(written,))
    print(f"Saved corpus embedding cache: {emb_path}")
    return embeddings, ids, meta


def encode_queries(
    model: Any,
    tokenizer: Any,
    query_texts: list[str],
    device: torch.device,
    args: argparse.Namespace,
) -> np.ndarray:
    all_embeddings: list[np.ndarray] = []
    for start in range(0, len(query_texts), args.query_batch_size):
        batch = [
            args.query_prefix + text
            for text in query_texts[start : start + args.query_batch_size]
        ]
        encoded = encode_texts(
            model,
            tokenizer,
            batch,
            device,
            args.max_seq_length,
            args.pooling,
            args.precision,
        )
        all_embeddings.append(encoded.cpu().numpy().astype(np.float16))
    return np.concatenate(all_embeddings, axis=0)


@torch.inference_mode()
def exact_search(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.memmap,
    top_k: int,
    device: torch.device,
    args: argparse.Namespace,
) -> np.ndarray:
    query_tensor = torch.from_numpy(query_embeddings).to(device=device, dtype=torch.float16)
    all_indices: list[torch.Tensor] = []
    corpus_count = corpus_embeddings.shape[0]
    started = time.time()

    for query_start in range(0, query_tensor.shape[0], args.search_query_chunk_size):
        query_chunk = query_tensor[query_start : query_start + args.search_query_chunk_size]
        current_k = min(top_k, corpus_count)
        best_scores = torch.full(
            (query_chunk.shape[0], current_k),
            -float("inf"),
            device=device,
            dtype=torch.float16,
        )
        best_indices = torch.full(
            (query_chunk.shape[0], current_k),
            -1,
            device=device,
            dtype=torch.long,
        )

        for corpus_start in range(0, corpus_count, args.search_corpus_chunk_size):
            corpus_end = min(corpus_start + args.search_corpus_chunk_size, corpus_count)
            corpus_chunk_np = np.asarray(
                corpus_embeddings[corpus_start:corpus_end]
            ).copy()
            corpus_chunk = torch.from_numpy(corpus_chunk_np).to(
                device=device,
                dtype=torch.float16,
            )
            scores = query_chunk @ corpus_chunk.T
            chunk_k = min(current_k, scores.shape[1])
            chunk_scores, chunk_indices = torch.topk(scores, k=chunk_k, dim=1)
            chunk_indices = chunk_indices + corpus_start

            merged_scores = torch.cat([best_scores, chunk_scores], dim=1)
            merged_indices = torch.cat([best_indices, chunk_indices], dim=1)
            best_scores, selected = torch.topk(merged_scores, k=current_k, dim=1)
            best_indices = torch.gather(merged_indices, dim=1, index=selected)

        all_indices.append(best_indices.cpu())
        processed = min(query_start + query_chunk.shape[0], query_tensor.shape[0])
        elapsed = max(time.time() - started, 1e-6)
        print(f"Searched queries: {processed}/{query_tensor.shape[0]} ({processed / elapsed:.2f} q/s)")

    return torch.cat(all_indices, dim=0).numpy()


def dcg(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevances[:k]))


def compute_metrics(
    query_ids: list[str],
    top_doc_ids: np.ndarray,
    qrels: dict[str, set[int]],
) -> dict[str, float]:
    metrics = {
        "NDCG@10": 0.0,
        "NDCG@100": 0.0,
        "Recall@100": 0.0,
        "MRR": 0.0,
    }
    evaluated = 0
    for row_index, qid in enumerate(query_ids):
        relevant = qrels.get(qid)
        if not relevant:
            continue
        evaluated += 1
        ranked_ids = [int(item) for item in top_doc_ids[row_index]]
        relevances = [1 if doc_id in relevant else 0 for doc_id in ranked_ids]

        ideal = [1] * len(relevant)
        metrics["NDCG@10"] += dcg(relevances, 10) / max(dcg(ideal, 10), 1e-12)
        metrics["NDCG@100"] += dcg(relevances, 100) / max(dcg(ideal, 100), 1e-12)
        metrics["Recall@100"] += sum(relevances[:100]) / len(relevant)

        rr = 0.0
        for rank, rel in enumerate(relevances, start=1):
            if rel:
                rr = 1.0 / rank
                break
        metrics["MRR"] += rr

    return {key: value / max(evaluated, 1) for key, value in metrics.items()} | {
        "queries": float(evaluated)
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BGE models on HotpotQA retrieval.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-name", default=None)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--corpus-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--limit-corpus", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--simulate-qat", action="store_true")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--act-group-size", type=int, default=128)
    parser.add_argument("--weight-block-size", type=int, default=128)
    parser.add_argument("--include-pooler", action="store_true")
    parser.add_argument("--log-every-docs", type=int, default=100000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, tokenizer = load_model(args, device)
    dim = int(model.config.hidden_size)

    qrels_path = args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv"
    qrels = read_qrels(qrels_path)
    query_ids, query_texts = load_queries(
        args.hotpotqa_dir / "queries.jsonl",
        qrels,
        limit=args.limit_queries,
    )
    print(f"Queries for evaluation: {len(query_ids)}")

    corpus_embeddings, corpus_ids, _ = ensure_corpus_cache(
        model,
        tokenizer,
        device,
        args,
        dim=dim,
    )
    query_embeddings = encode_queries(model, tokenizer, query_texts, device, args)
    top_indices = exact_search(query_embeddings, corpus_embeddings, args.top_k, device, args)
    top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)

    payload = {
        "model_dir": str(args.model_dir),
        "hotpotqa_dir": str(args.hotpotqa_dir),
        "qrels_split": args.qrels_split,
        "max_seq_length": args.max_seq_length,
        "pooling": args.pooling,
        "query_prefix": args.query_prefix,
        "simulate_qat": args.simulate_qat,
        "metrics": metrics,
    }
    print(json.dumps(payload, indent=2))

    output_json = args.output_json
    if output_json is None:
        model_name = slugify(str(args.model_dir).replace(":", ""))
        output_json = args.cache_dir / f"{model_name}_hotpotqa_{args.qrels_split}_metrics.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to: {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
