"""Evaluate v6 768d vs 256d retrieval quality under a time budget.

This script reuses the existing v6 HotpotQA embedding caches and qrels:

- 768d exact can be loaded from the previous G8 metrics by default.
- 256d exact is computed on GPU by truncating embeddings to the first 256 dims.
- HNSW quality is computed only when existing indexes are present; the script
  does not silently build multi-hour 5.2M-vector indexes unless explicitly asked.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")
DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")


def infer_rows(path: Path, dim: int, dtype: np.dtype = np.dtype("float16")) -> int:
    row_bytes = dim * dtype.itemsize
    size = path.stat().st_size
    if size % row_bytes != 0:
        raise ValueError(f"{path} size {size} is not divisible by row size {row_bytes}")
    return size // row_bytes


def load_qrels(path: Path) -> dict[str, set[int]]:
    qrels: dict[str, set[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        header = next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, docid, score = parts[0], int(parts[1]), float(parts[2])
            if score > 0:
                qrels.setdefault(qid, set()).add(docid)
    return qrels


def dcg(binary_rels: list[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(binary_rels[:k], start=1):
        if rel:
            total += 1.0 / math.log2(idx + 1)
    return total


def idcg(num_relevant: int, k: int) -> float:
    return sum(1.0 / math.log2(i + 1) for i in range(1, min(num_relevant, k) + 1))


def compute_metrics(
    query_ids: list[str],
    retrieved_doc_ids: np.ndarray,
    qrels: dict[str, set[int]],
) -> dict[str, float]:
    ndcg10 = 0.0
    ndcg100 = 0.0
    recall100 = 0.0
    mrr = 0.0
    evaluated = 0

    for row_idx, qid in enumerate(query_ids):
        relevant = qrels.get(qid)
        if not relevant:
            continue
        ranked = [int(x) for x in retrieved_doc_ids[row_idx]]
        binary = [1 if docid in relevant else 0 for docid in ranked]

        ideal10 = idcg(len(relevant), 10)
        ideal100 = idcg(len(relevant), 100)
        ndcg10 += dcg(binary, 10) / ideal10 if ideal10 else 0.0
        ndcg100 += dcg(binary, 100) / ideal100 if ideal100 else 0.0
        recall100 += sum(binary[:100]) / len(relevant)
        first_hit = next((i + 1 for i, rel in enumerate(binary) if rel), None)
        mrr += 1.0 / first_hit if first_hit else 0.0
        evaluated += 1

    if evaluated == 0:
        raise RuntimeError("No queries with qrels were evaluated.")

    return {
        "NDCG@10": ndcg10 / evaluated,
        "NDCG@100": ndcg100 / evaluated,
        "Recall@100": recall100 / evaluated,
        "MRR": mrr / evaluated,
        "queries": float(evaluated),
    }


def ensure_time(deadline: float, estimate_seconds: float, label: str) -> bool:
    remaining = deadline - time.perf_counter()
    if estimate_seconds > remaining:
        print(
            f"Skipping {label}: estimated {estimate_seconds:.1f}s, "
            f"remaining budget {remaining:.1f}s.",
            flush=True,
        )
        return False
    return True


def load_query_ids(query_meta: Path) -> list[str]:
    meta = json.loads(query_meta.read_text(encoding="utf-8"))
    query_ids = meta.get("query_ids")
    if not query_ids:
        raise RuntimeError(f"{query_meta} does not contain query_ids.")
    return [str(x) for x in query_ids]


def topk_exact_gpu(
    corpus_emb_path: Path,
    query_emb_path: Path,
    corpus_ids_path: Path,
    dim: int,
    top_k: int,
    batch_size: int,
    normalize_truncated: bool,
) -> tuple[np.ndarray, float]:
    corpus_count = infer_rows(corpus_emb_path, 768)
    query_count = infer_rows(query_emb_path, 768)
    corpus_np = np.memmap(corpus_emb_path, dtype=np.float16, mode="r", shape=(corpus_count, 768))
    query_np = np.memmap(query_emb_path, dtype=np.float16, mode="r", shape=(query_count, 768))
    corpus_ids = np.memmap(corpus_ids_path, dtype=np.uint64, mode="r", shape=(corpus_count,))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Exact GPU evaluation requires CUDA.")

    print(f"Loading corpus to GPU for exact {dim}d search: {corpus_count:,} x {dim}", flush=True)
    corpus_gpu = torch.from_numpy(corpus_np[:, :dim]).to(device=device, dtype=torch.float16)
    if normalize_truncated:
        corpus_gpu = F.normalize(corpus_gpu, p=2, dim=1)

    retrieved = np.empty((query_count, top_k), dtype=np.uint64)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, query_count, batch_size):
            end = min(start + batch_size, query_count)
            q_gpu = torch.from_numpy(query_np[start:end, :dim]).to(device=device, dtype=torch.float16)
            if normalize_truncated:
                q_gpu = F.normalize(q_gpu, p=2, dim=1)
            scores = q_gpu @ corpus_gpu.T
            _, idx = torch.topk(scores, k=top_k, dim=1)
            row_ids = idx.cpu().numpy()
            retrieved[start:end] = corpus_ids[row_ids]
            if start == 0 or end == query_count or end % (batch_size * 10) == 0:
                print(f"  exact {dim}d: {end:,}/{query_count:,} queries", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    del corpus_gpu
    torch.cuda.empty_cache()
    return retrieved, elapsed


def search_hnsw_existing(
    index_path: Path,
    query_emb_path: Path,
    corpus_ids_path: Path,
    dim: int,
    top_k: int,
) -> tuple[np.ndarray, float]:
    import usearch.index

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    query_count = infer_rows(query_emb_path, 768)
    corpus_count = infer_rows(corpus_ids_path, 1, np.dtype("uint64"))
    query_np = np.memmap(query_emb_path, dtype=np.float16, mode="r", shape=(query_count, 768))
    corpus_ids = np.memmap(corpus_ids_path, dtype=np.uint64, mode="r", shape=(corpus_count,))

    print(f"Loading HNSW index {index_path} ({index_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    index = usearch.index.Index(ndim=dim, metric="cos", dtype="f16")
    index.load(str(index_path))

    started = time.perf_counter()
    matches = index.search(query_np[:, :dim], top_k)
    elapsed = time.perf_counter() - started

    # Existing v6 HNSW indexes were built with row-position keys.
    row_positions = np.asarray(matches.keys, dtype=np.int64)
    if row_positions.max(initial=0) >= corpus_count:
        raise RuntimeError(
            f"HNSW keys look like doc ids rather than row ids: max={row_positions.max()}, "
            f"corpus_count={corpus_count}."
        )
    retrieved = corpus_ids[row_positions]
    return retrieved.astype(np.uint64, copy=False), elapsed


def estimate_runtime(args: argparse.Namespace) -> dict[str, Any]:
    exact_768 = 330.0
    if args.existing_768_metrics.exists():
        try:
            prev = json.loads(args.existing_768_metrics.read_text(encoding="utf-8"))
            exact_768 = float(prev.get("exact_search", {}).get("seconds", exact_768))
        except Exception:
            pass

    estimate = {
        "exact_768_seconds": 0.0 if args.reuse_existing_768_exact else exact_768,
        "exact_256_seconds": max(120.0, exact_768 * 0.45),
        "hnsw_768_seconds": 120.0 if args.hnsw_768_index.exists() else 7820.0,
        "hnsw_256_seconds": 90.0 if args.hnsw_256_index.exists() else 3406.0,
        "notes": [],
    }
    if not args.hnsw_768_index.exists() or not args.hnsw_256_index.exists():
        estimate["notes"].append("Missing HNSW index build estimates exceed the 1h budget; default run will skip builds.")
    estimate["total_seconds"] = (
        estimate["exact_768_seconds"]
        + estimate["exact_256_seconds"]
        + (120.0 if args.hnsw_768_index.exists() else 0.0)
        + (90.0 if args.hnsw_256_index.exists() else 0.0)
    )
    return estimate


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = ["# v6 768d vs 256d Retrieval Quality", ""]
    lines.append("## Runtime Estimate")
    lines.append("")
    est = report["runtime_estimate"]
    lines.append(f"- Estimated total runnable time: `{est['total_seconds'] / 60:.1f} min`")
    lines.append(f"- Time budget: `{report['time_budget_minutes']:.1f} min`")
    for note in est.get("notes", []):
        lines.append(f"- Note: {note}")
    lines.append("")

    lines.append("## Metrics")
    lines.append("")
    lines.append("| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in report.get("results", []):
        m = item["metrics"]
        sec = item.get("search_seconds")
        qps = m["queries"] / sec if sec and sec > 0 else None
        lines.append(
            f"| {item['method']} | {item['dim']} | "
            f"{sec:.2f}" if sec is not None else f"| {item['method']} | {item['dim']} | existing"
        )
        lines[-1] += (
            f" | {qps:.1f}" if qps is not None else " | -"
        )
        lines[-1] += (
            f" | {m['NDCG@10']:.5f} | {m['NDCG@100']:.5f} | "
            f"{m['Recall@100']:.5f} | {m['MRR']:.5f} |"
        )
    if report.get("skipped"):
        lines.append("")
        lines.append("## Skipped")
        lines.append("")
        for item in report["skipped"]:
            lines.append(f"- `{item['method']}`: {item['reason']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate v6 768d vs 256d retrieval quality.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    p.add_argument("--cache-prefix", default="v6_mixed_5000_g8")
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--exact-batch-size", type=int, default=64)
    p.add_argument("--time-budget-minutes", type=float, default=60.0)
    p.add_argument("--estimate-only", action="store_true")
    p.add_argument("--reuse-existing-768-exact", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output-json", type=Path, default=DEFAULT_CACHE_DIR / "v6_256d_quality_report.json")
    p.add_argument("--output-md", type=Path, default=DEFAULT_CACHE_DIR / "v6_256d_quality_report.md")
    args = p.parse_args()

    args.corpus_emb = args.cache_dir / f"{args.cache_prefix}_corpus_768_f16.memmap"
    args.corpus_ids = args.cache_dir / f"{args.cache_prefix}_corpus_ids.u64.memmap"
    args.query_emb = args.cache_dir / f"{args.cache_prefix}_query_768_f16.memmap"
    args.query_meta = args.cache_dir / f"{args.cache_prefix}_query_meta.json"
    args.existing_768_metrics = args.cache_dir / f"{args.cache_prefix}_hotpotqa_test_metrics.json"
    args.qrels = args.hotpotqa_dir / "qrels" / "test.tsv"
    args.hnsw_768_index = args.cache_dir / "v6_hnsw_768d.index"
    args.hnsw_256_index = args.cache_dir / "v6_hnsw_256d.index"
    return args


def main() -> int:
    args = parse_args()
    estimate = estimate_runtime(args)
    print(json.dumps({"runtime_estimate": estimate, "budget_seconds": args.time_budget_minutes * 60}, indent=2))

    report: dict[str, Any] = {
        "runtime_estimate": estimate,
        "time_budget_minutes": args.time_budget_minutes,
        "inputs": {
            "corpus_emb": str(args.corpus_emb),
            "corpus_ids": str(args.corpus_ids),
            "query_emb": str(args.query_emb),
            "query_meta": str(args.query_meta),
            "qrels": str(args.qrels),
            "hnsw_768_index": str(args.hnsw_768_index),
            "hnsw_256_index": str(args.hnsw_256_index),
        },
        "results": [],
        "skipped": [],
    }

    if estimate["total_seconds"] > args.time_budget_minutes * 60:
        report["skipped"].append(
            {
                "method": "all",
                "reason": f"estimated runtime {estimate['total_seconds']:.1f}s exceeds budget",
            }
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_markdown(report, args.output_md)
        print(f"Estimate exceeds budget; wrote {args.output_json} and stopped.")
        return 2

    if args.estimate_only:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_markdown(report, args.output_md)
        print(f"Estimate-only mode; wrote {args.output_json}")
        return 0

    deadline = time.perf_counter() + args.time_budget_minutes * 60
    qrels = load_qrels(args.qrels)
    query_ids = load_query_ids(args.query_meta)

    if args.reuse_existing_768_exact and args.existing_768_metrics.exists():
        prev = json.loads(args.existing_768_metrics.read_text(encoding="utf-8"))
        report["results"].append(
            {
                "method": "exact_gpu_existing_g8",
                "dim": 768,
                "search_seconds": float(prev.get("exact_search", {}).get("seconds", 0.0)),
                "metrics": prev["metrics"],
                "source": str(args.existing_768_metrics),
            }
        )
    else:
        if ensure_time(deadline, estimate["exact_768_seconds"], "768d exact GPU"):
            retrieved, seconds = topk_exact_gpu(
                args.corpus_emb,
                args.query_emb,
                args.corpus_ids,
                dim=768,
                top_k=args.top_k,
                batch_size=args.exact_batch_size,
                normalize_truncated=False,
            )
            report["results"].append(
                {
                    "method": "exact_gpu",
                    "dim": 768,
                    "search_seconds": seconds,
                    "metrics": compute_metrics(query_ids, retrieved, qrels),
                }
            )
        else:
            report["skipped"].append({"method": "exact_gpu_768d", "reason": "time budget"})

    if ensure_time(deadline, estimate["exact_256_seconds"], "256d exact GPU"):
        retrieved, seconds = topk_exact_gpu(
            args.corpus_emb,
            args.query_emb,
            args.corpus_ids,
            dim=256,
            top_k=args.top_k,
            batch_size=args.exact_batch_size,
            normalize_truncated=True,
        )
        report["results"].append(
            {
                "method": "exact_gpu",
                "dim": 256,
                "search_seconds": seconds,
                "metrics": compute_metrics(query_ids, retrieved, qrels),
            }
        )
    else:
        report["skipped"].append({"method": "exact_gpu_256d", "reason": "time budget"})

    for dim, index_path, est_key in [
        (768, args.hnsw_768_index, "hnsw_768_seconds"),
        (256, args.hnsw_256_index, "hnsw_256_seconds"),
    ]:
        label = f"HNSW {dim}d"
        if not index_path.exists():
            report["skipped"].append({"method": label, "reason": f"missing index {index_path}; build not allowed"})
            continue
        if not ensure_time(deadline, float(estimate[est_key]), label):
            report["skipped"].append({"method": label, "reason": "time budget"})
            continue
        retrieved, seconds = search_hnsw_existing(index_path, args.query_emb, args.corpus_ids, dim, args.top_k)
        report["results"].append(
            {
                "method": "hnsw_existing_index",
                "dim": dim,
                "search_seconds": seconds,
                "metrics": compute_metrics(query_ids, retrieved, qrels),
                "index_source_assumption": (
                    "Existing v6_hnsw indexes use row-position keys and are mapped through "
                    "v6_mixed_5000_g8_corpus_ids.u64.memmap."
                ),
            }
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
