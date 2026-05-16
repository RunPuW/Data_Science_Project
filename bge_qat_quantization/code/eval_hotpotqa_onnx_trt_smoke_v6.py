"""HotpotQA candidate-corpus smoke eval for v6 ONNX TensorRT INT8.

This is a fast deployment-quality smoke test, not a substitute for full
5.2M-corpus HotpotQA.  It encodes:

- selected HotpotQA queries with the v6 ONNX QDQ TensorRT session;
- a 10k-level candidate corpus plus the selected queries' relevant docs.

Because relevant docs are injected and the corpus is much smaller than full
HotpotQA, metrics are only a gate for "deployment did not collapse"; they should
not be reported as the final full-corpus NDCG.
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

from validate_export_quality_v6 import (
    DEFAULT_BASE_MODEL,
    DEFAULT_HOTPOTQA,
    DEFAULT_ONNX,
    DEFAULT_OUT_DIR,
    OnnxQDQEncoder,
    QUERY_PREFIX,
    read_jsonl_limited,
    read_qrels,
)


def dcg(binary_rels: list[int], k: int) -> float:
    return sum(rel / math.log2(idx + 1) for idx, rel in enumerate(binary_rels[:k], start=1))


def idcg(num_relevant: int, k: int) -> float:
    return sum(1.0 / math.log2(idx + 1) for idx in range(1, min(num_relevant, k) + 1))


def compute_metrics(qids: list[str], retrieved: list[list[str]], qrels: dict[str, set[str]]) -> dict[str, float]:
    totals = {"NDCG@10": 0.0, "NDCG@100": 0.0, "Recall@100": 0.0, "MRR": 0.0}
    evaluated = 0
    for qid, ranked in zip(qids, retrieved):
        relevant = qrels.get(qid, set())
        if not relevant:
            continue
        binary = [1 if docid in relevant else 0 for docid in ranked]
        ideal10 = idcg(len(relevant), 10)
        ideal100 = idcg(len(relevant), 100)
        totals["NDCG@10"] += dcg(binary, 10) / ideal10 if ideal10 else 0.0
        totals["NDCG@100"] += dcg(binary, 100) / ideal100 if ideal100 else 0.0
        totals["Recall@100"] += sum(binary[:100]) / len(relevant)
        first = next((idx + 1 for idx, rel in enumerate(binary) if rel), None)
        totals["MRR"] += 1.0 / first if first else 0.0
        evaluated += 1
    if evaluated == 0:
        raise RuntimeError("No qrels were evaluated.")
    totals = {key: value / evaluated for key, value in totals.items()}
    totals["queries"] = float(evaluated)
    return totals


def load_queries(args: argparse.Namespace, qrels: dict[str, set[str]]) -> tuple[list[str], list[str]]:
    qids: list[str] = []
    texts: list[str] = []
    for row in read_jsonl_limited(args.hotpotqa_dir / "queries.jsonl"):
        qid = str(row["_id"])
        if qid not in qrels:
            continue
        qids.append(qid)
        texts.append(str(row["text"]))
        if len(qids) >= args.limit_queries:
            break
    return qids, texts


def load_candidate_corpus(
    args: argparse.Namespace,
    needed_relevant: set[str],
) -> tuple[list[str], list[str], dict[str, Any]]:
    docs: dict[str, str] = {}
    distractors = 0
    found_relevant: set[str] = set()
    scanned = 0
    for row in read_jsonl_limited(args.hotpotqa_dir / "corpus.jsonl", args.max_corpus_scan):
        scanned += 1
        docid = str(row["_id"])
        text = (str(row.get("title", "")) + " " + str(row.get("text", ""))).strip()
        is_relevant = docid in needed_relevant
        if is_relevant:
            docs[docid] = text
            found_relevant.add(docid)
        elif distractors < args.limit_distractors:
            docs[docid] = text
            distractors += 1
        if distractors >= args.limit_distractors and found_relevant >= needed_relevant:
            break
    docids = list(docs.keys())
    texts = [docs[x] for x in docids]
    meta = {
        "candidate_docs": len(docids),
        "distractors": distractors,
        "needed_relevant_docs": len(needed_relevant),
        "found_relevant_docs": len(found_relevant),
        "relevance_coverage": len(found_relevant) / max(len(needed_relevant), 1),
        "corpus_rows_scanned": scanned,
        "max_corpus_scan": args.max_corpus_scan,
    }
    return docids, texts, meta


def encode_all(encoder: OnnxQDQEncoder, texts: list[str], is_query: bool, batch_size: int) -> tuple[np.ndarray, float]:
    outputs: list[np.ndarray] = []
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        outputs.append(encoder.encode(texts[start : start + batch_size], is_query=is_query))
        end = min(start + batch_size, len(texts))
        if end == len(texts) or end % (batch_size * 20) == 0:
            print(f"  encoded {end}/{len(texts)} {'queries' if is_query else 'docs'}", flush=True)
    elapsed = time.perf_counter() - started
    return np.concatenate(outputs, axis=0).astype(np.float32), elapsed


def exact_search(query_emb: np.ndarray, doc_emb: np.ndarray, docids: list[str], top_k: int, batch_size: int) -> tuple[list[list[str]], float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    doc_gpu = torch.from_numpy(doc_emb).to(device=device, dtype=torch.float16)
    retrieved: list[list[str]] = []
    with torch.inference_mode():
        for start in range(0, len(query_emb), batch_size):
            end = min(start + batch_size, len(query_emb))
            q_gpu = torch.from_numpy(query_emb[start:end]).to(device=device, dtype=torch.float16)
            scores = q_gpu @ doc_gpu.T
            _, idx = torch.topk(scores, k=min(top_k, len(docids)), dim=1)
            for row in idx.cpu().numpy():
                retrieved.append([docids[int(i)] for i in row])
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    del doc_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return retrieved, elapsed


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = ["# v6 ONNX TensorRT HotpotQA Smoke", ""]
    lines.append(
        "This is a candidate-corpus smoke test. It is useful for deployment sanity checks, "
        "but it is not the full 5.2M HotpotQA result."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    for key, value in report["setup"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Candidate Corpus")
    lines.append("")
    for key, value in report["candidate_corpus"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    m = report["metrics"]
    lines.append(f"- NDCG@10: `{m['NDCG@10']:.5f}`")
    lines.append(f"- NDCG@100: `{m['NDCG@100']:.5f}`")
    lines.append(f"- Recall@100: `{m['Recall@100']:.5f}`")
    lines.append(f"- MRR: `{m['MRR']:.5f}`")
    lines.append("")
    lines.append("## Timing")
    lines.append("")
    for key, value in report["timing"].items():
        lines.append(f"- {key}: `{value}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-qdq", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA)
    parser.add_argument("--qrels-split", default="test", choices=["dev", "test", "train"])
    parser.add_argument("--limit-queries", type=int, default=200)
    parser.add_argument("--limit-distractors", type=int, default=10000)
    parser.add_argument("--max-corpus-scan", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--search-batch-size", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR / "hotpotqa_trt_smoke")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUT_DIR / "hotpotqa_trt_smoke" / "smoke_metrics.json")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUT_DIR / "hotpotqa_trt_smoke" / "smoke_metrics.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    qids, qtexts = load_queries(args, qrels)
    needed_relevant = {docid for qid in qids for docid in qrels.get(qid, set())}
    docids, doctexts, corpus_meta = load_candidate_corpus(args, needed_relevant)
    print(f"Loaded {len(qids)} queries and {len(docids)} candidate docs: {corpus_meta}", flush=True)

    encoder = OnnxQDQEncoder(args, "onnx_qdq_trt")
    query_emb, query_seconds = encode_all(encoder, qtexts, is_query=True, batch_size=args.batch_size)
    doc_emb, doc_seconds = encode_all(encoder, doctexts, is_query=False, batch_size=args.batch_size)
    retrieved, search_seconds = exact_search(query_emb, doc_emb, docids, args.top_k, args.search_batch_size)
    metrics = compute_metrics(qids, retrieved, qrels)

    report = {
        "setup": {
            "onnx_qdq": str(args.onnx_qdq),
            "providers": encoder.providers,
            "qrels_split": args.qrels_split,
            "query_count": len(qids),
            "max_seq_length": args.max_seq_length,
            "batch_size": args.batch_size,
            "query_prefix": QUERY_PREFIX,
        },
        "candidate_corpus": corpus_meta,
        "metrics": metrics,
        "timing": {
            "query_encode_seconds": query_seconds,
            "doc_encode_seconds": doc_seconds,
            "search_seconds": search_seconds,
            "docs_per_second": len(doctexts) / max(doc_seconds, 1e-9),
            "queries_per_second": len(qtexts) / max(query_seconds, 1e-9),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(json.dumps({"metrics": metrics, "candidate_corpus": corpus_meta}, indent=2))
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
