"""Mini-NDCG calibration from existing full HotpotQA embedding memmaps.

The mini corpus is built as:
  all qrels-positive docs + fixed hash-selected distractors up to target size.

This avoids the degenerate "hash-only 100K corpus has almost no positives"
problem while still keeping the distractor pool deterministic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_hotpotqa import compute_metrics, exact_search, load_queries, read_qrels  # noqa: E402


DEFAULT_HOTPOTQA_DIR = ROOT / "hotpotqa"
DEFAULT_CACHE_DIR = ROOT / "eval_cache"


def splitmix64(values: np.ndarray, seed: int) -> np.ndarray:
    x = values.astype(np.uint64, copy=False) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def load_full_arrays(args: argparse.Namespace) -> dict[str, Any]:
    corpus_meta = json.loads((args.cache_dir / f"{args.cache_prefix}_corpus_meta.json").read_text(encoding="utf-8"))
    query_meta = json.loads((args.cache_dir / f"{args.cache_prefix}_query_meta.json").read_text(encoding="utf-8"))
    count = int(corpus_meta["count"])
    dim = int(corpus_meta["dim"])
    qcount = int(query_meta["count"])
    return {
        "corpus_meta": corpus_meta,
        "query_meta": query_meta,
        "corpus_ids": np.memmap(args.cache_dir / f"{args.cache_prefix}_corpus_ids.u64.memmap", dtype=np.uint64, mode="r", shape=(count,)),
        "final_corpus": np.memmap(args.cache_dir / f"{args.cache_prefix}_final_corpus_768_f16.memmap", dtype=np.float16, mode="r", shape=(count, dim)),
        "l10_corpus": np.memmap(args.cache_dir / f"{args.cache_prefix}_l10_corpus_768_f16.memmap", dtype=np.float16, mode="r", shape=(count, dim)),
        "final_query": np.memmap(args.cache_dir / f"{args.cache_prefix}_final_query_768_f16.memmap", dtype=np.float16, mode="r", shape=(qcount, dim)),
        "l10_query": np.memmap(args.cache_dir / f"{args.cache_prefix}_l10_query_768_f16.memmap", dtype=np.float16, mode="r", shape=(qcount, dim)),
    }


def build_mini_indices(corpus_ids: np.memmap, qrels: dict[str, set[int]], target_size: int, seed: int) -> dict[str, Any]:
    all_relevant_doc_ids = np.asarray(sorted({doc_id for docs in qrels.values() for doc_id in docs}), dtype=np.uint64)
    ids = np.asarray(corpus_ids)
    relevant_mask = np.isin(ids, all_relevant_doc_ids)
    relevant_indices = np.nonzero(relevant_mask)[0].astype(np.int64)
    if relevant_indices.shape[0] > target_size:
        raise ValueError(f"Relevant docs alone exceed target size: {relevant_indices.shape[0]} > {target_size}")

    fill = target_size - relevant_indices.shape[0]
    nonrel_indices = np.nonzero(~relevant_mask)[0].astype(np.int64)
    nonrel_hash = splitmix64(ids[nonrel_indices], seed)
    chosen_local = np.argpartition(nonrel_hash, fill)[:fill]
    distractor_indices = nonrel_indices[chosen_local]
    selected = np.concatenate([relevant_indices, distractor_indices])
    selected.sort()

    selected_doc_ids = set(int(item) for item in ids[selected])
    covered_queries = 0
    all_rels_covered_queries = 0
    for docs in qrels.values():
        if any(doc_id in selected_doc_ids for doc_id in docs):
            covered_queries += 1
        if all(doc_id in selected_doc_ids for doc_id in docs):
            all_rels_covered_queries += 1

    return {
        "indices": selected,
        "relevant_docs_included": int(relevant_indices.shape[0]),
        "distractors_included": int(distractor_indices.shape[0]),
        "selected_doc_ids": selected_doc_ids,
        "query_at_least_one_relevant_coverage": covered_queries / max(len(qrels), 1),
        "query_all_relevant_coverage": all_rels_covered_queries / max(len(qrels), 1),
    }


def run_mini_search(
    name: str,
    query_ids: list[str],
    query_emb: np.ndarray,
    corpus_emb: np.ndarray,
    selected_corpus_ids: np.ndarray,
    qrels: dict[str, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    top_indices = exact_search(query_emb, corpus_emb, args.top_k, device, args)
    elapsed = time.perf_counter() - started
    top_doc_ids = np.asarray(selected_corpus_ids[top_indices], dtype=np.uint64)
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)
    return {
        "metrics": metrics,
        "exact_search": {
            "seconds": elapsed,
            "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
            "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        },
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    full = payload["full_metrics_anchor"]
    final = payload["final"]["metrics"]
    l10 = payload["l10"]["metrics"]
    text = f"""# Probe L10 Mini-NDCG Calibration

Date: 2026-05-01

Mini corpus construction:

```text
all HotpotQA test qrels-positive docs
+ fixed hash-selected distractors
= {payload['mini_corpus']['selected_docs']} total docs
```

This is a pilot gate calibration corpus, not a formal full-corpus result.

| Item | Value |
|---|---:|
| Target docs | {payload['mini_corpus']['target_docs']} |
| Selected docs | {payload['mini_corpus']['selected_docs']} |
| Relevant docs included | {payload['mini_corpus']['relevant_docs_included']} |
| Distractors included | {payload['mini_corpus']['distractors_included']} |
| Query at-least-one-relevant coverage | {payload['mini_corpus']['query_at_least_one_relevant_coverage']:.4f} |
| Query all-relevant coverage | {payload['mini_corpus']['query_all_relevant_coverage']:.4f} |

## Calibration Results

| Exit | Mini NDCG@10 | Full NDCG@10 | Mini - Full |
|---|---:|---:|---:|
| Final / L12 | {final['NDCG@10']:.6f} | {full['final']['NDCG@10']:.6f} | {final['NDCG@10'] - full['final']['NDCG@10']:+.6f} |
| L10 | {l10['NDCG@10']:.6f} | {full['l10']['NDCG@10']:.6f} | {l10['NDCG@10'] - full['l10']['NDCG@10']:+.6f} |

Full mini metrics:

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final / L12 | {final['NDCG@10']:.6f} | {final['NDCG@100']:.6f} | {final['Recall@100']:.6f} | {final['MRR']:.6f} |
| L10 | {l10['NDCG@10']:.6f} | {l10['NDCG@100']:.6f} | {l10['Recall@100']:.6f} | {l10['MRR']:.6f} |

Recommended use:

```text
Use this only as a cheap ranking-aware pilot signal.
Do not present it as official HotpotQA retrieval quality.
Full 5.2M evaluation remains the formal gate.
```
"""
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", default="probe_l10_qat_v6_top3_1000_full_seq256")
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--target-docs", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--search-query-chunk-size", type=int, default=256)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_CACHE_DIR / "probe_l10_qat_v6_top3_1000_mini_ndcg_calibration.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "probe_l10_mini_ndcg_calibration_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = load_full_arrays(args)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, _ = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, None)
    mini = build_mini_indices(arrays["corpus_ids"], qrels, args.target_docs, args.seed)
    selected = mini["indices"]
    selected_ids = np.asarray(arrays["corpus_ids"][selected], dtype=np.uint64)

    final_corpus = np.asarray(arrays["final_corpus"][selected], dtype=np.float16)
    l10_corpus = np.asarray(arrays["l10_corpus"][selected], dtype=np.float16)
    final_query = np.asarray(arrays["final_query"], dtype=np.float16)
    l10_query = np.asarray(arrays["l10_query"], dtype=np.float16)

    full_metrics_path = args.cache_dir / f"{args.cache_prefix}_hotpotqa_{args.qrels_split}_metrics.json"
    full_payload = json.loads(full_metrics_path.read_text(encoding="utf-8"))
    full_anchor = {
        "final": full_payload["final"]["metrics"],
        "l10": full_payload["l10"]["metrics"],
    }

    final_result = run_mini_search("final", query_ids, final_query, final_corpus, selected_ids, qrels, args, device)
    l10_result = run_mini_search("l10", query_ids, l10_query, l10_corpus, selected_ids, qrels, args, device)

    payload = {
        "cache_prefix": args.cache_prefix,
        "qrels_split": args.qrels_split,
        "seed": args.seed,
        "mini_corpus": {
            "target_docs": args.target_docs,
            "selected_docs": int(selected.shape[0]),
            "relevant_docs_included": mini["relevant_docs_included"],
            "distractors_included": mini["distractors_included"],
            "query_at_least_one_relevant_coverage": mini["query_at_least_one_relevant_coverage"],
            "query_all_relevant_coverage": mini["query_all_relevant_coverage"],
            "construction": "all qrels-positive docs + fixed hash-selected distractors",
        },
        "full_metrics_anchor": full_anchor,
        "final": final_result,
        "l10": l10_result,
        "notes": [
            "Mini-NDCG is a ranking-aware pilot calibration signal, not formal full-corpus HotpotQA quality.",
            "Relevant docs are forced into the mini corpus to avoid coverage-driven zero metrics.",
        ],
    }
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(args.output_md, payload)
    print(json.dumps(payload, indent=2))
    print(f"Saved {args.output_json}")
    print(f"Saved {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

