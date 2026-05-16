"""Naive asymmetric L10/L12 retrieval evaluation.

This is a confirmation experiment for cross-space mismatch:
query embeddings and document embeddings may come from different exits and
different precision/QAT sources. No alignment, fusion, or training is applied.
"""
from __future__ import annotations

import argparse
import json
import math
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

from eval_hotpotqa import dcg, read_qrels  # noqa: E402


DEFAULT_CACHE_DIR = ROOT / "eval_cache"
DEFAULT_HOTPOTQA_DIR = ROOT / "hotpotqa"
DEFAULT_OUTPUT_DIR = ROOT / "asymmetric_naive_results"
PREFIXES = {
    "bf16": "probe_l10_vcr_uni_bf16_finalraw_l10head_seq256",
    "int8": "probe_l10_qat_v6_top3_1000_full_seq256",
}
KNOWN_NDCG10 = {
    "C1_L12_BF16__L12_BF16": 0.652291,
    "C2_L10_BF16__L10_BF16": 0.473113,
    "C3_L12_INT8__L12_INT8": 0.645218,
    "C4_L10_INT8__L10_INT8": 0.456179,
}


def source_paths(cache_dir: Path, source: str) -> dict[str, Path]:
    prefix = PREFIXES[source]
    return {
        "corpus_ids": cache_dir / f"{prefix}_corpus_ids.u64.memmap",
        "corpus_meta": cache_dir / f"{prefix}_corpus_meta.json",
        "query_meta": cache_dir / f"{prefix}_query_meta.json",
        "final_query": cache_dir / f"{prefix}_final_query_768_f16.memmap",
        "l10_query": cache_dir / f"{prefix}_l10_query_768_f16.memmap",
        "final_corpus": cache_dir / f"{prefix}_final_corpus_768_f16.memmap",
        "l10_corpus": cache_dir / f"{prefix}_l10_corpus_768_f16.memmap",
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ids_and_meta(cache_dir: Path, source: str) -> tuple[np.memmap, dict[str, Any], dict[str, Any]]:
    p = source_paths(cache_dir, source)
    corpus_meta = read_json(p["corpus_meta"])
    query_meta = read_json(p["query_meta"])
    ids = np.memmap(p["corpus_ids"], dtype=np.uint64, mode="r", shape=(int(corpus_meta["count"]),))
    return ids, corpus_meta, query_meta


def load_query(cache_dir: Path, source: str, exit_name: str) -> np.memmap:
    p = source_paths(cache_dir, source)
    qmeta = read_json(p["query_meta"])
    key = "final_query" if exit_name == "l12" else "l10_query"
    return np.memmap(p[key], dtype=np.float16, mode="r", shape=(int(qmeta["count"]), int(qmeta.get("dim", 768))))


def load_corpus(cache_dir: Path, source: str, exit_name: str) -> np.memmap:
    p = source_paths(cache_dir, source)
    cmeta = read_json(p["corpus_meta"])
    key = "final_corpus" if exit_name == "l12" else "l10_corpus"
    return np.memmap(p[key], dtype=np.float16, mode="r", shape=(int(cmeta["count"]), int(cmeta.get("dim", 768))))


def ndcg10_for_row(qid: str, doc_ids: list[int], qrels: dict[str, set[int]]) -> float:
    relevant = qrels.get(qid)
    if not relevant:
        return 0.0
    rels = [1 if int(doc_id) in relevant else 0 for doc_id in doc_ids[:10]]
    ideal = [1] * len(relevant)
    return float(dcg(rels, 10) / max(dcg(ideal, 10), 1e-12))


@torch.inference_mode()
def search_ndcg10(
    config_id: str,
    query_ids: list[str],
    query_emb: np.memmap,
    corpus_emb: np.memmap,
    corpus_ids: np.memmap,
    qrels: dict[str, set[int]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = args.device
    query_tensor = torch.from_numpy(np.asarray(query_emb)).to(device=device, dtype=torch.float16)
    corpus_count = corpus_emb.shape[0]
    k = min(args.top_k, corpus_count)
    ndcg_sum = 0.0
    evaluated = 0
    started = time.perf_counter()

    for qs in range(0, query_tensor.shape[0], args.query_chunk):
        qe = min(qs + args.query_chunk, query_tensor.shape[0])
        q = query_tensor[qs:qe]
        rows = qe - qs
        best_scores = torch.full((rows, k), -float("inf"), device=device, dtype=torch.float16)
        best_indices = torch.full((rows, k), -1, device=device, dtype=torch.long)

        for cs in range(0, corpus_count, args.corpus_chunk):
            ce = min(cs + args.corpus_chunk, corpus_count)
            corpus_np = np.asarray(corpus_emb[cs:ce]).copy()
            corpus = torch.from_numpy(corpus_np).to(device=device, dtype=torch.float16)
            scores = q @ corpus.T
            ck = min(k, scores.shape[1])
            chunk_scores, chunk_indices = torch.topk(scores, k=ck, dim=1)
            chunk_indices += cs
            merged_scores = torch.cat([best_scores, chunk_scores], dim=1)
            merged_indices = torch.cat([best_indices, chunk_indices], dim=1)
            best_scores, picked = torch.topk(merged_scores, k=k, dim=1)
            best_indices = torch.gather(merged_indices, dim=1, index=picked)

        idx_np = best_indices.cpu().numpy()
        for local_i, qid in enumerate(query_ids[qs:qe]):
            ranked_ids = [int(corpus_ids[int(pos)]) for pos in idx_np[local_i]]
            ndcg_sum += ndcg10_for_row(qid, ranked_ids, qrels)
            evaluated += 1

        elapsed = max(time.perf_counter() - started, 1e-9)
        print(f"{config_id}: {qe}/{len(query_ids)} ({qe / elapsed:.2f} q/s)")

    ndcg = ndcg_sum / max(evaluated, 1)
    return {
        "config": config_id,
        "NDCG@10": ndcg,
        "queries": evaluated,
        "seconds": time.perf_counter() - started,
        "queries_per_second": evaluated / max(time.perf_counter() - started, 1e-9),
    }


def configs() -> list[dict[str, str]]:
    return [
        {"id": "C1_L12_BF16__L12_BF16", "q_source": "bf16", "q_exit": "l12", "d_source": "bf16", "d_exit": "l12", "type": "sym baseline"},
        {"id": "C2_L10_BF16__L10_BF16", "q_source": "bf16", "q_exit": "l10", "d_source": "bf16", "d_exit": "l10", "type": "sym L10"},
        {"id": "C3_L12_INT8__L12_INT8", "q_source": "int8", "q_exit": "l12", "d_source": "int8", "d_exit": "l12", "type": "sym INT8"},
        {"id": "C4_L10_INT8__L10_INT8", "q_source": "int8", "q_exit": "l10", "d_source": "int8", "d_exit": "l10", "type": "sym INT8 L10"},
        {"id": "C5_L10_INT8__L12_BF16", "q_source": "int8", "q_exit": "l10", "d_source": "bf16", "d_exit": "l12", "type": "core asymmetric"},
        {"id": "C6_L10_BF16__L12_BF16", "q_source": "bf16", "q_exit": "l10", "d_source": "bf16", "d_exit": "l12", "type": "asym no quant"},
        {"id": "C7_L12_BF16__L10_BF16", "q_source": "bf16", "q_exit": "l12", "d_source": "bf16", "d_exit": "l10", "type": "reverse asym"},
        {"id": "C8_L10_INT8__L12_INT8", "q_source": "int8", "q_exit": "l10", "d_source": "int8", "d_exit": "l12", "type": "all INT8 asym"},
    ]


def write_report(payload: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# Step 8 Naive Asymmetric Encoding Report")
    lines.append("")
    lines.append("This experiment directly scores query embeddings and document embeddings from potentially different exits/spaces. No alignment or fusion training is used.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| ID | Query | Doc | Type | NDCG@10 | Known / Sanity Δ |")
    lines.append("|---|---|---|---|---:|---:|")
    for row in payload["results"]:
        known = row.get("known_NDCG@10")
        delta = "" if known is None else f"{row['NDCG@10'] - known:+.6f}"
        lines.append(
            f"| `{row['config']}` | {row['query']} | {row['doc']} | {row['type']} | "
            f"{row['NDCG@10']:.6f} | {delta} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    by_id = {row["config"].split("_", 1)[0]: row for row in payload["results"]}
    if all(key in by_id for key in ("C5", "C6", "C7", "C8")):
        c5 = by_id["C5"]
        c6 = by_id["C6"]
        c7 = by_id["C7"]
        c8 = by_id["C8"]
        if c5["NDCG@10"] < 0.05 and c6["NDCG@10"] < 0.05 and c7["NDCG@10"] < 0.05:
            lines.append("Naive cross-exit scoring fails as predicted: L10 and L12 occupy incompatible retrieval spaces without alignment training.")
        elif c5["NDCG@10"] > 0.30:
            lines.append("C5 is unexpectedly high. Debug memmap pairing and query/doc ordering before making a claim.")
        else:
            lines.append("Naive cross-exit scoring preserves partial signal but remains far below usable retrieval quality.")
        lines.append("")
        lines.append(f"C5 - C6: `{c5['NDCG@10'] - c6['NDCG@10']:+.6f}`")
        lines.append(f"C8: `{c8['NDCG@10']:.6f}`")
    else:
        lines.append("Partial run: asymmetric C5-C8 configs were not all present, so final interpretation is deferred.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- C1-C4 are sanity checks against existing symmetric HotpotQA numbers.")
    lines.append("- C5 is the requested core experiment: INT8 L10 query against BF16 L12 documents.")
    lines.append("- If C5/C6/C7 are near zero, further naive asymmetric variations should be stopped; alignment training is the correct next step.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--corpus-chunk", type=int, default=100000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--only", default="", help="Comma-separated config IDs to run, e.g. C1,C5")
    parser.add_argument("--stop-on-sanity-fail", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Device: {args.device}")
    if args.device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    qrels = read_qrels(args.hotpotqa_dir / "qrels" / "test.tsv")
    _, _, bf16_qmeta = load_ids_and_meta(args.cache_dir, "bf16")
    _, _, int8_qmeta = load_ids_and_meta(args.cache_dir, "int8")
    if bf16_qmeta["query_ids"] != int8_qmeta["query_ids"]:
        raise RuntimeError("BF16 and INT8 query order differs; asymmetric results would be invalid.")
    query_ids = [str(qid) for qid in bf16_qmeta["query_ids"]]

    selected_prefixes = {item.strip() for item in args.only.split(",") if item.strip()}
    rows: list[dict[str, Any]] = []
    for cfg in configs():
        short_id = cfg["id"].split("_", 1)[0]
        if selected_prefixes and short_id not in selected_prefixes and cfg["id"] not in selected_prefixes:
            continue
        corpus_ids, _, _ = load_ids_and_meta(args.cache_dir, cfg["d_source"])
        q = load_query(args.cache_dir, cfg["q_source"], cfg["q_exit"])
        d = load_corpus(args.cache_dir, cfg["d_source"], cfg["d_exit"])
        print(f"Running {cfg['id']}: query={cfg['q_source']}:{cfg['q_exit']} doc={cfg['d_source']}:{cfg['d_exit']}")
        result = search_ndcg10(cfg["id"], query_ids, q, d, corpus_ids, qrels, args)
        result.update(
            {
                "query": f"{cfg['q_exit'].upper()} {cfg['q_source'].upper()}",
                "doc": f"{cfg['d_exit'].upper()} {cfg['d_source'].upper()}",
                "type": cfg["type"],
                "known_NDCG@10": KNOWN_NDCG10.get(cfg["id"]),
            }
        )
        rows.append(result)
        known = KNOWN_NDCG10.get(cfg["id"])
        if known is not None:
            delta = abs(result["NDCG@10"] - known)
            print(f"Sanity {cfg['id']}: observed={result['NDCG@10']:.6f} known={known:.6f} abs_delta={delta:.6f}")
            if args.stop_on_sanity_fail and delta > 0.0015:
                raise RuntimeError(f"Sanity check failed for {cfg['id']}: delta={delta:.6f}")

    payload = {
        "protocol": "naive_asymmetric_no_alignment",
        "query_order_checked": True,
        "top_k": args.top_k,
        "results": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "step8_asymmetric_naive_results.json"
    report_path = ROOT / "step8_asymmetric_naive_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, report_path)
    print(f"Saved JSON: {json_path}")
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
