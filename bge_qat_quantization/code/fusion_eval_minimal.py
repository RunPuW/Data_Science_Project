"""Minimal L10/L12 hybrid scoring on HotpotQA test.

Exploratory protocol:
- No training, no forward pass.
- Use existing BF16 / INT8 L10 and L12 memmaps.
- Test-tuned/oracle alpha grid only.
- Per-query z-score over union(top1000_L10, top1000_L12).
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
DEFAULT_OUTPUT_DIR = ROOT / "hybrid_scoring_minimal"
PREFIXES = {
    "bf16": "probe_l10_vcr_uni_bf16_finalraw_l10head_seq256",
    "int8": "probe_l10_qat_v6_top3_1000_full_seq256",
}


def paths(cache_dir: Path, prefix: str) -> dict[str, Path]:
    return {
        "corpus_ids": cache_dir / f"{prefix}_corpus_ids.u64.memmap",
        "final_corpus": cache_dir / f"{prefix}_final_corpus_768_f16.memmap",
        "l10_corpus": cache_dir / f"{prefix}_l10_corpus_768_f16.memmap",
        "corpus_meta": cache_dir / f"{prefix}_corpus_meta.json",
        "final_query": cache_dir / f"{prefix}_final_query_768_f16.memmap",
        "l10_query": cache_dir / f"{prefix}_l10_query_768_f16.memmap",
        "query_meta": cache_dir / f"{prefix}_query_meta.json",
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_bundle(cache_dir: Path, mode: str) -> dict[str, Any]:
    prefix = PREFIXES[mode]
    p = paths(cache_dir, prefix)
    corpus_meta = read_json(p["corpus_meta"])
    query_meta = read_json(p["query_meta"])
    count = int(corpus_meta["count"])
    qcount = int(query_meta["count"])
    dim = int(corpus_meta.get("dim", 768))
    return {
        "mode": mode,
        "prefix": prefix,
        "corpus_ids": np.memmap(p["corpus_ids"], dtype=np.uint64, mode="r", shape=(count,)),
        "final_corpus": np.memmap(p["final_corpus"], dtype=np.float16, mode="r", shape=(count, dim)),
        "l10_corpus": np.memmap(p["l10_corpus"], dtype=np.float16, mode="r", shape=(count, dim)),
        "query_ids": [str(qid) for qid in query_meta["query_ids"]],
        "final_query": np.memmap(p["final_query"], dtype=np.float16, mode="r", shape=(qcount, dim)),
        "l10_query": np.memmap(p["l10_query"], dtype=np.float16, mode="r", shape=(qcount, dim)),
        "count": count,
        "qcount": qcount,
        "dim": dim,
    }


def candidate_cache_path(output_dir: Path, mode: str, k: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{mode}_top{k}_candidates.npz"


@torch.inference_mode()
def build_or_load_candidates(bundle: dict[str, Any], args: argparse.Namespace) -> dict[str, np.ndarray]:
    cache_path = candidate_cache_path(args.output_dir, bundle["mode"], args.top_k)
    if cache_path.exists() and not args.rebuild_candidates:
        print(f"Loaded {bundle['mode']} candidate cache: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    device = args.device
    q_final = torch.from_numpy(np.asarray(bundle["final_query"])).to(device=device, dtype=torch.float16)
    q_l10 = torch.from_numpy(np.asarray(bundle["l10_query"])).to(device=device, dtype=torch.float16)
    qn = int(bundle["qcount"])
    cn = int(bundle["count"])
    k = min(args.top_k, cn)
    final_idx = np.empty((qn, k), dtype=np.int64)
    l10_idx = np.empty((qn, k), dtype=np.int64)
    final_score = np.empty((qn, k), dtype=np.float16)
    l10_score = np.empty((qn, k), dtype=np.float16)

    started = time.perf_counter()
    for qs in range(0, qn, args.query_chunk):
        qe = min(qs + args.query_chunk, qn)
        qf = q_final[qs:qe]
        ql = q_l10[qs:qe]
        rows = qe - qs
        best_f_score = torch.full((rows, k), -float("inf"), device=device, dtype=torch.float16)
        best_l_score = torch.full((rows, k), -float("inf"), device=device, dtype=torch.float16)
        best_f_idx = torch.full((rows, k), -1, device=device, dtype=torch.long)
        best_l_idx = torch.full((rows, k), -1, device=device, dtype=torch.long)

        for cs in range(0, cn, args.corpus_chunk):
            ce = min(cs + args.corpus_chunk, cn)
            cf = torch.from_numpy(np.asarray(bundle["final_corpus"][cs:ce]).copy()).to(device=device, dtype=torch.float16)
            cl = torch.from_numpy(np.asarray(bundle["l10_corpus"][cs:ce]).copy()).to(device=device, dtype=torch.float16)
            sf = qf @ cf.T
            sl = ql @ cl.T
            ck = min(k, sf.shape[1])

            fs, fi = torch.topk(sf, k=ck, dim=1)
            ls, li = torch.topk(sl, k=ck, dim=1)
            fi += cs
            li += cs

            merged_score = torch.cat([best_f_score, fs], dim=1)
            merged_idx = torch.cat([best_f_idx, fi], dim=1)
            best_f_score, picked = torch.topk(merged_score, k=k, dim=1)
            best_f_idx = torch.gather(merged_idx, dim=1, index=picked)

            merged_score = torch.cat([best_l_score, ls], dim=1)
            merged_idx = torch.cat([best_l_idx, li], dim=1)
            best_l_score, picked = torch.topk(merged_score, k=k, dim=1)
            best_l_idx = torch.gather(merged_idx, dim=1, index=picked)

        final_idx[qs:qe] = best_f_idx.cpu().numpy()
        l10_idx[qs:qe] = best_l_idx.cpu().numpy()
        final_score[qs:qe] = best_f_score.cpu().numpy().astype(np.float16)
        l10_score[qs:qe] = best_l_score.cpu().numpy().astype(np.float16)
        done = qe
        elapsed = max(time.perf_counter() - started, 1e-9)
        print(f"{bundle['mode']}: top{k} candidates {done}/{qn} ({done / elapsed:.2f} q/s)")

    payload = {
        "final_idx": final_idx,
        "final_score": final_score,
        "l10_idx": l10_idx,
        "l10_score": l10_score,
    }
    np.savez(cache_path, **payload)
    print(f"Saved {bundle['mode']} candidate cache: {cache_path}")
    return payload


def ndcg_at_10(qid: str, ranked_doc_ids: list[int], qrels: dict[str, set[int]]) -> float:
    relevant = qrels.get(qid)
    if not relevant:
        return 0.0
    rels = [1 if int(doc_id) in relevant else 0 for doc_id in ranked_doc_ids[:10]]
    ideal = [1] * len(relevant)
    return float(dcg(rels, 10) / max(dcg(ideal, 10), 1e-12))


def zscore(x: np.ndarray) -> np.ndarray:
    mean = float(x.mean())
    std = float(x.std())
    return (x - mean) / max(std, 1e-8)


def exact_scores_for_union(
    qi: int,
    bundle: dict[str, Any],
    candidates: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    union = np.unique(np.concatenate([candidates["final_idx"][qi], candidates["l10_idx"][qi]])).astype(np.int64)
    if device.type == "cuda":
        qf = torch.from_numpy(np.asarray(bundle["final_query"][qi]).copy()).to(device=device, dtype=torch.float16)
        ql = torch.from_numpy(np.asarray(bundle["l10_query"][qi]).copy()).to(device=device, dtype=torch.float16)
        cf = torch.from_numpy(np.asarray(bundle["final_corpus"][union]).copy()).to(device=device, dtype=torch.float16)
        cl = torch.from_numpy(np.asarray(bundle["l10_corpus"][union]).copy()).to(device=device, dtype=torch.float16)
        final_scores = torch.mv(cf, qf).float().cpu().numpy()
        l10_scores = torch.mv(cl, ql).float().cpu().numpy()
    else:
        qf = np.asarray(bundle["final_query"][qi], dtype=np.float32)
        ql = np.asarray(bundle["l10_query"][qi], dtype=np.float32)
        cf = np.asarray(bundle["final_corpus"][union], dtype=np.float32)
        cl = np.asarray(bundle["l10_corpus"][union], dtype=np.float32)
        final_scores = cf @ qf
        l10_scores = cl @ ql
    return union, final_scores.astype(np.float32), l10_scores.astype(np.float32)


def evaluate_mode(
    bundle: dict[str, Any],
    candidates: dict[str, np.ndarray],
    qrels: dict[str, set[int]],
    alphas: list[float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    query_ids = bundle["query_ids"]
    corpus_ids = bundle["corpus_ids"]
    sums = {alpha: 0.0 for alpha in alphas}
    count = 0
    started = time.perf_counter()
    for qi, qid in enumerate(query_ids):
        union, fs, ls = exact_scores_for_union(qi, bundle, candidates, args.device)
        fz = zscore(fs)
        lz = zscore(ls)
        for alpha in alphas:
            fused = alpha * lz + (1.0 - alpha) * fz
            order = np.argpartition(-fused, kth=min(10, fused.shape[0] - 1))[:10]
            order = order[np.argsort(-fused[order])]
            doc_ids = [int(corpus_ids[int(pos)]) for pos in union[order]]
            sums[alpha] += ndcg_at_10(qid, doc_ids, qrels)
        count += 1
        if count % 500 == 0:
            elapsed = max(time.perf_counter() - started, 1e-9)
            print(f"{bundle['mode']}: fused {count}/{len(query_ids)} ({count / elapsed:.2f} q/s)")
    results = []
    for alpha in alphas:
        results.append({"alpha": alpha, "NDCG@10": sums[alpha] / max(count, 1)})
    best = max(results, key=lambda row: row["NDCG@10"])
    return {"mode": bundle["mode"], "results": results, "best": best, "queries": count}


def write_report(payload: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# Step 7 Hybrid Scoring Minimal Report")
    lines.append("")
    lines.append("This is an exploratory oracle-alpha experiment on HotpotQA test.")
    lines.append("Alpha is test-tuned, so results are upper-bound diagnostics, not final publication numbers.")
    lines.append("")
    for mode_result in payload["modes"]:
        mode = mode_result["mode"]
        lines.append(f"## {mode.upper()}")
        lines.append("")
        lines.append("| Alpha | NDCG@10 |")
        lines.append("|---:|---:|")
        for row in mode_result["results"]:
            lines.append(f"| {row['alpha']:.1f} | {row['NDCG@10']:.6f} |")
        best = mode_result["best"]
        l12 = next(row for row in mode_result["results"] if abs(row["alpha"] - 0.0) < 1e-9)
        delta = best["NDCG@10"] - l12["NDCG@10"]
        lines.append("")
        lines.append(f"Best alpha: `{best['alpha']:.1f}`")
        lines.append(f"Best - L12-only delta: `{delta:+.6f}`")
        lines.append("")
    lines.append("## Decision Aid")
    lines.append("")
    lines.append("- BF16 fusion >= L12 + 0.005: evidence for true L10/L12 complementarity.")
    lines.append("- INT8 fusion improves but BF16 does not: likely ensemble denoising under quantization noise.")
    lines.append("- Both improve <= 0.003: no useful complementarity in this exploratory setting.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("bf16", "int8", "both"), default="both")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alphas", default="0.0,0.2,0.3,0.4,0.5,0.7,1.0")
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--query-chunk", type=int, default=64)
    parser.add_argument("--corpus-chunk", type=int, default=100000)
    parser.add_argument("--rebuild-candidates", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Device: {args.device}")
    if args.device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / "test.tsv")
    modes = ["bf16", "int8"] if args.mode == "both" else [args.mode]
    mode_payloads = []
    for mode in modes:
        print(f"=== {mode.upper()} fusion ===")
        bundle = load_bundle(args.cache_dir, mode)
        candidates = build_or_load_candidates(bundle, args)
        mode_payloads.append(evaluate_mode(bundle, candidates, qrels, alphas, args))
    payload = {
        "protocol": "minimal_oracle_alpha_test_tuned",
        "alphas": alphas,
        "top_k": args.top_k,
        "modes": mode_payloads,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "step7_hybrid_scoring_minimal_results.json"
    md_path = ROOT / "step7_hybrid_scoring_minimal_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, md_path)
    print(f"Saved JSON: {json_path}")
    print(f"Saved report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
