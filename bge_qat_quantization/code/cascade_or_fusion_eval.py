"""Hybrid L10/L12 scoring for probe_L10_vcr_uni.

This script answers one narrow question:

    Do L10 and L12 retrieval rankings contain complementary signal?

It intentionally avoids training and only works with existing HotpotQA corpus
embedding memmaps plus newly encoded alpha-tuning queries when needed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_hotpotqa import DEFAULT_QUERY_PREFIX, dcg, read_qrels  # noqa: E402
from eval_probe_l10_dual_baseline import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_HOTPOTQA_DIR,
    DEFAULT_MODEL_DIR,
    ProbeDualEncoder,
    cache_paths as baseline_cache_paths,
    ensure_query_embeddings as ensure_bf16_query_embeddings,
)
from eval_probe_l10_qat_checkpoint import ProbeQATDualEncoder  # noqa: E402


BF16_PREFIX = "probe_l10_vcr_uni_bf16_finalraw_l10head_seq256"
INT8_TOP3_PREFIX = "probe_l10_qat_v6_top3_1000_full_seq256"
INT8_TOP3_CKPT = ROOT / "train_res" / "probe_l10_qat_pilot_1000" / "v6_probe_top3_no_l10_nce_1000" / "checkpoint_1000"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    prefix: str
    kind: str  # bf16 | int8
    checkpoint_dir: Path | None = None
    skip_layers: str = "2,8,9"


@dataclass
class EmbeddingBundle:
    corpus_ids: np.memmap
    corpus_final: np.memmap
    corpus_l10: np.memmap
    query_ids: list[str]
    query_final: np.memmap
    query_l10: np.memmap


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def source_paths(cache_dir: Path, prefix: str) -> dict[str, Path]:
    return {
        "corpus_ids": cache_dir / f"{prefix}_corpus_ids.u64.memmap",
        "corpus_final": cache_dir / f"{prefix}_final_corpus_768_f16.memmap",
        "corpus_l10": cache_dir / f"{prefix}_l10_corpus_768_f16.memmap",
        "corpus_meta": cache_dir / f"{prefix}_corpus_meta.json",
        "query_final": cache_dir / f"{prefix}_final_query_768_f16.memmap",
        "query_l10": cache_dir / f"{prefix}_l10_query_768_f16.memmap",
        "query_meta": cache_dir / f"{prefix}_query_meta.json",
    }


def load_test_bundle(cache_dir: Path, spec: SourceSpec) -> EmbeddingBundle:
    paths = source_paths(cache_dir, spec.prefix)
    corpus_meta = read_json(paths["corpus_meta"])
    query_meta = read_json(paths["query_meta"])
    count = int(corpus_meta["count"])
    qcount = int(query_meta["count"])
    dim = int(corpus_meta.get("dim", 768))
    return EmbeddingBundle(
        corpus_ids=np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(count,)),
        corpus_final=np.memmap(paths["corpus_final"], dtype=np.float16, mode="r", shape=(count, dim)),
        corpus_l10=np.memmap(paths["corpus_l10"], dtype=np.float16, mode="r", shape=(count, dim)),
        query_ids=[str(item) for item in query_meta["query_ids"]],
        query_final=np.memmap(paths["query_final"], dtype=np.float16, mode="r", shape=(qcount, dim)),
        query_l10=np.memmap(paths["query_l10"], dtype=np.float16, mode="r", shape=(qcount, dim)),
    )


def load_all_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row["text"])
    return queries


def choose_dev_queries(
    hotpotqa_dir: Path,
    split: str,
    size: int,
    seed: int,
) -> tuple[list[str], list[str], dict[str, set[int]]]:
    qrels = read_qrels(hotpotqa_dir / "qrels" / f"{split}.tsv")
    all_queries = load_all_queries(hotpotqa_dir / "queries.jsonl")
    available = sorted(qid for qid in qrels if qid in all_queries)
    rng = np.random.default_rng(seed)
    if size > len(available):
        raise ValueError(f"Requested dev size {size}, but only {len(available)} {split} queries are available")
    selected = list(rng.choice(np.asarray(available, dtype=object), size=size, replace=False))
    selected.sort()
    return selected, [all_queries[qid] for qid in selected], qrels


def ensure_dev_bundle(args: argparse.Namespace, spec: SourceSpec) -> EmbeddingBundle:
    corpus_paths = source_paths(args.cache_dir, spec.prefix)
    corpus_meta = read_json(corpus_paths["corpus_meta"])
    count = int(corpus_meta["count"])
    dim = int(corpus_meta.get("dim", 768))
    query_ids, query_texts, _ = choose_dev_queries(args.hotpotqa_dir, args.dev_split, args.dev_size, args.seed)

    dev_prefix = f"hybrid_{spec.name}_{args.dev_split}{args.dev_size}_seed{args.seed}"
    dev_args = argparse.Namespace(
        cache_dir=args.cache_dir,
        cache_prefix=dev_prefix,
        qrels_split=args.dev_split,
        query_prefix=args.query_prefix,
        max_seq_length=args.max_seq_length,
        precision=args.precision,
        model_dir=args.model_dir,
        base_model_dir=args.model_dir,
        checkpoint_dir=spec.checkpoint_dir,
        skip_layers=spec.skip_layers,
        final_probe_head=args.model_dir / "probe_head.pt",
        l10_probe_head=args.model_dir / "probe_head_L10.pt",
        final_head_mode="none",
        l10_head_mode="probe",
        no_probe_heads=False,
        l10_hidden_index=10,
        local_files_only=True,
        query_batch_size=args.query_batch_size,
        corpus_batch_size=args.corpus_batch_size,
        hotpotqa_dir=args.hotpotqa_dir,
        limit_corpus=None,
        rebuild=False,
    )
    paths = baseline_cache_paths(dev_args)
    if spec.kind == "bf16":
        encoder = ProbeDualEncoder(dev_args, args.device)
        query_final, query_l10, query_meta = ensure_bf16_query_embeddings(
            dev_args,
            encoder,
            query_ids,
            query_texts,
            paths,
        )
    elif spec.kind == "int8":
        if spec.checkpoint_dir is None:
            raise ValueError("INT8 source requires checkpoint_dir")
        encoder = ProbeQATDualEncoder(dev_args, args.device)
        query_final, query_l10, query_meta = ensure_bf16_query_embeddings(
            dev_args,
            encoder,
            query_ids,
            query_texts,
            paths,
        )
    else:
        raise ValueError(f"Unknown source kind: {spec.kind}")

    return EmbeddingBundle(
        corpus_ids=np.memmap(corpus_paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(count,)),
        corpus_final=np.memmap(corpus_paths["corpus_final"], dtype=np.float16, mode="r", shape=(count, dim)),
        corpus_l10=np.memmap(corpus_paths["corpus_l10"], dtype=np.float16, mode="r", shape=(count, dim)),
        query_ids=[str(item) for item in query_meta["query_ids"]],
        query_final=query_final,
        query_l10=query_l10,
    )


def candidate_cache_path(args: argparse.Namespace, source: str, split: str) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args.output_dir / f"{source}_{split}_top{args.candidate_k}_candidates.npz"


@torch.inference_mode()
def compute_dual_candidates(
    bundle: EmbeddingBundle,
    args: argparse.Namespace,
    source_name: str,
    split: str,
) -> dict[str, np.ndarray]:
    cache_path = candidate_cache_path(args, source_name, split)
    if cache_path.exists() and not args.rebuild_candidates:
        print(f"Loaded candidate cache: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    q_final = torch.from_numpy(np.asarray(bundle.query_final)).to(args.device, dtype=torch.float16)
    q_l10 = torch.from_numpy(np.asarray(bundle.query_l10)).to(args.device, dtype=torch.float16)
    qn = q_final.shape[0]
    cn = bundle.corpus_final.shape[0]
    k = min(args.candidate_k, cn)

    final_idx_out = np.empty((qn, k), dtype=np.int64)
    l10_idx_out = np.empty((qn, k), dtype=np.int64)
    final_score_out = np.empty((qn, k), dtype=np.float16)
    l10_score_out = np.empty((qn, k), dtype=np.float16)
    final_mean = np.empty(qn, dtype=np.float32)
    final_std = np.empty(qn, dtype=np.float32)
    l10_mean = np.empty(qn, dtype=np.float32)
    l10_std = np.empty(qn, dtype=np.float32)

    started = time.perf_counter()
    for q_start in range(0, qn, args.search_query_chunk_size):
        q_end = min(q_start + args.search_query_chunk_size, qn)
        qf = q_final[q_start:q_end]
        ql = q_l10[q_start:q_end]
        rows = q_end - q_start
        best_f_scores = torch.full((rows, k), -float("inf"), device=args.device, dtype=torch.float16)
        best_f_idx = torch.full((rows, k), -1, device=args.device, dtype=torch.long)
        best_l_scores = torch.full((rows, k), -float("inf"), device=args.device, dtype=torch.float16)
        best_l_idx = torch.full((rows, k), -1, device=args.device, dtype=torch.long)
        sum_f = torch.zeros(rows, device=args.device, dtype=torch.float32)
        sumsq_f = torch.zeros(rows, device=args.device, dtype=torch.float32)
        sum_l = torch.zeros(rows, device=args.device, dtype=torch.float32)
        sumsq_l = torch.zeros(rows, device=args.device, dtype=torch.float32)

        for c_start in range(0, cn, args.search_corpus_chunk_size):
            c_end = min(c_start + args.search_corpus_chunk_size, cn)
            cf_np = np.asarray(bundle.corpus_final[c_start:c_end]).copy()
            cl_np = np.asarray(bundle.corpus_l10[c_start:c_end]).copy()
            cf = torch.from_numpy(cf_np).to(args.device, dtype=torch.float16)
            cl = torch.from_numpy(cl_np).to(args.device, dtype=torch.float16)

            sf = qf @ cf.T
            sl = ql @ cl.T
            sum_f += sf.float().sum(dim=1)
            sumsq_f += (sf.float() ** 2).sum(dim=1)
            sum_l += sl.float().sum(dim=1)
            sumsq_l += (sl.float() ** 2).sum(dim=1)

            ck = min(k, sf.shape[1])
            chunk_f_scores, chunk_f_idx = torch.topk(sf, k=ck, dim=1)
            chunk_l_scores, chunk_l_idx = torch.topk(sl, k=ck, dim=1)
            chunk_f_idx += c_start
            chunk_l_idx += c_start

            merged_scores = torch.cat([best_f_scores, chunk_f_scores], dim=1)
            merged_idx = torch.cat([best_f_idx, chunk_f_idx], dim=1)
            best_f_scores, selected = torch.topk(merged_scores, k=k, dim=1)
            best_f_idx = torch.gather(merged_idx, 1, selected)

            merged_scores = torch.cat([best_l_scores, chunk_l_scores], dim=1)
            merged_idx = torch.cat([best_l_idx, chunk_l_idx], dim=1)
            best_l_scores, selected = torch.topk(merged_scores, k=k, dim=1)
            best_l_idx = torch.gather(merged_idx, 1, selected)

        mean_f = sum_f / cn
        var_f = torch.clamp(sumsq_f / cn - mean_f**2, min=1e-12)
        mean_l = sum_l / cn
        var_l = torch.clamp(sumsq_l / cn - mean_l**2, min=1e-12)

        final_idx_out[q_start:q_end] = best_f_idx.cpu().numpy()
        final_score_out[q_start:q_end] = best_f_scores.cpu().numpy().astype(np.float16)
        l10_idx_out[q_start:q_end] = best_l_idx.cpu().numpy()
        l10_score_out[q_start:q_end] = best_l_scores.cpu().numpy().astype(np.float16)
        final_mean[q_start:q_end] = mean_f.cpu().numpy()
        final_std[q_start:q_end] = torch.sqrt(var_f).cpu().numpy()
        l10_mean[q_start:q_end] = mean_l.cpu().numpy()
        l10_std[q_start:q_end] = torch.sqrt(var_l).cpu().numpy()

        done = q_end
        elapsed = max(time.perf_counter() - started, 1e-9)
        print(f"{source_name}/{split}: candidates {done}/{qn} ({done / elapsed:.2f} q/s)")

    payload = {
        "final_idx": final_idx_out,
        "final_score": final_score_out,
        "l10_idx": l10_idx_out,
        "l10_score": l10_score_out,
        "final_mean": final_mean,
        "final_std": final_std,
        "l10_mean": l10_mean,
        "l10_std": l10_std,
    }
    np.savez(cache_path, **payload)
    print(f"Saved candidate cache: {cache_path}")
    return payload


def make_rank_map(indices: np.ndarray, candidate_k: int) -> dict[int, int]:
    return {int(idx): rank for rank, idx in enumerate(indices[:candidate_k], start=1)}


def metric_for_query(qid: str, ranked_doc_ids: list[int], qrels: dict[str, set[int]]) -> dict[str, float]:
    relevant = qrels.get(qid)
    if not relevant:
        return {"NDCG@10": 0.0, "NDCG@100": 0.0, "Recall@10": 0.0, "Recall@100": 0.0, "MRR": 0.0}
    relevances = [1 if int(doc_id) in relevant else 0 for doc_id in ranked_doc_ids]
    ideal = [1] * len(relevant)
    rr = 0.0
    for rank, rel in enumerate(relevances, start=1):
        if rel:
            rr = 1.0 / rank
            break
    return {
        "NDCG@10": dcg(relevances, 10) / max(dcg(ideal, 10), 1e-12),
        "NDCG@100": dcg(relevances, 100) / max(dcg(ideal, 100), 1e-12),
        "Recall@10": sum(relevances[:10]) / len(relevant),
        "Recall@100": sum(relevances[:100]) / len(relevant),
        "MRR": rr,
    }


def aggregate(per_query: list[dict[str, float]]) -> dict[str, float]:
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {key: float(np.mean([row[key] for row in per_query])) for key in keys} | {"queries": float(len(per_query))}


def rank_single(
    top_idx: np.ndarray,
    corpus_ids: np.ndarray,
) -> list[int]:
    return [int(corpus_ids[int(pos)]) for pos in top_idx[:100]]


def rank_fusion_for_query(
    qi: int,
    candidates: dict[str, np.ndarray],
    corpus_ids: np.ndarray,
    alpha: float,
    method: str,
    top_n: int = 100,
    rrf_k: int = 60,
) -> list[int]:
    final_idx = candidates["final_idx"][qi]
    l10_idx = candidates["l10_idx"][qi]
    final_score = candidates["final_score"][qi].astype(np.float32)
    l10_score = candidates["l10_score"][qi].astype(np.float32)
    union = np.unique(np.concatenate([final_idx, l10_idx])).astype(np.int64)

    final_score_map = {int(idx): float(score) for idx, score in zip(final_idx, final_score)}
    l10_score_map = {int(idx): float(score) for idx, score in zip(l10_idx, l10_score)}
    final_rank_map = make_rank_map(final_idx, len(final_idx))
    l10_rank_map = make_rank_map(l10_idx, len(l10_idx))
    missing_rank = len(final_idx) + 1

    fused: list[tuple[float, int]] = []
    for idx in union:
        pos = int(idx)
        fs = final_score_map.get(pos, -np.inf)
        ls = l10_score_map.get(pos, -np.inf)
        fr = final_rank_map.get(pos, missing_rank)
        lr = l10_rank_map.get(pos, missing_rank)
        if method == "zscore":
            if not np.isfinite(fs):
                fs = candidates["final_score"][qi, -1].astype(np.float32)
            if not np.isfinite(ls):
                ls = candidates["l10_score"][qi, -1].astype(np.float32)
            fz = (float(fs) - float(candidates["final_mean"][qi])) / max(float(candidates["final_std"][qi]), 1e-6)
            lz = (float(ls) - float(candidates["l10_mean"][qi])) / max(float(candidates["l10_std"][qi]), 1e-6)
            score = alpha * lz + (1.0 - alpha) * fz
        elif method == "no_norm":
            if not np.isfinite(fs):
                fs = candidates["final_score"][qi, -1].astype(np.float32)
            if not np.isfinite(ls):
                ls = candidates["l10_score"][qi, -1].astype(np.float32)
            score = alpha * float(ls) + (1.0 - alpha) * float(fs)
        elif method == "rank":
            # Higher is better. Missing candidates receive rank candidate_k + 1.
            score = -(alpha * lr + (1.0 - alpha) * fr)
        elif method == "rrf":
            score = 1.0 / (rrf_k + fr) + 1.0 / (rrf_k + lr)
        else:
            raise ValueError(f"Unknown fusion method: {method}")
        fused.append((score, pos))
    fused.sort(key=lambda item: item[0], reverse=True)
    return [int(corpus_ids[pos]) for _, pos in fused[:top_n]]


def evaluate_single(
    query_ids: list[str],
    candidates: dict[str, np.ndarray],
    corpus_ids: np.ndarray,
    qrels: dict[str, set[int]],
    exit_name: str,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    key = "final_idx" if exit_name == "final" else "l10_idx"
    per_query: list[dict[str, float]] = []
    for qi, qid in enumerate(query_ids):
        ranked = rank_single(candidates[key][qi], corpus_ids)
        per_query.append(metric_for_query(qid, ranked, qrels))
    return aggregate(per_query), per_query


def evaluate_fusion(
    query_ids: list[str],
    candidates: dict[str, np.ndarray],
    corpus_ids: np.ndarray,
    qrels: dict[str, set[int]],
    alpha: float,
    method: str,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    per_query: list[dict[str, float]] = []
    for qi, qid in enumerate(query_ids):
        ranked = rank_fusion_for_query(qi, candidates, corpus_ids, alpha, method)
        per_query.append(metric_for_query(qid, ranked, qrels))
    return aggregate(per_query), per_query


def paired_t_pvalue(diff: np.ndarray) -> float | None:
    if diff.size < 2:
        return None
    try:
        from scipy import stats  # type: ignore

        return float(stats.ttest_rel(diff, np.zeros_like(diff)).pvalue)
    except Exception:
        # Normal approximation fallback; good enough for a diagnostic report.
        mean = float(diff.mean())
        std = float(diff.std(ddof=1))
        if std <= 0:
            return 0.0 if mean != 0 else 1.0
        z = mean / (std / math.sqrt(diff.size))
        return float(math.erfc(abs(z) / math.sqrt(2.0)))


def bootstrap_ci(diff: np.ndarray, seed: int, rounds: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    means = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        sample = rng.choice(diff, size=n, replace=True)
        means[i] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def significance(
    fusion_per_query: list[dict[str, float]],
    baseline_per_query: list[dict[str, float]],
    seed: int,
) -> dict[str, float | None]:
    f = np.asarray([row["NDCG@10"] for row in fusion_per_query], dtype=np.float64)
    b = np.asarray([row["NDCG@10"] for row in baseline_per_query], dtype=np.float64)
    diff = f - b
    lo, hi = bootstrap_ci(diff, seed)
    return {
        "mean_delta_ndcg10": float(diff.mean()),
        "paired_t_pvalue": paired_t_pvalue(diff),
        "bootstrap_ci95_low": lo,
        "bootstrap_ci95_high": hi,
    }


def alpha_grid(values: str) -> list[float]:
    return [float(item) for item in values.split(",") if item.strip()]


def select_alpha(
    query_ids: list[str],
    candidates: dict[str, np.ndarray],
    corpus_ids: np.ndarray,
    qrels: dict[str, set[int]],
    alphas: list[float],
    method: str,
) -> tuple[float, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    best_alpha = alphas[0]
    best_score = -float("inf")
    for alpha in alphas:
        metrics, _ = evaluate_fusion(query_ids, candidates, corpus_ids, qrels, alpha, method)
        row = {"alpha": alpha, **metrics}
        rows.append(row)
        score = float(metrics["NDCG@10"])
        if score > best_score:
            best_score = score
            best_alpha = alpha
    return best_alpha, rows


def write_report(payload: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# Step 7 Hybrid Scoring Report")
    lines.append("")
    lines.append(f"Date: {payload['date']}")
    lines.append("")
    lines.append("## Leak Check")
    lines.append("")
    lines.append(payload["leak_check"])
    lines.append("")
    lines.append("## Main Test Results")
    lines.append("")
    lines.append("| Config | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | MRR | Alpha |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in payload["main_results"]:
        m = row["metrics"]
        alpha = "" if row.get("alpha") is None else f"{row['alpha']:.2f}"
        lines.append(
            f"| `{row['config']}` | {m['NDCG@10']:.6f} | {m['NDCG@100']:.6f} | "
            f"{m['Recall@10']:.6f} | {m['Recall@100']:.6f} | {m['MRR']:.6f} | {alpha} |"
        )
    lines.append("")
    lines.append("## Fusion Significance Vs L12 Alone")
    lines.append("")
    lines.append("| Fusion | Baseline | Δ NDCG@10 | paired p | bootstrap 95% CI |")
    lines.append("|---|---|---:|---:|---|")
    for row in payload["significance"]:
        sig = row["significance"]
        p = sig["paired_t_pvalue"]
        p_text = "" if p is None else f"{p:.6g}"
        lines.append(
            f"| `{row['fusion']}` | `{row['baseline']}` | {sig['mean_delta_ndcg10']:.6f} | "
            f"{p_text} | [{sig['bootstrap_ci95_low']:.6f}, {sig['bootstrap_ci95_high']:.6f}] |"
        )
    lines.append("")
    lines.append("## Dev Alpha Curves")
    lines.append("")
    for curve in payload["alpha_curves"]:
        lines.append(f"### `{curve['config']}` ({curve['method']})")
        lines.append("")
        lines.append("| Alpha | Dev NDCG@10 | Dev NDCG@100 | Dev Recall@100 |")
        lines.append("|---:|---:|---:|---:|")
        for row in curve["rows"]:
            lines.append(
                f"| {row['alpha']:.2f} | {row['NDCG@10']:.6f} | "
                f"{row['NDCG@100']:.6f} | {row['Recall@100']:.6f} |"
            )
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    for note in payload["notes"]:
        lines.append(f"- {note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "hybrid_scoring_results")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dev-split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--dev-size", type=int, default=1000)
    parser.add_argument("--test-split", choices=("dev", "test"), default="test")
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--candidate-k", type=int, default=1000)
    parser.add_argument("--alpha-grid", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--query-batch-size", type=int, default=512)
    parser.add_argument("--corpus-batch-size", type=int, default=512)
    parser.add_argument("--search-query-chunk-size", type=int, default=64)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=100000)
    parser.add_argument("--rebuild-candidates", action="store_true")
    parser.add_argument("--skip-int8", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {args.device}")
    if args.device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    leak_check = (
        "`probe_L10_vcr_uni/parser_para.json` lists MS MARCO allsrc + NQ hard negatives as training data; "
        "HotpotQA train is not listed. Therefore alpha tuning uses HotpotQA train with fixed seed."
    )
    alphas = alpha_grid(args.alpha_grid)
    test_qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.test_split}.tsv")
    dev_qids, _, dev_qrels_all = choose_dev_queries(args.hotpotqa_dir, args.dev_split, args.dev_size, args.seed)
    dev_qrels = {qid: dev_qrels_all[qid] for qid in dev_qids}

    specs = [
        SourceSpec("bf16", BF16_PREFIX, "bf16"),
    ]
    if not args.skip_int8:
        specs.append(SourceSpec("int8_top3_1000", INT8_TOP3_PREFIX, "int8", INT8_TOP3_CKPT, "2,8,9"))

    bundles: dict[tuple[str, str], EmbeddingBundle] = {}
    candidates: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for spec in specs:
        print(f"Loading source {spec.name}")
        bundles[(spec.name, "dev")] = ensure_dev_bundle(args, spec)
        bundles[(spec.name, "test")] = load_test_bundle(args.cache_dir, spec)
        for split in ("dev", "test"):
            candidates[(spec.name, split)] = compute_dual_candidates(
                bundles[(spec.name, split)],
                args,
                spec.name,
                split,
            )

    main_results: list[dict[str, Any]] = []
    significance_rows: list[dict[str, Any]] = []
    alpha_curves: list[dict[str, Any]] = []
    per_query_dir = args.output_dir / "per_query"
    per_query_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        test_bundle = bundles[(spec.name, "test")]
        test_cand = candidates[(spec.name, "test")]
        dev_bundle = bundles[(spec.name, "dev")]
        dev_cand = candidates[(spec.name, "dev")]

        final_metrics, final_pq = evaluate_single(test_bundle.query_ids, test_cand, test_bundle.corpus_ids, test_qrels, "final")
        l10_metrics, l10_pq = evaluate_single(test_bundle.query_ids, test_cand, test_bundle.corpus_ids, test_qrels, "l10")
        main_results.append({"config": f"{spec.name}_L12_only", "metrics": final_metrics, "alpha": None})
        main_results.append({"config": f"{spec.name}_L10_only", "metrics": l10_metrics, "alpha": None})

        best_alpha, rows = select_alpha(dev_bundle.query_ids, dev_cand, dev_bundle.corpus_ids, dev_qrels, alphas, "zscore")
        alpha_curves.append({"config": f"{spec.name}_fusion", "method": "zscore", "rows": rows})
        fusion_metrics, fusion_pq = evaluate_fusion(
            test_bundle.query_ids,
            test_cand,
            test_bundle.corpus_ids,
            test_qrels,
            best_alpha,
            "zscore",
        )
        main_results.append({"config": f"{spec.name}_fusion_zscore", "metrics": fusion_metrics, "alpha": best_alpha})
        significance_rows.append(
            {
                "fusion": f"{spec.name}_fusion_zscore",
                "baseline": f"{spec.name}_L12_only",
                "significance": significance(fusion_pq, final_pq, args.seed),
            }
        )

        np.savez(
            per_query_dir / f"{spec.name}_test_per_query_ndcg10.npz",
            query_ids=np.asarray(test_bundle.query_ids),
            final=np.asarray([row["NDCG@10"] for row in final_pq], dtype=np.float32),
            l10=np.asarray([row["NDCG@10"] for row in l10_pq], dtype=np.float32),
            fusion=np.asarray([row["NDCG@10"] for row in fusion_pq], dtype=np.float32),
        )

        if spec.name == "bf16":
            for method in ("no_norm", "rank"):
                best_alpha_ab, rows_ab = select_alpha(
                    dev_bundle.query_ids,
                    dev_cand,
                    dev_bundle.corpus_ids,
                    dev_qrels,
                    alphas,
                    method,
                )
                alpha_curves.append({"config": f"bf16_fusion_{method}", "method": method, "rows": rows_ab})
                metrics_ab, pq_ab = evaluate_fusion(
                    test_bundle.query_ids,
                    test_cand,
                    test_bundle.corpus_ids,
                    test_qrels,
                    best_alpha_ab,
                    method,
                )
                main_results.append({"config": f"bf16_fusion_{method}", "metrics": metrics_ab, "alpha": best_alpha_ab})
                significance_rows.append(
                    {
                        "fusion": f"bf16_fusion_{method}",
                        "baseline": "bf16_L12_only",
                        "significance": significance(pq_ab, final_pq, args.seed),
                    }
                )
            metrics_rrf, pq_rrf = evaluate_fusion(
                test_bundle.query_ids,
                test_cand,
                test_bundle.corpus_ids,
                test_qrels,
                0.5,
                "rrf",
            )
            main_results.append({"config": "bf16_fusion_RRF", "metrics": metrics_rrf, "alpha": None})
            significance_rows.append(
                {
                    "fusion": "bf16_fusion_RRF",
                    "baseline": "bf16_L12_only",
                    "significance": significance(pq_rrf, final_pq, args.seed),
                }
            )

    payload = {
        "date": "2026-05-01",
        "args": {key: str(value) for key, value in vars(args).items() if key != "device"},
        "leak_check": leak_check,
        "main_results": main_results,
        "significance": significance_rows,
        "alpha_curves": alpha_curves,
        "notes": [
            "Fusion uses per-query z-score normalization over full corpus score distribution.",
            "Fusion is evaluated on the union of L10 top-K and L12 top-K candidates; K is reported in args.",
            "Alpha is selected only on the fixed HotpotQA train dev split and then applied once to HotpotQA test.",
            "No training or checkpoint modification is performed by this script.",
        ],
    }
    json_path = args.output_dir / "step7_hybrid_scoring_results.json"
    md_path = ROOT / "step7_hybrid_scoring_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, md_path)
    print(f"Saved JSON: {json_path}")
    print(f"Saved report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
