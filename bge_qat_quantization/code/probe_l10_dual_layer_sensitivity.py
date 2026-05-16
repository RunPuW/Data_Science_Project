"""Dual-output layer sensitivity scan for probe_L10_vcr_uni.

Each experiment fake-quantizes exactly one transformer layer with the same
TRT-compatible QDQ fake-quant style used by v6, then compares both final/L12
and L10 exits against the BF16 baseline.

The scan is for skip-set selection only. It is not a formal HotpotQA quality
result because it uses a sampled candidate corpus with injected positives.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_hotpotqa import DEFAULT_QUERY_PREFIX, compute_metrics, iter_corpus, load_queries, read_qrels  # noqa: E402
from eval_probe_l10_dual_baseline import load_probe_head  # noqa: E402
from qat_bge_v6 import TRTQATLinear, check_fake_quant_health, disable_observer, enable_fake_quant, make_trt_qconfig  # noqa: E402


DEFAULT_MODEL_DIR = ROOT / "probe_L10_vcr_uni"
DEFAULT_HOTPOTQA_DIR = ROOT / "hotpotqa"
DEFAULT_OUTPUT_DIR = ROOT / "eval_cache" / "probe_l10_sensitivity"


def extract_layer_idx(name: str) -> int | None:
    match = re.search(r"layer\.(\d+)", name)
    return int(match.group(1)) if match else None


def replace_linear_for_layers(module: nn.Module, target_layers: set[int], prefix: str = "") -> list[str]:
    qconfig = make_trt_qconfig()
    replaced: list[str] = []
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        lower = full_name.lower()
        if isinstance(child, TRTQATLinear):
            replaced.append(full_name)
            continue
        if isinstance(child, nn.Linear):
            if any(key in lower for key in ("pooler", "classifier", "qa_outputs")):
                continue
            if extract_layer_idx(full_name) in target_layers:
                setattr(module, name, TRTQATLinear.from_float(child, qconfig))
                replaced.append(full_name)
            continue
        replaced.extend(replace_linear_for_layers(child, target_layers, full_name))
    return replaced


def build_autocast(precision: str, device: torch.device) -> Any:
    if device.type != "cuda" or precision == "fp32":
        from contextlib import nullcontext

        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def encode_dual(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    final_head: nn.Module | None,
    l10_head: nn.Module | None,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    final_chunks: list[np.ndarray] = []
    l10_chunks: list[np.ndarray] = []
    autocast_ctx = build_autocast(args.precision, device)
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start : start + args.batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=args.max_seq_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with autocast_ctx:
            output = model(**encoded, output_hidden_states=True, return_dict=True)
            final_emb = output.hidden_states[args.final_hidden_index][:, 0]
            l10_emb = output.hidden_states[args.l10_hidden_index][:, 0]
            if final_head is not None:
                final_emb = final_head(final_emb)
            if l10_head is not None:
                l10_emb = l10_head(l10_emb)
        final_emb = F.normalize(final_emb.float(), p=2, dim=-1)
        l10_emb = F.normalize(l10_emb.float(), p=2, dim=-1)
        final_chunks.append(final_emb.cpu().numpy().astype(np.float32))
        l10_chunks.append(l10_emb.cpu().numpy().astype(np.float32))
    return np.concatenate(final_chunks, axis=0), np.concatenate(l10_chunks, axis=0)


@torch.inference_mode()
def calibrate(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model.eval()
    autocast_ctx = build_autocast(args.precision, device)
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start : start + args.batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=args.max_seq_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with autocast_ctx:
            model(**encoded)


def load_sample(args: argparse.Namespace) -> tuple[list[str], list[str], list[int], dict[str, set[int]], list[str]]:
    rng = random.Random(args.seed)
    qrels_all = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels_all, args.sample_queries)

    positive_ids: set[int] = set()
    for qid in query_ids:
        rel = sorted(qrels_all[qid])
        if rel:
            positive_ids.add(rel[0])

    target_total_docs = max(args.sample_docs, len(positive_ids))
    doc_text_by_id: dict[int, str] = {}
    random_docs: list[int] = []
    stride = max(args.random_doc_stride, 1)
    for row_idx, (doc_id, text) in enumerate(iter_corpus(args.hotpotqa_dir / "corpus.jsonl", None)):
        if doc_id in positive_ids:
            doc_text_by_id[doc_id] = text
        if row_idx % stride == 0 and doc_id not in positive_ids and doc_id not in doc_text_by_id:
            random_docs.append(doc_id)
            doc_text_by_id[doc_id] = text
        if positive_ids.issubset(doc_text_by_id.keys()) and len(doc_text_by_id) >= target_total_docs:
            break

    if not positive_ids.issubset(doc_text_by_id.keys()):
        missing = sorted(positive_ids - set(doc_text_by_id))
        raise RuntimeError(f"Failed to collect positive docs: {missing[:10]} total_missing={len(missing)}")

    positive_list = sorted(positive_ids)
    negative_pool = [doc_id for doc_id in random_docs if doc_id not in positive_ids]
    rng.shuffle(negative_pool)
    doc_ids = positive_list + negative_pool[: max(0, target_total_docs - len(positive_list))]
    doc_texts = [doc_text_by_id[doc_id] for doc_id in doc_ids]

    qrels_sample: dict[str, set[int]] = {
        qid: set(qrels_all[qid]).intersection(doc_ids)
        for qid in query_ids
    }
    query_texts = [args.query_prefix + text for text in query_texts]
    return query_ids, query_texts, doc_ids, qrels_sample, doc_texts


def rankdata_no_ties(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(order.shape[0], dtype=np.float64)
    ranks[order] = np.arange(order.shape[0], dtype=np.float64)
    return ranks


def spearman_flat(a: np.ndarray, b: np.ndarray) -> float:
    ar = rankdata_no_ties(a.reshape(-1))
    br = rankdata_no_ties(b.reshape(-1))
    ar -= ar.mean()
    br -= br.mean()
    denom = np.sqrt(np.sum(ar * ar) * np.sum(br * br))
    if denom <= 0:
        return 0.0
    return float(np.sum(ar * br) / denom)


def topk_overlap(sim_a: np.ndarray, sim_b: np.ndarray, k: int) -> float:
    k = min(k, sim_a.shape[1], sim_b.shape[1])
    idx_a = np.argpartition(-sim_a, kth=k - 1, axis=1)[:, :k]
    idx_b = np.argpartition(-sim_b, kth=k - 1, axis=1)[:, :k]
    overlaps: list[float] = []
    for row_a, row_b in zip(idx_a, idx_b):
        overlaps.append(len(set(row_a.tolist()).intersection(row_b.tolist())) / k)
    return float(np.mean(overlaps))


def candidate_metrics(
    sim: np.ndarray,
    query_ids: list[str],
    doc_ids: list[int],
    qrels_sample: dict[str, set[int]],
    top_k: int,
) -> dict[str, float]:
    k = min(top_k, sim.shape[1])
    top_idx = np.argsort(-sim, axis=1)[:, :k]
    doc_id_array = np.asarray(doc_ids, dtype=np.uint64)
    top_doc_ids = doc_id_array[top_idx]
    return compute_metrics(query_ids, top_doc_ids, qrels_sample)


def mean_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.sum(a * b, axis=1)))


def evaluate_outputs(
    q_final_ref: np.ndarray,
    d_final_ref: np.ndarray,
    q_l10_ref: np.ndarray,
    d_l10_ref: np.ndarray,
    q_final: np.ndarray,
    d_final: np.ndarray,
    q_l10: np.ndarray,
    d_l10: np.ndarray,
    query_ids: list[str],
    doc_ids: list[int],
    qrels_sample: dict[str, set[int]],
    args: argparse.Namespace,
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sim_final_ref = q_final_ref @ d_final_ref.T
    sim_l10_ref = q_l10_ref @ d_l10_ref.T
    sim_final = q_final @ d_final.T
    sim_l10 = q_l10 @ d_l10.T

    metrics_final = candidate_metrics(sim_final, query_ids, doc_ids, qrels_sample, args.top_k)
    metrics_l10 = candidate_metrics(sim_l10, query_ids, doc_ids, qrels_sample, args.top_k)
    result = {
        "final": {
            "mean_cosine_queries": mean_cosine(q_final, q_final_ref),
            "mean_cosine_docs": mean_cosine(d_final, d_final_ref),
            "spearman_to_bf16": spearman_flat(sim_final_ref, sim_final),
            "topk_overlap_to_bf16": topk_overlap(sim_final_ref, sim_final, args.overlap_k),
            "candidate_metrics": metrics_final,
        },
        "l10": {
            "mean_cosine_queries": mean_cosine(q_l10, q_l10_ref),
            "mean_cosine_docs": mean_cosine(d_l10, d_l10_ref),
            "spearman_to_bf16": spearman_flat(sim_l10_ref, sim_l10),
            "topk_overlap_to_bf16": topk_overlap(sim_l10_ref, sim_l10, args.overlap_k),
            "candidate_metrics": metrics_l10,
        },
    }

    if baseline_metrics is not None:
        final_base = max(float(baseline_metrics["final"]["candidate_metrics"]["NDCG@10"]), 1e-12)
        l10_base = max(float(baseline_metrics["l10"]["candidate_metrics"]["NDCG@10"]), 1e-12)
        final_after = float(metrics_final["NDCG@10"])
        l10_after = float(metrics_l10["NDCG@10"])
        final_rel_drop = max(0.0, (final_base - final_after) / final_base)
        l10_rel_drop = max(0.0, (l10_base - l10_after) / l10_base)
        final_spearman_drop = max(0.0, (1.0 - float(result["final"]["spearman_to_bf16"])) / 1.0)
        l10_spearman_drop = max(0.0, (1.0 - float(result["l10"]["spearman_to_bf16"])) / 1.0)
        normalized_ranking_drop = 0.5 * final_spearman_drop + 0.5 * l10_spearman_drop
        risk = 0.5 * final_rel_drop + 0.5 * l10_rel_drop + normalized_ranking_drop
        result["risk"] = {
            "final_relative_drop": final_rel_drop,
            "l10_relative_drop": l10_rel_drop,
            "final_spearman_drop": final_spearman_drop,
            "l10_spearman_drop": l10_spearman_drop,
            "normalized_ranking_drop": normalized_ranking_drop,
            "risk_score": risk,
            "formula": "0.5*final_relative_drop + 0.5*l10_relative_drop + normalized_ranking_drop",
        }
    return result


def load_model_and_heads(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, Any, nn.Module | None, nn.Module | None]:
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    final_head = None
    l10_head = None
    if args.final_head_mode == "probe":
        final_head = load_probe_head(args.final_probe_head, model.config.hidden_size, device)
    if args.l10_head_mode == "probe":
        l10_head = load_probe_head(args.l10_probe_head, model.config.hidden_size, device)
    return model, tokenizer, final_head, l10_head


def parse_layers(value: str, num_layers: int) -> list[int]:
    if value.lower() == "all":
        return list(range(num_layers))
    layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    for layer in layers:
        if layer < 0 or layer >= num_layers:
            raise ValueError(f"Invalid layer {layer}; expected 0..{num_layers - 1}")
    return layers


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(payload["layers"], key=lambda item: item["risk"]["risk_score"], reverse=True)
    lines = [
        "# probe_L10_vcr_uni Dual-Output Layer Sensitivity",
        "",
        "This is a sampled sensitivity scan for skip-set selection, not formal HotpotQA quality.",
        "",
        "## Configuration",
        "",
        f"- sample_queries: `{payload['config']['sample_queries']}`",
        f"- sample_docs: `{payload['config']['actual_sample_docs']}`",
        f"- max_seq_length: `{payload['config']['max_seq_length']}`",
        f"- final_head_mode: `{payload['config']['final_head_mode']}`",
        f"- l10_head_mode: `{payload['config']['l10_head_mode']}`",
        "",
        "Risk formula:",
        "",
        "```text",
        "risk(layer) = 0.5*final_relative_drop + 0.5*l10_relative_drop + normalized_ranking_drop",
        "normalized_ranking_drop = 0.5*(1-final_spearman) + 0.5*(1-l10_spearman)",
        "```",
        "",
        "## BF16 Candidate Baseline",
        "",
        "| Exit | Candidate NDCG@10 | Candidate NDCG@100 | Spearman before |",
        "|---|---:|---:|---:|",
        (
            f"| final | {payload['baseline']['final']['candidate_metrics']['NDCG@10']:.6f} | "
            f"{payload['baseline']['final']['candidate_metrics']['NDCG@100']:.6f} | 1.000000 |"
        ),
        (
            f"| L10 | {payload['baseline']['l10']['candidate_metrics']['NDCG@10']:.6f} | "
            f"{payload['baseline']['l10']['candidate_metrics']['NDCG@100']:.6f} | 1.000000 |"
        ),
        "",
        "## Layer Risk Ranking",
        "",
        "| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop | Final cos q/doc | L10 cos q/doc | Final Spearman | L10 Spearman |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, item in enumerate(rows, start=1):
        risk = item["risk"]
        final = item["final"]
        l10 = item["l10"]
        lines.append(
            f"| {rank} | {item['layer']} | {risk['risk_score']:.6f} | "
            f"{risk['final_relative_drop']:.6f} | {risk['l10_relative_drop']:.6f} | "
            f"{risk['normalized_ranking_drop']:.6f} | "
            f"{final['mean_cosine_queries']:.5f}/{final['mean_cosine_docs']:.5f} | "
            f"{l10['mean_cosine_queries']:.5f}/{l10['mean_cosine_docs']:.5f} | "
            f"{final['spearman_to_bf16']:.6f} | {l10['spearman_to_bf16']:.6f} |"
        )

    top3 = [item["layer"] for item in rows[:3]]
    top4 = [item["layer"] for item in rows[:4]]
    lines += [
        "",
        "## Candidate Skip Sets",
        "",
        f"- probe_top3: `{top3}`",
        f"- probe_top4: `{top4}`",
        "- v6_reference: `[2, 8, 9]`",
        "- near_l10_a: `[7, 8, 9]`",
        "- near_l10_b: `[8, 9, 10]`",
        "- random3 control should be fixed by seed in the QAT pilot, not chosen from this ranking.",
        "",
        "Layer indices are zero-based transformer layer indices.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    query_ids, query_texts, doc_ids, qrels_sample, doc_texts = load_sample(args)
    print(f"Sample loaded: queries={len(query_ids)}, docs={len(doc_ids)}")

    base_model, tokenizer, final_head, l10_head = load_model_and_heads(args, device)
    num_layers = base_model.config.num_hidden_layers
    layers = parse_layers(args.layers, num_layers)
    print(f"Scanning layers: {layers}")

    started = time.perf_counter()
    q_final_ref, q_l10_ref = encode_dual(base_model, tokenizer, query_texts, final_head, l10_head, args, device)
    d_final_ref, d_l10_ref = encode_dual(base_model, tokenizer, doc_texts, final_head, l10_head, args, device)
    baseline = evaluate_outputs(
        q_final_ref,
        d_final_ref,
        q_l10_ref,
        d_l10_ref,
        q_final_ref,
        d_final_ref,
        q_l10_ref,
        d_l10_ref,
        query_ids,
        doc_ids,
        qrels_sample,
        args,
        baseline_metrics=None,
    )

    layer_results: list[dict[str, Any]] = []
    calibration_texts = query_texts + doc_texts
    for layer in layers:
        print(f"\n=== Layer {layer} fake-quant sensitivity ===")
        model, tokenizer_q, final_head_q, l10_head_q = load_model_and_heads(args, device)
        replaced = replace_linear_for_layers(model, {layer})
        print(f"Replaced {len(replaced)} Linear modules in layer {layer}")
        if not replaced:
            raise RuntimeError(f"No Linear modules replaced for layer {layer}")
        enable_fake_quant(model)
        calibrate(model, tokenizer_q, calibration_texts, args, device)
        disable_observer(model)
        check_fake_quant_health(model)
        q_final, q_l10 = encode_dual(model, tokenizer_q, query_texts, final_head_q, l10_head_q, args, device)
        d_final, d_l10 = encode_dual(model, tokenizer_q, doc_texts, final_head_q, l10_head_q, args, device)
        result = evaluate_outputs(
            q_final_ref,
            d_final_ref,
            q_l10_ref,
            d_l10_ref,
            q_final,
            d_final,
            q_l10,
            d_l10,
            query_ids,
            doc_ids,
            qrels_sample,
            args,
            baseline_metrics=baseline,
        )
        result["layer"] = layer
        result["replaced_modules"] = replaced
        layer_results.append(result)
        print(
            f"Layer {layer}: risk={result['risk']['risk_score']:.6f}, "
            f"final_rel_drop={result['risk']['final_relative_drop']:.6f}, "
            f"l10_rel_drop={result['risk']['l10_relative_drop']:.6f}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "config": {
            "model_dir": str(args.model_dir),
            "sample_queries": len(query_ids),
            "sample_docs_requested": args.sample_docs,
            "actual_sample_docs": len(doc_ids),
            "max_seq_length": args.max_seq_length,
            "precision": args.precision,
            "final_hidden_index": args.final_hidden_index,
            "l10_hidden_index": args.l10_hidden_index,
            "final_head_mode": args.final_head_mode,
            "l10_head_mode": args.l10_head_mode,
            "qrels_split": args.qrels_split,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "baseline": baseline,
        "layers": layer_results,
    }
    json_path = args.output_dir / f"{args.output_prefix}.json"
    md_path = args.output_dir / f"{args.output_prefix}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(md_path, payload)
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default="probe_l10_dual_layer_sensitivity")
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--sample-queries", type=int, default=128)
    parser.add_argument("--sample-docs", type=int, default=1024)
    parser.add_argument("--random-doc-stride", type=int, default=997)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--overlap-k", type=int, default=10)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--final-hidden-index", type=int, default=12)
    parser.add_argument("--l10-hidden-index", type=int, default=10)
    parser.add_argument("--final-head-mode", choices=("probe", "none"), default="none")
    parser.add_argument("--l10-head-mode", choices=("probe", "none"), default="probe")
    parser.add_argument("--final-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head.pt")
    parser.add_argument("--l10-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head_L10.pt")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
