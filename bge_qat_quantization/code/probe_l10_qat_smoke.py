"""QAT smoke/pilot runner for probe_L10_vcr_uni.

This script is intentionally a sanity/pilot runner, not the final formal
training script. It checks whether a candidate skip set can train without
numerical issues while preserving final/L10 alignment to the BF16 teacher.
"""
from __future__ import annotations

import argparse
import json
import math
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
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from qat_bge_base_en_v15 import build_training_dataset, collate_pairs  # noqa: E402
from qat_bge_v6 import TRTQATLinear, check_fake_quant_health, disable_observer, enable_fake_quant, enable_observer, make_trt_qconfig  # noqa: E402
from eval_probe_l10_dual_baseline import load_probe_head  # noqa: E402


DEFAULT_MODEL_DIR = ROOT / "probe_L10_vcr_uni"
DEFAULT_OUTPUT_ROOT = ROOT / "train_res" / "probe_l10_qat_smoke"
DEFAULT_TRAIN_JSONL = ROOT / "data" / "msmarco_ce_train_v4.jsonl"
DEFAULT_MSMARCO_JSONL = ROOT / "data" / "msmarco_ce_query_bucket_cache_allsrc.jsonl"
DEFAULT_NQ_DIR = ROOT / "data" / "nq_hard_negatives" / "train"
DEFAULT_HOLDOUT_JSONL = ROOT / "data" / "v4_mini_g7_holdout.jsonl"


def parse_skip_layers(value: str) -> set[int]:
    value = value.strip()
    if not value:
        return set()
    return {int(item.strip()) for item in value.split(",") if item.strip()}


def extract_layer_idx(name: str) -> int | None:
    match = re.search(r"layer\.(\d+)", name)
    return int(match.group(1)) if match else None


def replace_linear_with_skip(module: nn.Module, skip_layers: set[int], prefix: str = "") -> list[str]:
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
            layer_idx = extract_layer_idx(full_name)
            if layer_idx in skip_layers:
                continue
            setattr(module, name, TRTQATLinear.from_float(child, qconfig))
            replaced.append(full_name)
            continue
        replaced.extend(replace_linear_with_skip(child, skip_layers, full_name))
    return replaced


def build_autocast(args: argparse.Namespace, device: torch.device) -> Any:
    if device.type != "cuda" or args.precision == "fp32":
        from contextlib import nullcontext

        return nullcontext()
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def encode_dual_torch(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    l10_head: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    autocast_ctx: Any,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=args.max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with autocast_ctx:
        output = model(**encoded, output_hidden_states=True, return_dict=True)
        final_emb = output.hidden_states[args.final_hidden_index][:, 0]
        l10_emb = l10_head(output.hidden_states[args.l10_hidden_index][:, 0])
    if normalize:
        final_emb = F.normalize(final_emb.float(), p=2, dim=-1)
        l10_emb = F.normalize(l10_emb.float(), p=2, dim=-1)
    return final_emb, l10_emb


def infonce_loss(query_emb: torch.Tensor, doc_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    labels = torch.arange(query_emb.shape[0], device=query_emb.device)
    logits = query_emb @ doc_emb.T / temperature
    return F.cross_entropy(logits.float(), labels)


def embedding_distill_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(student_emb, teacher_emb.detach(), dim=-1).mean()


def similarity_distill_loss(student_q: torch.Tensor, student_d: torch.Tensor, teacher_q: torch.Tensor, teacher_d: torch.Tensor, tau: float) -> torch.Tensor:
    sim_student = student_q @ student_d.T
    sim_teacher = teacher_q.detach() @ teacher_d.detach().T
    log_p_student = F.log_softmax(sim_student / tau, dim=-1)
    p_teacher = F.softmax(sim_teacher / tau, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (tau**2)


def train_step(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    l10_head: nn.Module,
    batch: dict[str, list[str]],
    args: argparse.Namespace,
    device: torch.device,
    autocast_ctx: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    queries = [args.query_prefix + text for text in batch["queries"]]
    docs = batch["positives"] + batch["negatives"]

    q_final_s, q_l10_s = encode_dual_torch(student, tokenizer, queries, l10_head, args, device, autocast_ctx)
    d_final_s, d_l10_s = encode_dual_torch(student, tokenizer, docs, l10_head, args, device, autocast_ctx)
    with torch.no_grad():
        q_final_t, q_l10_t = encode_dual_torch(teacher, tokenizer, queries, l10_head, args, device, autocast_ctx)
        d_final_t, d_l10_t = encode_dual_torch(teacher, tokenizer, docs, l10_head, args, device, autocast_ctx)

    loss_nce_final = infonce_loss(q_final_s, d_final_s, args.temperature)
    loss_emb_final = 0.5 * (
        embedding_distill_loss(q_final_s, q_final_t)
        + embedding_distill_loss(d_final_s, d_final_t)
    )
    loss_sim_final = similarity_distill_loss(q_final_s, d_final_s, q_final_t, d_final_t, args.temperature)

    loss_emb_l10 = 0.5 * (
        embedding_distill_loss(q_l10_s, q_l10_t)
        + embedding_distill_loss(d_l10_s, d_l10_t)
    )
    loss_sim_l10 = similarity_distill_loss(q_l10_s, d_l10_s, q_l10_t, d_l10_t, args.temperature)
    loss_nce_l10 = infonce_loss(q_l10_s, d_l10_s, args.temperature)

    loss = (
        args.lambda_nce_final * loss_nce_final
        + args.lambda_emb_final * loss_emb_final
        + args.lambda_sim_final * loss_sim_final
        + args.lambda_emb_l10 * loss_emb_l10
        + args.lambda_sim_l10 * loss_sim_l10
        + args.lambda_nce_l10 * loss_nce_l10
    )
    return loss, {
        "loss": float(loss.detach().item()),
        "nce_final": float(loss_nce_final.detach().item()),
        "emb_final": float(loss_emb_final.detach().item()),
        "sim_final": float(loss_sim_final.detach().item()),
        "nce_l10": float(loss_nce_l10.detach().item()),
        "emb_l10": float(loss_emb_l10.detach().item()),
        "sim_l10": float(loss_sim_l10.detach().item()),
    }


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


def load_holdout_pairs(path: Path, limit: int) -> tuple[list[str], list[str]]:
    queries: list[str] = []
    docs: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries.append(str(row["text"]))
            docs.append(str(row["positive"]))
            if len(queries) >= limit:
                break
    return queries, docs


@torch.inference_mode()
def evaluate_smoke(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    l10_head: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    student.eval()
    autocast_ctx = build_autocast(args, device)
    queries_raw, docs = load_holdout_pairs(args.holdout_jsonl, args.eval_examples)
    queries = [args.query_prefix + text for text in queries_raw]
    q_final_s, q_l10_s = encode_dual_torch(student, tokenizer, queries, l10_head, args, device, autocast_ctx)
    d_final_s, d_l10_s = encode_dual_torch(student, tokenizer, docs, l10_head, args, device, autocast_ctx)
    q_final_t, q_l10_t = encode_dual_torch(teacher, tokenizer, queries, l10_head, args, device, autocast_ctx)
    d_final_t, d_l10_t = encode_dual_torch(teacher, tokenizer, docs, l10_head, args, device, autocast_ctx)

    final_cos = 0.5 * (
        F.cosine_similarity(q_final_s, q_final_t, dim=-1).mean()
        + F.cosine_similarity(d_final_s, d_final_t, dim=-1).mean()
    )
    l10_cos = 0.5 * (
        F.cosine_similarity(q_l10_s, q_l10_t, dim=-1).mean()
        + F.cosine_similarity(d_l10_s, d_l10_t, dim=-1).mean()
    )

    final_sim_s = (q_final_s @ d_final_s.T).float().cpu().numpy()
    final_sim_t = (q_final_t @ d_final_t.T).float().cpu().numpy()
    l10_sim_s = (q_l10_s @ d_l10_s.T).float().cpu().numpy()
    l10_sim_t = (q_l10_t @ d_l10_t.T).float().cpu().numpy()
    student.train()
    return {
        "final_cosine": float(final_cos.item()),
        "l10_cosine": float(l10_cos.item()),
        "final_spearman": spearman_flat(final_sim_t, final_sim_s),
        "l10_spearman": spearman_flat(l10_sim_t, l10_sim_s),
    }


def fake_quant_scale_summary(model: nn.Module) -> dict[str, float | int]:
    scales: list[torch.Tensor] = []
    zero_or_bad = 0
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            scale = getattr(module, "scale", None)
            if scale is None:
                continue
            scale_cpu = scale.detach().float().flatten().cpu()
            scales.append(scale_cpu)
            if torch.isnan(scale_cpu).any() or torch.isinf(scale_cpu).any() or (scale_cpu <= 0).any():
                zero_or_bad += 1
    if not scales:
        return {"fake_quant_modules_with_scale": 0, "bad_scale_modules": 0}
    joined = torch.cat(scales)
    return {
        "fake_quant_modules_with_scale": len(scales),
        "bad_scale_modules": zero_or_bad,
        "scale_min": float(joined.min().item()),
        "scale_p50": float(joined.median().item()),
        "scale_max": float(joined.max().item()),
    }


def build_dataloader(args: argparse.Namespace) -> DataLoader:
    args.train_jsonl = None
    args.use_msmarco = True
    args.use_nq = True
    args.msmarco_jsonl = args.msmarco_jsonl
    args.nq_dir = args.nq_dir
    args.limit_msmarco = args.limit_msmarco
    args.nq_max_samples = args.nq_max_samples
    args.limit_examples = None
    dataset, batch_sampler, _ = build_training_dataset(args)
    if batch_sampler is None:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_pairs,
        )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting-name", required=True)
    parser.add_argument("--skip-layers", default="")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--msmarco-jsonl", type=Path, default=DEFAULT_MSMARCO_JSONL)
    parser.add_argument("--nq-dir", type=Path, default=DEFAULT_NQ_DIR)
    parser.add_argument("--holdout-jsonl", type=Path, default=DEFAULT_HOLDOUT_JSONL)
    parser.add_argument("--limit-msmarco", type=int, default=20000)
    parser.add_argument("--nq-max-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--homogeneous-batches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hard-prob", type=float, default=0.8)
    parser.add_argument("--medium-prob", type=float, default=0.2)
    parser.add_argument("--easy-prob", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--observer-freeze-step", type=int, default=50)
    parser.add_argument("--base-lr", type=float, default=5e-7)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--lambda-nce-final", type=float, default=0.5)
    parser.add_argument("--lambda-emb-final", type=float, default=2.5)
    parser.add_argument("--lambda-sim-final", type=float, default=1.0)
    parser.add_argument("--lambda-nce-l10", type=float, default=0.0)
    parser.add_argument("--lambda-emb-l10", type=float, default=2.5)
    parser.add_argument("--lambda-sim-l10", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--query-prefix", default="Represent this sentence for searching relevant passages: ")
    parser.add_argument("--final-hidden-index", type=int, default=12)
    parser.add_argument("--l10-hidden-index", type=int, default=10)
    parser.add_argument("--l10-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head_L10.pt")
    parser.add_argument("--eval-examples", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--gate-mode", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    skip_layers = parse_skip_layers(args.skip_layers)
    output_dir = args.output_root / args.setting_name
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Setting: {args.setting_name}; skip_layers={sorted(skip_layers)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    dataloader = build_dataloader(args)

    student = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only).to(device)
    replaced = replace_linear_with_skip(student, skip_layers)
    if hasattr(student, "embeddings"):
        for param in student.embeddings.parameters():
            param.requires_grad_(False)
    teacher = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    l10_head = load_probe_head(args.l10_probe_head, student.config.hidden_size, device).eval()
    for param in l10_head.parameters():
        param.requires_grad_(False)

    trainable_params = [param for param in student.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.base_lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )
    student.train()
    enable_fake_quant(student)
    enable_observer(student)
    autocast_ctx = build_autocast(args, device)

    logs: list[dict[str, float]] = []
    eval_history: list[dict[str, Any]] = []
    grad_bad = False
    loss_bad = False
    started = time.perf_counter()
    total_steps = 0
    first_loss = None
    for epoch in range(100):
        for batch in dataloader:
            if total_steps >= args.max_steps:
                break
            loss, log = train_step(student, teacher, tokenizer, l10_head, batch, args, device, autocast_ctx)
            if not torch.isfinite(loss):
                loss_bad = True
                print(f"Non-finite loss at step {total_steps + 1}: {loss}")
                break
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                grad_bad = True
                print(f"Non-finite grad norm at step {total_steps + 1}: {grad_norm}")
                break
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total_steps += 1
            log["step"] = float(total_steps)
            log["lr"] = float(scheduler.get_last_lr()[0])
            log["grad_norm"] = float(grad_norm.item())
            logs.append(log)
            if first_loss is None:
                first_loss = log["loss"]

            if total_steps == args.observer_freeze_step:
                print(f"\n>>> Freezing observer at step {total_steps} <<<\n")
                disable_observer(student)
                check_fake_quant_health(student)

            if total_steps % args.log_every == 0:
                obs = "OFF" if total_steps >= args.observer_freeze_step else "ON"
                print(
                    f"step={total_steps:>4d} loss={log['loss']:.4f} nceF={log['nce_final']:.4f} "
                    f"embF={log['emb_final']:.4f} simF={log['sim_final']:.4f} "
                    f"nceL10={log['nce_l10']:.4f} embL10={log['emb_l10']:.4f} simL10={log['sim_l10']:.4f} "
                    f"grad={log['grad_norm']:.3f} obs={obs}"
                )
            if args.eval_every > 0 and total_steps % args.eval_every == 0:
                eval_at_step = evaluate_smoke(student, teacher, tokenizer, l10_head, args, device)
                eval_history.append({"step": total_steps, **eval_at_step})
                print(
                    f"eval@{total_steps}: final_cos={eval_at_step['final_cosine']:.4f} "
                    f"l10_cos={eval_at_step['l10_cosine']:.4f} "
                    f"final_spear={eval_at_step['final_spearman']:.4f} "
                    f"l10_spear={eval_at_step['l10_spearman']:.4f}"
                )
                student.train()
        if total_steps >= args.max_steps or loss_bad or grad_bad:
            break

    if total_steps < args.observer_freeze_step:
        disable_observer(student)
    scale_summary = fake_quant_scale_summary(student)
    check_fake_quant_health(student)
    eval_metrics = evaluate_smoke(student, teacher, tokenizer, l10_head, args, device)

    first_window = logs[: min(20, len(logs))]
    last_window = logs[-min(20, len(logs)) :] if logs else []
    first20_loss = float(np.mean([item["loss"] for item in first_window])) if first_window else math.inf
    last20_loss = float(np.mean([item["loss"] for item in last_window])) if last_window else math.inf
    loss_not_exploded = bool(last20_loss < first20_loss * 1.5)
    if args.gate_mode == "pilot":
        gates = {
            "completed_max_steps": total_steps >= args.max_steps,
            "no_nan_inf_loss": not loss_bad,
            "no_nan_inf_grad": not grad_bad,
            "no_bad_fake_quant_scale": int(scale_summary.get("bad_scale_modules", 0)) == 0,
            "loss_not_exploded_last20_lt_first20_x1_5": loss_not_exploded,
            "final_cosine_ge_0_980": eval_metrics["final_cosine"] >= 0.980,
            "l10_cosine_ge_0_970": eval_metrics["l10_cosine"] >= 0.970,
            "final_spearman_ge_0_85": eval_metrics["final_spearman"] >= 0.85,
            "l10_spearman_ge_0_85": eval_metrics["l10_spearman"] >= 0.85,
        }
    else:
        gates = {
            "completed_max_steps": total_steps >= args.max_steps,
            "no_nan_inf_loss": not loss_bad,
            "no_nan_inf_grad": not grad_bad,
            "no_bad_fake_quant_scale": int(scale_summary.get("bad_scale_modules", 0)) == 0,
            "loss_not_exploded_last20_lt_first20_x1_5": loss_not_exploded,
            "final_cosine_ge_0_95": eval_metrics["final_cosine"] >= 0.95,
            "l10_cosine_ge_0_92": eval_metrics["l10_cosine"] >= 0.92,
            "final_spearman_ge_0_85": eval_metrics["final_spearman"] >= 0.85,
            "l10_spearman_ge_0_85": eval_metrics["l10_spearman"] >= 0.85,
        }
    passed = all(gates.values())

    payload = {
        "setting_name": args.setting_name,
        "skip_layers": sorted(skip_layers),
        "skip_semantics": "layers in skip_layers are kept as original nn.Linear modules without fake-quant wrappers",
        "model_dir": str(args.model_dir),
        "l10_probe_head": str(args.l10_probe_head),
        "l10_head_frozen": True,
        "teacher": "frozen BF16 copy of the same checkpoint; outputs are detached",
        "loss": {
            "formula": (
                f"{args.lambda_nce_final}*nce_final + {args.lambda_emb_final}*emb_final "
                f"+ {args.lambda_sim_final}*sim_final + {args.lambda_emb_l10}*emb_l10 "
                f"+ {args.lambda_sim_l10}*sim_l10 + {args.lambda_nce_l10}*nce_l10"
            ),
            "loss_nce_l10_weight": args.lambda_nce_l10,
        },
        "replaced_linear_modules": len(replaced),
        "replaced_linear_module_names": replaced,
        "steps_completed": total_steps,
        "elapsed_seconds": time.perf_counter() - started,
        "first20_loss": first20_loss,
        "last20_loss": last20_loss,
        "eval": eval_metrics,
        "eval_history": eval_history,
        "scale_summary": scale_summary,
        "gate_mode": args.gate_mode,
        "gates": gates,
        "passed": passed,
        "logs": logs,
    }
    metrics_path = output_dir / "smoke_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.save_checkpoint:
        checkpoint_dir = output_dir / f"checkpoint_{args.max_steps}"
        student.save_pretrained(checkpoint_dir, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint_dir)
    print(json.dumps({k: payload[k] for k in ("setting_name", "skip_layers", "steps_completed", "eval", "gates", "passed")}, indent=2))
    print(f"Saved smoke metrics: {metrics_path}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
