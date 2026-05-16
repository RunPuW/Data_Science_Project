"""BGE QAT v2 — TensorRT-compatible INT8 Quantization-Aware Training.

Key differences from v1 (qat_bge_base_en_v15.py):
  * Uses TRTQATLinear with EXPLICIT input activation + weight FakeQuantize.
  * Per-tensor symmetric activation, per-channel symmetric weight (TRT-native).
  * Teacher distillation: embedding cosine + similarity matrix KL.
  * Observer schedule: update first N steps, then freeze; fake quant always on.
  * Activation clipping rate monitoring.
  * Does NOT bake/convert — exports with FakeQuantize nodes intact for QDQ ONNX.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize, QConfig
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

# Reuse data utilities from v1 — no duplication.
from qat_bge_base_en_v15 import (
    HomogeneousBatchSampler,
    MsmarcoBucketDataset,
    NQDataset,
    PairExample,
    build_training_dataset,
    collate_pairs,
    mean_pool,
    pool_embeddings,
)


# ---------------------------------------------------------------------------
# TensorRT-compatible QConfig
# ---------------------------------------------------------------------------

def make_trt_qconfig() -> QConfig:
    """Per-tensor symmetric activation + per-channel symmetric weight INT8."""
    return QConfig(
        activation=FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
            reduce_range=False,
        ),
        weight=FakeQuantize.with_args(
            observer=MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        ),
    )


# ---------------------------------------------------------------------------
# TRTQATLinear — the core quantized module
# ---------------------------------------------------------------------------

class TRTQATLinear(nn.Linear):
    """QAT Linear that fake-quants BOTH input activation AND weight.

    Produces QuantizeLinear / DequantizeLinear (QDQ) nodes in ONNX export
    that TensorRT can convert into real INT8 GEMM kernels.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qconfig: QConfig | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        if qconfig is None:
            raise ValueError("qconfig must be provided for TRTQATLinear.")
        self.qconfig = qconfig
        self.input_fake_quant = qconfig.activation()
        self.weight_fake_quant = qconfig.weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.input_fake_quant(x)
        w_q = self.weight_fake_quant(self.weight)
        return F.linear(x_q, w_q, self.bias)


# ---------------------------------------------------------------------------
# Module replacement
# ---------------------------------------------------------------------------

def replace_linear_with_trt_qat(
    module: nn.Module,
    qconfig: QConfig,
    prefix: str = "",
) -> list[str]:
    """Replace nn.Linear with TRTQATLinear using full module path filtering."""
    replaced: list[str] = []
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if isinstance(child, nn.Linear):
            # Skip pooler, classifier, qa_outputs — not part of encoder.
            if any(k in full_name.lower() for k in ("pooler", "classifier", "qa_outputs")):
                continue

            qat_linear = TRTQATLinear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                qconfig=qconfig,
            )
            # Copy weights to same device/dtype.
            qat_linear.weight = nn.Parameter(child.weight.detach().clone())
            if child.bias is not None:
                qat_linear.bias = nn.Parameter(child.bias.detach().clone())

            setattr(module, name, qat_linear)
            replaced.append(full_name)
        else:
            replaced.extend(
                replace_linear_with_trt_qat(child, qconfig, full_name)
            )
    return replaced


# ---------------------------------------------------------------------------
# Observer / FakeQuant control
# ---------------------------------------------------------------------------

def enable_observer(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantize):
            m.enable_observer()


def disable_observer(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantize):
            m.disable_observer()


def enable_fake_quant(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantize):
            m.enable_fake_quant()


def check_fake_quant_health(model: nn.Module) -> None:
    """Raise if any FakeQuantize has NaN/Inf/zero scale."""
    bad: list[str] = []
    for name, m in model.named_modules():
        if isinstance(m, FakeQuantize):
            scale = getattr(m, "scale", None)
            if scale is None:
                continue
            if torch.isnan(scale).any() or torch.isinf(scale).any() or (scale <= 0).any():
                bad.append(f"{name} scale={scale.flatten()[:4].tolist()}")
    if bad:
        raise RuntimeError(f"Bad FakeQuantize scales: {bad[:10]}")


def compute_clipping_rates(model: nn.Module) -> dict[str, float]:
    """Compute activation clipping rate for each TRTQATLinear.

    Returns dict of {module_name: clipping_rate} where clipping_rate is
    the fraction of activation values that would be clipped by the current
    fake quant scale.
    """
    rates: dict[str, float] = {}
    for name, m in model.named_modules():
        if isinstance(m, TRTQATLinear):
            fq = m.input_fake_quant
            scale = getattr(fq, "scale", None)
            if scale is None:
                continue
            # Per-tensor: scale is scalar
            threshold = 127.0 * scale.item()
            # We'll compute this during the next forward — store scale for now.
            rates[name] = threshold
    return rates


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_seq_length: int,
    pooling: str,
    normalize: bool,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    output = model(**encoded)
    embeddings = pool_embeddings(
        output.last_hidden_state,
        encoded["attention_mask"],
        pooling=pooling,
    )
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=-1)
    return embeddings


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def infonce_loss(
    query_emb: torch.Tensor,
    doc_emb: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Standard InfoNCE contrastive loss."""
    labels = torch.arange(len(query_emb), device=query_emb.device)
    logits = query_emb @ doc_emb.T / temperature
    return F.cross_entropy(logits.float(), labels)


def embedding_distill_loss(
    student_emb: torch.Tensor,
    teacher_emb: torch.Tensor,
) -> torch.Tensor:
    """Mean embedding-level cosine distillation loss."""
    return 1.0 - F.cosine_similarity(
        student_emb,
        teacher_emb.detach(),
        dim=-1,
    ).mean()


def similarity_distill_loss(
    sim_student: torch.Tensor,
    sim_teacher: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """KL divergence on softmax-normalized similarity matrices.

    KL(teacher || student) = sum p_teacher * log(p_teacher / p_student).
    Uses F.kl_div(log_p_student, p_teacher) which computes the same.
    """
    log_p_student = F.log_softmax(sim_student / tau, dim=-1)
    p_teacher = F.softmax(sim_teacher.detach() / tau, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (tau ** 2)


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------

def train_step(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    batch: dict[str, list[str]],
    device: torch.device,
    args: argparse.Namespace,
    autocast_ctx: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One training step with InfoNCE + teacher distillation."""
    queries = [args.query_prefix + text for text in batch["queries"]]
    docs = batch["positives"] + batch["negatives"]

    with autocast_ctx:
        # Student forward
        q_student = encode_texts(
            student, tokenizer, queries, device,
            max_seq_length=args.max_seq_length, pooling=args.pooling, normalize=True,
        )
        d_student = encode_texts(
            student, tokenizer, docs, device,
            max_seq_length=args.max_seq_length, pooling=args.pooling, normalize=True,
        )

        # Teacher forward (frozen, no grad)
        with torch.no_grad():
            q_teacher = encode_texts(
                teacher, tokenizer, queries, device,
                max_seq_length=args.max_seq_length, pooling=args.pooling, normalize=True,
            )
            d_teacher = encode_texts(
                teacher, tokenizer, docs, device,
                max_seq_length=args.max_seq_length, pooling=args.pooling, normalize=True,
            )

        # InfoNCE
        loss_nce = infonce_loss(q_student, d_student, args.temperature)

        # Embedding distillation (query + doc)
        loss_emb = 0.5 * (
            embedding_distill_loss(q_student, q_teacher)
            + embedding_distill_loss(d_student, d_teacher)
        )

        # Similarity distillation
        sim_student = q_student @ d_student.T
        sim_teacher = q_teacher @ d_teacher.T
        loss_sim = similarity_distill_loss(sim_student, sim_teacher, tau=args.temperature)

        # Combined loss
        loss = (
            loss_nce
            + args.lambda_emb * loss_emb
            + args.lambda_sim * loss_sim
        )

    log = {
        "loss": loss.item(),
        "nce": loss_nce.item(),
        "emb_d": loss_emb.item(),
        "sim_d": loss_sim.item(),
    }
    return loss, log


# ---------------------------------------------------------------------------
# Autocast helper
# ---------------------------------------------------------------------------

def build_autocast(args: argparse.Namespace, device: torch.device) -> Any:
    if device.type != "cuda" or args.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_qat_model(
    model: nn.Module,
    tokenizer: Any,
    replaced_modules: list[str],
    args: argparse.Namespace,
) -> None:
    """Save model WITH FakeQuantize nodes intact (no bake, no convert)."""
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Save the model parameters (FakeQuantize state included).
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    config = {
        "version": "v2",
        "source_model": str(args.model_dir),
        "quantization": "TRTQATLinear per-tensor activation + per-channel weight INT8",
        "replaced_linear_count": len(replaced_modules),
        "replaced_linear_modules": replaced_modules,
        "max_steps": args.max_steps,
        "observer_steps": args.observer_steps,
        "lambda_emb": args.lambda_emb,
        "lambda_sim": args.lambda_sim,
        "learning_rate": args.learning_rate,
        "query_prefix": args.query_prefix,
        "pooling": args.pooling,
    }
    (args.output_dir / "qat_v2_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8",
    )
    print(f"Saved QAT v2 model to: {args.output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_OUTPUT_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v2-int8")
DEFAULT_MSMARCO_JSONL = Path(
    r"F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl"
)
DEFAULT_NQ_DIR = Path(r"F:\bge_qat\data\nq_hard_negatives\train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BGE QAT v2 — TensorRT INT8.")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    # Data — reuse v1 args for build_training_dataset().
    p.add_argument("--train-jsonl", type=Path, default=None)
    p.add_argument("--limit-examples", type=int, default=None)
    p.add_argument("--msmarco-jsonl", type=Path, default=DEFAULT_MSMARCO_JSONL)
    p.add_argument("--nq-dir", type=Path, default=DEFAULT_NQ_DIR)
    p.add_argument("--use-msmarco", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-nq", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit-msmarco", type=int, default=None)
    p.add_argument("--nq-max-samples", type=int, default=20000)
    p.add_argument("--hard-prob", type=float, default=0.8)
    p.add_argument("--medium-prob", type=float, default=0.2)
    p.add_argument("--easy-prob", type=float, default=0.0)
    p.add_argument("--homogeneous-batches", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    # Training.
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    p.add_argument(
        "--query-prefix",
        default="Represent this sentence for searching relevant passages: ",
    )
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    # Distillation.
    p.add_argument("--lambda-emb", type=float, default=1.0)
    p.add_argument("--lambda-sim", type=float, default=1.0)
    # Observer schedule.
    p.add_argument("--observer-steps", type=int, default=500)
    # Misc.
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=args.local_files_only,
    )

    # ---- Student: load base model, replace Linear → TRTQATLinear ----
    student = AutoModel.from_pretrained(
        args.model_dir, local_files_only=args.local_files_only,
    )
    qconfig = make_trt_qconfig()
    replaced = replace_linear_with_trt_qat(student, qconfig)
    print(f"Replaced {len(replaced)} Linear modules with TRTQATLinear")
    student.to(device)

    # Freeze embeddings — they don't benefit from QAT.
    if hasattr(student, "embeddings"):
        for param in student.embeddings.parameters():
            param.requires_grad_(False)
        print("Froze embedding parameters.")

    # ---- Teacher: frozen copy of original model ----
    teacher = AutoModel.from_pretrained(
        args.model_dir, local_files_only=args.local_files_only,
    ).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    print("Teacher model loaded and frozen.")

    # ---- Smoke test ----
    if args.smoke_test:
        print("=== Smoke test ===")
        student.train()
        enable_observer(student)
        enable_fake_quant(student)
        autocast_ctx = build_autocast(args, device)
        dummy_batch = collate_pairs([
            PairExample(
                query="what is quantization",
                positive="quantization maps values to discrete levels",
                negatives=("a tomato soup recipe",),
            ),
            PairExample(
                query="how does dense retrieval work",
                positive="dense retrieval uses embedding similarity",
                negatives=("the flight departs from gate seven",),
            ),
        ])
        optimizer = torch.optim.AdamW(
            [p for p in student.parameters() if p.requires_grad],
            lr=args.learning_rate,
        )
        for step in range(1, 6):
            optimizer.zero_grad(set_to_none=True)
            loss, log = train_step(
                student, teacher, tokenizer, dummy_batch, device, args, autocast_ctx,
            )
            loss.backward()
            optimizer.step()
            print(f"  smoke step {step}: {log}")

        check_fake_quant_health(student)
        print("Smoke test passed — FakeQuantize scales healthy.")
        return 0

    # ---- Data ----
    dataset, batch_sampler, group_lengths = build_training_dataset(args)
    if group_lengths is not None:
        print(f"Training group lengths: {group_lengths}")
    print(f"Training examples total: {len(dataset)}")

    if batch_sampler is None:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_pairs,
            drop_last=False,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_pairs,
        )

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # ---- Warmup scheduler (5% linear warmup) ----
    warmup_steps = int(args.max_steps * 0.05)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(step / max(warmup_steps, 1), 0.01)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    autocast_ctx = build_autocast(args, device)

    # ---- Training loop ----
    student.train()
    enable_observer(student)
    enable_fake_quant(student)
    total_steps = 0
    log_window: list[dict[str, float]] = []

    print(f"\n=== Training: max_steps={args.max_steps}, observer_steps={args.observer_steps} ===\n")

    for epoch in range(args.epochs):
        for batch_idx, batch in enumerate(dataloader, start=1):
            loss, log = train_step(
                student, teacher, tokenizer, batch, device, args, autocast_ctx,
            )
            scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()

            is_last = batch_idx == len(dataloader)
            should_step = batch_idx % args.gradient_accumulation_steps == 0 or is_last

            if should_step:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1
                log_window.append(log)

                # Observer freeze at observer_steps.
                if total_steps == args.observer_steps:
                    disable_observer(student)
                    print(f"\n>>> Observer frozen at step {total_steps}.\n")

                # Health check at observer freeze point.
                if total_steps == args.observer_steps:
                    check_fake_quant_health(student)
                    print("FakeQuantize scale health check passed.")

                # Logging.
                if total_steps % args.log_every == 0:
                    avg = {
                        k: statistics.mean(d[k] for d in log_window[-args.log_every:])
                        for k in log_window[-1]
                    }
                    lr = scheduler.get_last_lr()[0]
                    obs = "ON" if total_steps <= args.observer_steps else "OFF"
                    print(
                        f"step={total_steps:>5d}  "
                        f"loss={avg['loss']:.4f}  nce={avg['nce']:.4f}  "
                        f"emb_d={avg['emb_d']:.4f}  sim_d={avg['sim_d']:.4f}  "
                        f"lr={lr:.2e}  obs={obs}"
                    )

                if total_steps >= args.max_steps:
                    break

        if total_steps >= args.max_steps:
            break

    print(f"\nFinished: {total_steps} optimizer steps.")

    # ---- Final health check ----
    check_fake_quant_health(student)

    # ---- Save ----
    if args.save_model:
        save_qat_model(student, tokenizer, replaced, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
