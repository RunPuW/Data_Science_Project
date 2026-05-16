"""BGE QAT v3: SmoothQuant + fine-to-coarse QAT curriculum + MRL.

This script intentionally does not bake quantized weights back to BF16.
The final phase keeps torch FakeQuantize modules alive so ONNX export can
produce QDQ nodes for TensorRT INT8.

Approved v3 constraints implemented here:
  * SmoothQuant only for Q/K/V projections and intermediate.dense.
  * No explicit scale nodes are inserted for non-LayerNorm-preceded layers.
  * MRL loss starts in phase 2, not phase 1.
  * One V3QATLinear module switches phase internally; optimizer state is kept.
  * Three phase learning rates: 1e-6 -> 7e-7 -> 5e-7.
  * Smoke test is defined as 50 steps per phase.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import statistics
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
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

from qat_bge_base_en_v15 import (
    PairExample,
    build_training_dataset,
    collate_pairs,
    fake_quant_activation_per_token_group,
    fake_quant_weight_block,
    pool_embeddings,
)


DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_OUTPUT_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-int8")
DEFAULT_MSMARCO_JSONL = Path(
    r"F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl"
)
DEFAULT_NQ_DIR = Path(r"F:\bge_qat\data\nq_hard_negatives\train")

SMOOTHQUANT_ELIGIBLE_SUFFIXES = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
)


def make_trt_qconfig() -> QConfig:
    """TensorRT-compatible QAT config: activation per-tensor, weight per-channel."""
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


class V3QATLinear(nn.Linear):
    """Linear layer with internal fine-to-coarse QAT phase switching.

    phase 1: v1-style act group=128, weight block=128.
    phase 2: transition act group=64, weight block=64.
    phase 3: TensorRT-compatible QDQ FakeQuantize.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qconfig: QConfig | None = None,
        phase1_act_group: int = 128,
        phase1_weight_block: int = 128,
        phase2_act_group: int = 64,
        phase2_weight_block: int = 64,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        if qconfig is None:
            raise ValueError("qconfig is required.")
        self.qconfig = qconfig
        self.phase = 1
        self.phase1_act_group = phase1_act_group
        self.phase1_weight_block = phase1_weight_block
        self.phase2_act_group = phase2_act_group
        self.phase2_weight_block = phase2_weight_block
        self.input_fake_quant = qconfig.activation()
        self.weight_fake_quant = qconfig.weight()

    @classmethod
    def from_float(cls, module: nn.Linear, qconfig: QConfig) -> "V3QATLinear":
        qat = cls(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            qconfig=qconfig,
        )
        qat.weight = nn.Parameter(module.weight.detach().clone())
        if module.bias is not None:
            qat.bias = nn.Parameter(module.bias.detach().clone())
        qat.to(device=module.weight.device)
        return qat

    def set_phase(self, phase: int) -> None:
        if phase not in (1, 2, 3):
            raise ValueError(f"Invalid v3 QAT phase: {phase}")
        self.phase = phase

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.phase == 1:
            x_q = fake_quant_activation_per_token_group(
                x,
                bits=8,
                group_size=self.phase1_act_group,
            )
            w_q = fake_quant_weight_block(
                self.weight,
                bits=8,
                block_size=self.phase1_weight_block,
            )
            return F.linear(x_q, w_q, self.bias)

        if self.phase == 2:
            x_q = fake_quant_activation_per_token_group(
                x,
                bits=8,
                group_size=self.phase2_act_group,
            )
            w_q = fake_quant_weight_block(
                self.weight,
                bits=8,
                block_size=self.phase2_weight_block,
            )
            return F.linear(x_q, w_q, self.bias)

        x_q = self.input_fake_quant(x)
        w_q = self.weight_fake_quant(self.weight)
        return F.linear(x_q, w_q, self.bias)


def replace_linear_with_v3_qat(
    module: nn.Module,
    qconfig: QConfig,
    prefix: str = "",
) -> list[str]:
    replaced: list[str] = []
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        lower = full_name.lower()

        if isinstance(child, V3QATLinear):
            replaced.append(full_name)
            continue

        if isinstance(child, nn.Linear):
            if any(k in lower for k in ("pooler", "classifier", "qa_outputs")):
                continue
            setattr(module, name, V3QATLinear.from_float(child, qconfig))
            replaced.append(full_name)
            continue

        replaced.extend(replace_linear_with_v3_qat(child, qconfig, full_name))
    return replaced


def set_qat_phase(model: nn.Module, phase: int) -> None:
    for module in model.modules():
        if isinstance(module, V3QATLinear):
            module.set_phase(phase)


def enable_observer(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.enable_observer()


def disable_observer(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.disable_observer()


def enable_fake_quant(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.enable_fake_quant()


def check_fake_quant_health(model: nn.Module) -> None:
    bad: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantize):
            scale = getattr(module, "scale", None)
            if scale is None:
                continue
            if torch.isnan(scale).any() or torch.isinf(scale).any() or (scale <= 0).any():
                bad.append(f"{name}: {scale.flatten()[:8].tolist()}")
    if bad:
        raise RuntimeError(f"Bad FakeQuantize scales: {bad[:10]}")


def named_modules_dict(model: nn.Module) -> dict[str, nn.Module]:
    return dict(model.named_modules())


def is_smoothquant_eligible(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in SMOOTHQUANT_ELIGIBLE_SUFFIXES)


def parse_encoder_layer(name: str) -> int | None:
    match = re.search(r"encoder\.layer\.(\d+)\.", name)
    if match is None:
        return None
    return int(match.group(1))


def preceding_layernorm_for_group(group_name: str) -> str | None:
    if group_name == "encoder.layer.0.attention.self.qkv":
        return "embeddings.LayerNorm"
    match = re.match(r"encoder\.layer\.(\d+)\.attention\.self\.qkv", group_name)
    if match:
        layer = int(match.group(1))
        if layer == 0:
            return "embeddings.LayerNorm"
        return f"encoder.layer.{layer - 1}.output.LayerNorm"
    match = re.match(r"encoder\.layer\.(\d+)\.intermediate\.dense", group_name)
    if match:
        return f"encoder.layer.{int(match.group(1))}.attention.output.LayerNorm"
    return None


def smoothquant_group_name(linear_name: str) -> str | None:
    layer = parse_encoder_layer(linear_name)
    if layer is None:
        return None
    if any(
        linear_name.endswith(f"attention.self.{kind}")
        for kind in ("query", "key", "value")
    ):
        return f"encoder.layer.{layer}.attention.self.qkv"
    if linear_name.endswith("intermediate.dense"):
        return linear_name
    return None


@dataclass
class ActStats:
    act_max: torch.Tensor | None = None
    samples: list[torch.Tensor] = field(default_factory=list)

    def update(self, x: torch.Tensor, max_samples_per_batch: int) -> None:
        x_abs = x.detach().float().abs()
        flat_features = x_abs.reshape(-1, x_abs.shape[-1])
        current_max = flat_features.amax(dim=0).cpu()
        if self.act_max is None:
            self.act_max = current_max
        else:
            self.act_max = torch.maximum(self.act_max, current_max)

        flat = x_abs.flatten()
        if flat.numel() > max_samples_per_batch:
            index = torch.randperm(flat.numel(), device=flat.device)[:max_samples_per_batch]
            flat = flat[index]
        self.samples.append(flat.cpu())

    def ratio(self) -> float:
        if self.act_max is not None and self.act_max.numel() > 0:
            p50 = torch.quantile(self.act_max.float(), 0.50).clamp_min(1e-12)
            p99 = torch.quantile(self.act_max.float(), 0.99)
            return float((p99 / p50).item())
        if not self.samples:
            return float("nan")
        values = torch.cat(self.samples)
        if values.numel() == 0:
            return float("nan")
        p50 = torch.quantile(values, 0.50).clamp_min(1e-12)
        p99 = torch.quantile(values, 0.99)
        return float((p99 / p50).item())


def collect_calibration_batches(
    dataloader: DataLoader,
    args: argparse.Namespace,
) -> list[list[str]]:
    batches: list[list[str]] = []
    texts_seen = 0
    for batch in dataloader:
        texts = [args.query_prefix + text for text in batch["queries"]]
        texts.extend(batch["positives"])
        texts.extend(batch["negatives"])
        if not texts:
            continue
        batches.append(texts)
        texts_seen += len(texts)
        if texts_seen >= args.smoothquant_calib_texts:
            break
    if not batches:
        raise RuntimeError("No calibration batches were collected.")
    return batches


@torch.inference_mode()
def collect_activation_stats(
    model: nn.Module,
    tokenizer: Any,
    text_batches: list[list[str]],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, ActStats]:
    modules = named_modules_dict(model)
    targets = {
        name: module
        for name, module in modules.items()
        if isinstance(module, nn.Linear) and is_smoothquant_eligible(name)
    }
    stats = {name: ActStats() for name in targets}
    handles = []

    def make_hook(name: str) -> Any:
        def hook(_: nn.Module, inputs: tuple[torch.Tensor, ...], __: torch.Tensor) -> None:
            if not inputs:
                return
            stats[name].update(inputs[0], args.smoothquant_ratio_samples_per_batch)

        return hook

    for name, module in targets.items():
        handles.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    autocast_ctx = build_autocast(args, device)
    for texts in text_batches:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_seq_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with autocast_ctx:
            model(**encoded)

    for handle in handles:
        handle.remove()
    model.train(was_training)
    return stats


def build_smoothquant_groups(
    model: nn.Module,
    stats: dict[str, ActStats],
) -> dict[str, dict[str, Any]]:
    modules = named_modules_dict(model)
    groups: dict[str, dict[str, Any]] = {}
    for linear_name, stat in stats.items():
        group_name = smoothquant_group_name(linear_name)
        if group_name is None or stat.act_max is None:
            continue
        group = groups.setdefault(
            group_name,
            {"linears": [], "act_max": None, "prev_ln": preceding_layernorm_for_group(group_name)},
        )
        group["linears"].append(linear_name)
        group["act_max"] = (
            stat.act_max
            if group["act_max"] is None
            else torch.maximum(group["act_max"], stat.act_max)
        )

    valid: dict[str, dict[str, Any]] = {}
    for group_name, group in groups.items():
        prev_ln = group["prev_ln"]
        if prev_ln is None or prev_ln not in modules:
            continue
        if not isinstance(modules[prev_ln], nn.LayerNorm):
            continue
        valid[group_name] = group
    return valid


def apply_smoothquant(
    model: nn.Module,
    stats_before: dict[str, ActStats],
    args: argparse.Namespace,
) -> dict[str, Any]:
    modules = named_modules_dict(model)
    groups = build_smoothquant_groups(model, stats_before)
    migrated_groups: list[dict[str, Any]] = []

    for group_name, group in groups.items():
        linear_names: list[str] = group["linears"]
        prev_ln_name: str = group["prev_ln"]
        prev_ln = modules[prev_ln_name]
        act_scales = group["act_max"].to(device=next(model.parameters()).device).float()

        weight_scales = None
        for linear_name in linear_names:
            linear = modules[linear_name]
            current = linear.weight.detach().float().abs().amax(dim=0)
            weight_scales = current if weight_scales is None else torch.maximum(weight_scales, current)
        if weight_scales is None:
            continue

        act_scales = act_scales.clamp_min(args.smoothquant_eps)
        weight_scales = weight_scales.clamp_min(args.smoothquant_eps)
        s = act_scales.pow(args.smoothquant_alpha) / weight_scales.pow(1.0 - args.smoothquant_alpha)
        s = s.clamp(args.smoothquant_scale_min, args.smoothquant_scale_max)

        if prev_ln.weight.numel() != s.numel():
            continue

        with torch.no_grad():
            prev_ln.weight.data.div_(s.to(prev_ln.weight.device, dtype=prev_ln.weight.dtype))
            if prev_ln.bias is not None:
                prev_ln.bias.data.div_(s.to(prev_ln.bias.device, dtype=prev_ln.bias.dtype))
            for linear_name in linear_names:
                linear = modules[linear_name]
                linear.weight.data.mul_(s.to(linear.weight.device, dtype=linear.weight.dtype).unsqueeze(0))

        migrated_groups.append(
            {
                "group": group_name,
                "linears": linear_names,
                "prev_layernorm": prev_ln_name,
                "scale_min": float(s.min().item()),
                "scale_max": float(s.max().item()),
                "scale_mean": float(s.mean().item()),
            }
        )

    return {"migrated_groups": migrated_groups}


def smoothquant_preprocess(
    model: nn.Module,
    tokenizer: Any,
    dataloader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print("Collecting SmoothQuant calibration batches...")
    text_batches = collect_calibration_batches(dataloader, args)
    print(f"SmoothQuant calibration text batches: {len(text_batches)}")

    print("Collecting pre-SmoothQuant activation stats...")
    stats_before = collect_activation_stats(model, tokenizer, text_batches, device, args)
    before_ratios = {name: stat.ratio() for name, stat in stats_before.items()}

    migration = apply_smoothquant(model, stats_before, args)

    print("Collecting post-SmoothQuant activation stats...")
    stats_after = collect_activation_stats(model, tokenizer, text_batches, device, args)
    after_ratios = {name: stat.ratio() for name, stat in stats_after.items()}

    total_linear_count = sum(
        1
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and not any(k in name.lower() for k in ("pooler", "classifier", "qa_outputs"))
    )
    improved = []
    eligible = []
    for name in sorted(before_ratios):
        before = before_ratios.get(name, float("nan"))
        after = after_ratios.get(name, float("nan"))
        eligible.append({"name": name, "before_p99_p50": before, "after_p99_p50": after})
        if before > args.g4_before_ratio and after < args.g4_after_ratio:
            improved.append(name)

    gate_pass = len(improved) >= math.ceil(args.g4_min_total_fraction * max(total_linear_count, 1))
    report = {
        "enabled": True,
        "alpha": args.smoothquant_alpha,
        "eligible_suffixes": list(SMOOTHQUANT_ELIGIBLE_SUFFIXES),
        "note": "attention.output.dense and layer.output.dense are skipped; no explicit scale nodes inserted.",
        "total_linear_count": total_linear_count,
        "eligible_linear_count": len(eligible),
        "g4_before_ratio": args.g4_before_ratio,
        "g4_after_ratio": args.g4_after_ratio,
        "g4_min_total_fraction": args.g4_min_total_fraction,
        "g4_improved_count": len(improved),
        "g4_pass": gate_pass,
        "migrated_groups": migration["migrated_groups"],
        "layer_ratios": eligible,
    }
    print(
        "SmoothQuant G4: "
        f"improved={len(improved)}/{total_linear_count}, pass={gate_pass}"
    )
    return report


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


def infonce_loss(query_emb: torch.Tensor, doc_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    labels = torch.arange(len(query_emb), device=query_emb.device)
    logits = query_emb @ doc_emb.T / temperature
    return F.cross_entropy(logits.float(), labels)


def embedding_distill_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(student_emb, teacher_emb.detach(), dim=-1).mean()


def similarity_distill_loss(
    sim_student: torch.Tensor,
    sim_teacher: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    log_p_student = F.log_softmax(sim_student / tau, dim=-1)
    p_teacher = F.softmax(sim_teacher.detach() / tau, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (tau**2)


def matryoshka_loss(
    student_emb: torch.Tensor,
    teacher_emb: torch.Tensor,
    dims: list[int],
    full_dim: int,
) -> torch.Tensor:
    total = student_emb.new_tensor(0.0)
    count = 0
    for dim in dims:
        if dim > student_emb.shape[-1]:
            continue
        s = F.normalize(student_emb[:, :dim], p=2, dim=-1)
        t = F.normalize(teacher_emb[:, :dim].detach(), p=2, dim=-1)
        total = total + F.mse_loss(s, t) * (dim / full_dim)
        count += 1
    return total / max(count, 1)


def current_phase(step: int, args: argparse.Namespace) -> int:
    if args.training_variant == "smoothquant_only":
        return 3
    if step < args.phase1_steps:
        return 1
    if step < args.phase2_steps:
        return 2
    return 3


def current_lr(step: int, args: argparse.Namespace) -> float:
    if args.training_variant == "smoothquant_only":
        return args.phase3_lr
    phase = current_phase(step, args)
    if phase == 1:
        return args.phase1_lr
    if phase == 2:
        return args.phase2_lr
    return args.phase3_lr


def current_lambda_mrl(step: int, args: argparse.Namespace) -> float:
    if args.training_variant != "v3_full":
        return 0.0
    phase = current_phase(step, args)
    if phase == 1:
        return 0.0
    if phase == 2:
        return args.phase2_lambda_mrl
    return args.phase3_lambda_mrl


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def build_autocast(args: argparse.Namespace, device: torch.device) -> Any:
    if device.type != "cuda" or args.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def train_step(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    batch: dict[str, list[str]],
    device: torch.device,
    args: argparse.Namespace,
    autocast_ctx: Any,
    lambda_mrl: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    queries = [args.query_prefix + text for text in batch["queries"]]
    docs = batch["positives"] + batch["negatives"]

    with autocast_ctx:
        q_student = encode_texts(
            student, tokenizer, queries, device, args.max_seq_length, args.pooling, True,
        )
        d_student = encode_texts(
            student, tokenizer, docs, device, args.max_seq_length, args.pooling, True,
        )
        with torch.no_grad():
            q_teacher = encode_texts(
                teacher, tokenizer, queries, device, args.max_seq_length, args.pooling, True,
            )
            d_teacher = encode_texts(
                teacher, tokenizer, docs, device, args.max_seq_length, args.pooling, True,
            )

        loss_nce = infonce_loss(q_student, d_student, args.temperature)
        loss_emb = 0.5 * (
            embedding_distill_loss(q_student, q_teacher)
            + embedding_distill_loss(d_student, d_teacher)
        )
        sim_student = q_student @ d_student.T
        sim_teacher = q_teacher @ d_teacher.T
        loss_sim = similarity_distill_loss(sim_student, sim_teacher, args.temperature)

        loss_mrl = q_student.new_tensor(0.0)
        if lambda_mrl > 0:
            dims = [int(item) for item in args.mrl_dims.split(",") if item.strip()]
            loss_mrl = 0.5 * (
                matryoshka_loss(q_student, q_teacher, dims, q_student.shape[-1])
                + matryoshka_loss(d_student, d_teacher, dims, d_student.shape[-1])
            )

        loss = (
            loss_nce
            + args.lambda_emb * loss_emb
            + args.lambda_sim * loss_sim
            + lambda_mrl * loss_mrl
        )

    return loss, {
        "loss": float(loss.item()),
        "nce": float(loss_nce.item()),
        "emb_d": float(loss_emb.item()),
        "sim_d": float(loss_sim.item()),
        "mrl": float(loss_mrl.item()),
        "lambda_mrl": float(lambda_mrl),
    }


def save_qat_model(
    model: nn.Module,
    tokenizer: Any,
    replaced_modules: list[str],
    smoothquant_report: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_qat_phase(model, 3)
    disable_observer(model)
    enable_fake_quant(model)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    config = {
        "version": "v3",
        "training_variant": args.training_variant,
        "source_model": str(args.model_dir),
        "quantization": "SmoothQuant + V3QATLinear curriculum + TRT QDQ INT8",
        "replaced_linear_count": len(replaced_modules),
        "replaced_linear_modules": replaced_modules,
        "smoothquant_report": smoothquant_report,
        "phase1_steps": args.phase1_steps,
        "phase2_steps": args.phase2_steps,
        "max_steps": args.max_steps,
        "phase_lrs": {
            "phase1": args.phase1_lr,
            "phase2": args.phase2_lr,
            "phase3": args.phase3_lr,
        },
        "lambda_emb": args.lambda_emb,
        "lambda_sim": args.lambda_sim,
        "phase2_lambda_mrl": args.phase2_lambda_mrl,
        "phase3_lambda_mrl": args.phase3_lambda_mrl,
        "mrl_dims": args.mrl_dims,
        "observer_phase3_steps": args.observer_phase3_steps,
        "query_prefix": args.query_prefix,
        "pooling": args.pooling,
        "note": "No bake/convert. Export must preserve QDQ from phase 3 FakeQuantize.",
    }
    (args.output_dir / "qat_v3_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    print(f"Saved QAT v3 model to: {args.output_dir}")


def run_smoke(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    print(f"Running smoke test: {args.smoke_steps_per_phase} steps per phase")
    dummy_batch = collate_pairs(
        [
            PairExample(
                query="what is quantization",
                positive="quantization maps continuous values to discrete levels",
                negatives=("a tomato soup recipe",),
            ),
            PairExample(
                query="how does dense retrieval work",
                positive="dense retrieval compares embedding vectors",
                negatives=("the flight leaves from gate seven",),
            ),
        ]
    )
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.phase1_lr,
        weight_decay=args.weight_decay,
    )
    autocast_ctx = build_autocast(args, device)
    total = 0
    for phase in (1, 2, 3):
        set_qat_phase(student, phase)
        set_optimizer_lr(optimizer, {1: args.phase1_lr, 2: args.phase2_lr, 3: args.phase3_lr}[phase])
        if phase == 3:
            enable_observer(student)
            enable_fake_quant(student)
        for _ in range(args.smoke_steps_per_phase):
            optimizer.zero_grad(set_to_none=True)
            lambda_mrl = 0.0
            if phase == 2 and args.training_variant == "v3_full":
                lambda_mrl = args.phase2_lambda_mrl
            elif phase == 3 and args.training_variant == "v3_full":
                lambda_mrl = args.phase3_lambda_mrl
            loss, log = train_step(
                student, teacher, tokenizer, dummy_batch, device, args, autocast_ctx, lambda_mrl,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            optimizer.step()
            total += 1
        print(f"  phase {phase} smoke done: last_log={log}")
    check_fake_quant_health(student)
    print(f"Smoke test passed: total_steps={total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BGE QAT v3 training.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--training-variant",
        choices=("smoothquant_only", "v3_core", "v3_full"),
        default="v3_full",
    )

    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--limit-examples", type=int, default=None)
    parser.add_argument("--msmarco-jsonl", type=Path, default=DEFAULT_MSMARCO_JSONL)
    parser.add_argument("--nq-dir", type=Path, default=DEFAULT_NQ_DIR)
    parser.add_argument("--use-msmarco", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-nq", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-msmarco", type=int, default=None)
    parser.add_argument("--nq-max-samples", type=int, default=20000)
    parser.add_argument("--hard-prob", type=float, default=0.8)
    parser.add_argument("--medium-prob", type=float, default=0.2)
    parser.add_argument("--easy-prob", type=float, default=0.0)
    parser.add_argument("--homogeneous-batches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--phase1-steps", type=int, default=1500)
    parser.add_argument("--phase2-steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--phase1-lr", type=float, default=1e-6)
    parser.add_argument("--phase2-lr", type=float, default=7e-7)
    parser.add_argument("--phase3-lr", type=float, default=5e-7)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument(
        "--query-prefix",
        default="Represent this sentence for searching relevant passages: ",
    )
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--lambda-emb", type=float, default=2.5)
    parser.add_argument("--lambda-sim", type=float, default=1.0)
    parser.add_argument("--phase2-lambda-mrl", type=float, default=0.3)
    parser.add_argument("--phase3-lambda-mrl", type=float, default=0.5)
    parser.add_argument("--mrl-dims", default="128,256,512,768")
    parser.add_argument("--observer-phase3-steps", type=int, default=500)

    parser.add_argument("--smoothquant", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoothquant-alpha", type=float, default=0.5)
    parser.add_argument("--smoothquant-calib-texts", type=int, default=8192)
    parser.add_argument("--smoothquant-ratio-samples-per-batch", type=int, default=4096)
    parser.add_argument("--smoothquant-eps", type=float, default=1e-6)
    parser.add_argument("--smoothquant-scale-min", type=float, default=1e-4)
    parser.add_argument("--smoothquant-scale-max", type=float, default=1e4)
    parser.add_argument("--g4-before-ratio", type=float, default=8.0)
    parser.add_argument("--g4-after-ratio", type=float, default=4.0)
    parser.add_argument("--g4-min-total-fraction", type=float, default=0.60)

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-steps-per-phase", type=int, default=50)
    parser.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.training_variant == "smoothquant_only" and args.max_steps == 5000:
        args.max_steps = 3000

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)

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

    student = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    student.to(device)

    smoothquant_report: dict[str, Any] = {"enabled": False}
    if args.smoothquant:
        smoothquant_report = smoothquant_preprocess(student, tokenizer, dataloader, device, args)

    qconfig = make_trt_qconfig()
    replaced = replace_linear_with_v3_qat(student, qconfig)
    print(f"Replaced {len(replaced)} Linear modules with V3QATLinear")
    set_qat_phase(student, 3 if args.training_variant == "smoothquant_only" else 1)

    if hasattr(student, "embeddings"):
        for param in student.embeddings.parameters():
            param.requires_grad_(False)
        print("Froze embedding parameters.")

    teacher = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    print("Teacher model loaded and frozen.")

    if args.smoke_test:
        student.train()
        enable_observer(student)
        enable_fake_quant(student)
        run_smoke(student, teacher, tokenizer, device, args)
        if args.save_model:
            save_qat_model(student, tokenizer, replaced, smoothquant_report, args)
        return 0

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=current_lr(0, args),
        weight_decay=args.weight_decay,
    )
    autocast_ctx = build_autocast(args, device)
    student.train()
    enable_observer(student)
    enable_fake_quant(student)

    total_steps = 0
    phase3_start_step: int | None = None
    observer_frozen = False
    log_window: list[dict[str, float]] = []
    active_phase = current_phase(0, args)
    if active_phase == 3:
        phase3_start_step = 0

    print(
        f"Training variant={args.training_variant}, max_steps={args.max_steps}, "
        f"phase1={args.phase1_steps}, phase2={args.phase2_steps}"
    )

    for epoch in range(args.epochs):
        for batch_idx, batch in enumerate(dataloader, start=1):
            phase = current_phase(total_steps, args)
            if phase != active_phase:
                active_phase = phase
                set_qat_phase(student, phase)
                set_optimizer_lr(optimizer, current_lr(total_steps, args))
                print(f"\n>>> Switched to phase {phase} at step {total_steps}, lr={current_lr(total_steps, args):.2e}\n")
                if phase == 3:
                    phase3_start_step = total_steps
                    observer_frozen = False
                    enable_observer(student)
                    enable_fake_quant(student)

            lambda_mrl = current_lambda_mrl(total_steps, args)
            loss, log = train_step(
                student,
                teacher,
                tokenizer,
                batch,
                device,
                args,
                autocast_ctx,
                lambda_mrl,
            )
            (loss / args.gradient_accumulation_steps).backward()

            is_last = batch_idx == len(dataloader)
            should_step = batch_idx % args.gradient_accumulation_steps == 0 or is_last
            if not should_step:
                continue

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_steps += 1
            log_window.append(log)

            if active_phase == 3 and phase3_start_step is not None and not observer_frozen:
                if total_steps - phase3_start_step >= args.observer_phase3_steps:
                    disable_observer(student)
                    observer_frozen = True
                    check_fake_quant_health(student)
                    print(f"\n>>> Phase 3 observer frozen at step {total_steps}.\n")

            if total_steps % args.log_every == 0:
                avg = {
                    key: statistics.mean(item[key] for item in log_window[-args.log_every:])
                    for key in log_window[-1]
                }
                obs = "OFF" if observer_frozen else "ON"
                print(
                    f"step={total_steps:>5d} phase={active_phase} "
                    f"loss={avg['loss']:.4f} nce={avg['nce']:.4f} "
                    f"emb_d={avg['emb_d']:.4f} sim_d={avg['sim_d']:.4f} "
                    f"mrl={avg['mrl']:.5f} lambda_mrl={avg['lambda_mrl']:.2f} "
                    f"lr={current_lr(total_steps, args):.2e} obs={obs}"
                )

            if total_steps >= args.max_steps:
                break
        if total_steps >= args.max_steps:
            break

    print(f"Finished: {total_steps} optimizer steps.")
    set_qat_phase(student, 3)
    check_fake_quant_health(student)
    if args.save_model:
        save_qat_model(student, tokenizer, replaced, smoothquant_report, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
