"""BGE QAT v5: Layer-Wise Hidden State Distillation

This script introduces layer-wise hidden state distillation for the CLS token
across all 12 transformer layers, in addition to the standard output embedding distillation.
The quantization structure remains identical to v4.
"""
import argparse
import json
import math
import random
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
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from qat_bge_base_en_v15 import (
    build_training_dataset,
    collate_pairs,
    pool_embeddings,
)


def make_trt_qconfig() -> QConfig:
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


class TRTQATLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qconfig: QConfig | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        if qconfig is None:
            raise ValueError("qconfig is required.")
        self.qconfig = qconfig
        self.input_fake_quant = qconfig.activation()
        self.weight_fake_quant = qconfig.weight()

    @classmethod
    def from_float(cls, module: nn.Linear, qconfig: QConfig) -> "TRTQATLinear":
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.input_fake_quant(x)
        w_q = self.weight_fake_quant(self.weight)
        return F.linear(x_q, w_q, self.bias)


def replace_linear_with_trt_qat(
    module: nn.Module,
    qconfig: QConfig,
    prefix: str = "",
) -> list[str]:
    replaced: list[str] = []
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        lower = full_name.lower()

        if isinstance(child, TRTQATLinear):
            replaced.append(full_name)
            continue

        if isinstance(child, nn.Linear):
            if any(k in lower for k in ("pooler", "classifier", "qa_outputs")):
                continue
            setattr(module, name, TRTQATLinear.from_float(child, qconfig))
            replaced.append(full_name)
            continue

        replaced.extend(replace_linear_with_trt_qat(child, qconfig, full_name))
    return replaced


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


def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_seq_length: int,
    pooling: str,
    normalize: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    output = model(**encoded, output_hidden_states=True)
    embeddings = pool_embeddings(
        output.last_hidden_state,
        encoded["attention_mask"],
        pooling=pooling,
    )
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        
    # Hidden states include embedding layer (index 0) + 12 transformer layers. 
    # We only want the 12 transformer layers.
    hiddens = output.hidden_states[1:] 
    return embeddings, hiddens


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


def layer_hidden_distill_loss(student_hiddens: tuple[torch.Tensor, ...], teacher_hiddens: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """
    Computes distillation loss across the 12 transformer layers using only the CLS token (index 0).
    """
    loss = 0.0
    for s_h, t_h in zip(student_hiddens, teacher_hiddens):
        s_cls = F.normalize(s_h[:, 0, :], dim=-1)
        t_cls = F.normalize(t_h[:, 0, :].detach(), dim=-1)
        loss += (1.0 - (s_cls * t_cls).sum(dim=-1).mean())
    return loss / len(student_hiddens)


def build_autocast(args: argparse.Namespace, device: torch.device) -> Any:
    if device.type != "cuda" or args.precision == "fp32":
        from contextlib import nullcontext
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
) -> tuple[torch.Tensor, dict[str, float]]:
    queries = [args.query_prefix + text for text in batch["queries"]]
    docs = batch["positives"] + batch["negatives"]

    with autocast_ctx:
        q_student, q_student_hiddens = encode_texts(student, tokenizer, queries, device, args.max_seq_length, args.pooling, True)
        d_student, d_student_hiddens = encode_texts(student, tokenizer, docs, device, args.max_seq_length, args.pooling, True)
        
        with torch.no_grad():
            q_teacher, q_teacher_hiddens = encode_texts(teacher, tokenizer, queries, device, args.max_seq_length, args.pooling, True)
            d_teacher, d_teacher_hiddens = encode_texts(teacher, tokenizer, docs, device, args.max_seq_length, args.pooling, True)

        loss_nce = infonce_loss(q_student, d_student, args.temperature)
        loss_emb = 0.5 * (embedding_distill_loss(q_student, q_teacher) + embedding_distill_loss(d_student, d_teacher))
        
        sim_student = q_student @ d_student.T
        sim_teacher = q_teacher @ d_teacher.T
        loss_sim = similarity_distill_loss(sim_student, sim_teacher, args.temperature)
        
        # New v5 Layer-Wise Hidden Distillation Loss
        loss_layer = (
            layer_hidden_distill_loss(q_student_hiddens, q_teacher_hiddens) +
            layer_hidden_distill_loss(d_student_hiddens, d_teacher_hiddens)
        ) / 2.0

        loss = (
            args.lambda_nce * loss_nce
            + args.lambda_emb * loss_emb
            + args.lambda_sim * loss_sim
            + args.lambda_layer * loss_layer
        )

    return loss, {
        "loss": float(loss.item()),
        "nce": float(loss_nce.item()),
        "emb": float(loss_emb.item()),
        "sim": float(loss_sim.item()),
        "layer": float(loss_layer.item()),
    }


def evaluate_mini_g7(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    holdout_file: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    print(f"Evaluating Mini-G7 Cosine Similarity on {holdout_file.name}...")
    student.eval()
    autocast_ctx = build_autocast(args, device)
    
    queries = []
    docs = []
    with open(holdout_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            queries.append(data["text"])
            docs.append(data["positive"])
    
    total_cosine = 0.0
    batch_size = 32
    count = 0
    
    for i in range(0, len(queries), batch_size):
        q_batch = [args.query_prefix + q for q in queries[i:i+batch_size]]
        with autocast_ctx, torch.no_grad():
            q_student, _ = encode_texts(student, tokenizer, q_batch, device, args.max_seq_length, args.pooling, True)
            q_teacher, _ = encode_texts(teacher, tokenizer, q_batch, device, args.max_seq_length, args.pooling, True)
            cosine = F.cosine_similarity(q_student, q_teacher, dim=-1).sum().item()
            total_cosine += cosine
            count += len(q_batch)
            
    mean_cosine = total_cosine / count
    print(f"Mini-G7 Mean Cosine (Queries): {mean_cosine:.5f}")
    student.train()
    return mean_cosine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BGE QAT v5 training.")
    parser.add_argument("--model-dir", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, default=Path(r"F:\bge_qat\data\msmarco_ce_train_v4.jsonl"))
    parser.add_argument("--holdout-jsonl", type=Path, default=Path(r"F:\bge_qat\data\v4_mini_g7_holdout.jsonl"))
    
    # Dataloader
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--homogeneous-batches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hard-prob", type=float, default=0.8)
    parser.add_argument("--medium-prob", type=float, default=0.2)
    parser.add_argument("--easy-prob", type=float, default=0.0)
    
    # Training
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--observer-freeze-step", type=int, default=500)
    parser.add_argument("--base-lr", type=float, default=5e-7)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    
    # Loss weights
    parser.add_argument("--lambda-nce", type=float, default=0.5)
    parser.add_argument("--lambda-emb", type=float, default=2.5)
    parser.add_argument("--lambda-sim", type=float, default=1.0)
    parser.add_argument("--lambda-layer", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.02)
    
    # Other
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--query-prefix", default="Represent this sentence for searching relevant passages: ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    
    return parser.parse_args()


def save_checkpoint(
    step: int,
    model: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
        },
        args.output_dir / "optimizer.pt",
    )
    print(f"Saved checkpoint to {args.output_dir}")


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    checkpoint_dir: Path,
) -> int:
    from safetensors.torch import load_file
    state = load_file(str(checkpoint_dir / "model.safetensors"))
    model.load_state_dict(state, strict=False)
    opt_state = torch.load(checkpoint_dir / "optimizer.pt", map_location="cpu")
    optimizer.load_state_dict(opt_state["optimizer"])
    scheduler.load_state_dict(opt_state["scheduler"])
    step = opt_state["step"]
    print(f"Resumed from checkpoint {checkpoint_dir} at step {step}")
    return step


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)

    print("Building dataset...")
    args.msmarco_jsonl = args.train_jsonl
    args.use_msmarco = True
    args.use_nq = True 
    args.nq_dir = Path(r"F:\bge_qat\data\nq_hard_negatives\train")
    args.limit_msmarco = None
    args.nq_max_samples = 20000
    args.limit_examples = None
    
    dataset, batch_sampler, _ = build_training_dataset(args)
    
    if batch_sampler is None:
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=collate_pairs
        )
    else:
        dataloader = DataLoader(
            dataset, batch_sampler=batch_sampler,
            num_workers=args.num_workers, collate_fn=collate_pairs
        )

    print("Initializing student and teacher...")
    student = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only).to(device)
    
    qconfig = make_trt_qconfig()
    replaced = replace_linear_with_trt_qat(student, qconfig)
    print(f"Replaced {len(replaced)} Linear modules with TRTQATLinear")

    if hasattr(student, "embeddings"):
        for param in student.embeddings.parameters():
            param.requires_grad_(False)

    teacher = AutoModel.from_pretrained(args.model_dir, local_files_only=args.local_files_only).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )

    start_step = 0
    if args.resume_from_checkpoint:
        start_step = load_checkpoint(student, optimizer, scheduler, args.resume_from_checkpoint)

    student.train()
    enable_fake_quant(student)
    
    if start_step >= args.observer_freeze_step:
        print(f"Resuming with frozen observers (step {start_step} >= {args.observer_freeze_step}).")
        disable_observer(student)
    else:
        print(f"Resuming with active observers (step {start_step} < {args.observer_freeze_step}).")
        enable_observer(student)

    autocast_ctx = build_autocast(args, device)
    
    print("Starting training...")
    total_steps = start_step
    
    for epoch in range(10): # arbitrary large epoch count
        for batch in dataloader:
            if total_steps >= args.max_steps:
                break
                
            loss, log = train_step(student, teacher, tokenizer, batch, device, args, autocast_ctx)
            loss.backward()
            
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            
            total_steps += 1
            
            if total_steps == args.observer_freeze_step:
                print(f"\n>>> Freezing observer at step {total_steps} <<<\n")
                disable_observer(student)
                check_fake_quant_health(student)
                
            if total_steps % args.log_every == 0:
                lr = scheduler.get_last_lr()[0]
                obs = "OFF" if total_steps >= args.observer_freeze_step else "ON"
                print(f"step={total_steps:>5d} loss={log['loss']:.4f} nce={log['nce']:.4f} emb={log['emb']:.4f} sim={log['sim']:.4f} lay={log['layer']:.4f} lr={lr:.2e} obs={obs}")
                
            if total_steps % args.eval_every == 0 or total_steps == args.max_steps:
                cosine = evaluate_mini_g7(student, teacher, tokenizer, args.holdout_jsonl, device, args)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                with open(args.output_dir / "mini_g7_log.txt", "a", encoding="utf-8") as f:
                    f.write(f"step={total_steps}, cosine={cosine:.5f}\n")
                    
                save_checkpoint(total_steps, student, tokenizer, optimizer, scheduler, args)
                
        if total_steps >= args.max_steps:
            break

    print("Training finished.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
