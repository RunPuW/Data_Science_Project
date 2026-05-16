from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_OUTPUT_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-int8")
DEFAULT_MSMARCO_JSONL = Path(
    r"F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl"
)
DEFAULT_NQ_DIR = Path(r"F:\bge_qat\data\nq_hard_negatives\train")


def signed_quant_range(bits: int) -> tuple[int, int]:
    if bits < 2 or bits > 8:
        raise ValueError("Only 2-bit to 8-bit signed fake quant is supported.")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def fake_quant_activation_per_token_group(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-token, per-channel-group symmetric fake quantization."""
    if bits >= 16:
        return x

    qmin, qmax = signed_quant_range(bits)
    original_dtype = x.dtype
    original_shape = x.shape
    channels = original_shape[-1]
    pad = (group_size - channels % group_size) % group_size

    x_float = x.float().reshape(-1, channels)
    if pad:
        x_float = F.pad(x_float, (0, pad))

    grouped = x_float.reshape(-1, group_size)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / qmax
    quantized = torch.clamp(torch.round(grouped / scale), qmin, qmax)
    dequantized = (quantized * scale).reshape(-1, channels + pad)

    if pad:
        dequantized = dequantized[:, :channels]

    dequantized = dequantized.reshape(original_shape).to(original_dtype)
    return x + (dequantized - x).detach()


def quantize_weight_block(
    weight: torch.Tensor,
    bits: int,
    block_size: int,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Linear weights by 2D output/input blocks."""
    if bits >= 16:
        ones = torch.ones(1, 1, device=weight.device, dtype=torch.float32)
        return weight.detach().to(torch.int8), ones, weight

    qmin, qmax = signed_quant_range(bits)
    original_dtype = weight.dtype
    out_features, in_features = weight.shape
    pad_out = (block_size - out_features % block_size) % block_size
    pad_in = (block_size - in_features % block_size) % block_size

    weight_float = weight.float()
    if pad_out or pad_in:
        weight_float = F.pad(weight_float, (0, pad_in, 0, pad_out))

    padded_out, padded_in = weight_float.shape
    out_blocks = padded_out // block_size
    in_blocks = padded_in // block_size

    blocks = (
        weight_float.reshape(out_blocks, block_size, in_blocks, block_size)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    scale = blocks.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(eps) / qmax
    q_blocks = torch.clamp(torch.round(blocks / scale), qmin, qmax)
    dq_blocks = q_blocks * scale

    dequantized = (
        dq_blocks.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(padded_out, padded_in)[:out_features, :in_features]
        .to(original_dtype)
    )
    qweight = (
        q_blocks.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(padded_out, padded_in)[:out_features, :in_features]
        .to(torch.int8)
    )
    scale_2d = scale.squeeze(-1).squeeze(-1).contiguous().to(torch.float32)
    return qweight, scale_2d, dequantized


def fake_quant_weight_block(
    weight: torch.Tensor,
    bits: int,
    block_size: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    _, _, dequantized = quantize_weight_block(weight, bits, block_size, eps)
    return weight + (dequantized - weight).detach()


class FineGrainedQATLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        act_bits: int,
        weight_bits: int,
        act_group_size: int,
        weight_block_size: int,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act_bits = act_bits
        self.weight_bits = weight_bits
        self.act_group_size = act_group_size
        self.weight_block_size = weight_block_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

    @classmethod
    def from_float(
        cls,
        module: nn.Linear,
        act_bits: int,
        weight_bits: int,
        act_group_size: int,
        weight_block_size: int,
    ) -> "FineGrainedQATLinear":
        qat_module = cls(
            module.in_features,
            module.out_features,
            module.bias is not None,
            act_bits,
            weight_bits,
            act_group_size,
            weight_block_size,
        )
        qat_module.weight.data.copy_(module.weight.data)
        if module.bias is not None and qat_module.bias is not None:
            qat_module.bias.data.copy_(module.bias.data)
        return qat_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = fake_quant_activation_per_token_group(
            x,
            bits=self.act_bits,
            group_size=self.act_group_size,
        )
        w_q = fake_quant_weight_block(
            self.weight,
            bits=self.weight_bits,
            block_size=self.weight_block_size,
        )
        return F.linear(x_q, w_q, self.bias)

    def baked_weight(self) -> torch.Tensor:
        return quantize_weight_block(
            self.weight,
            bits=self.weight_bits,
            block_size=self.weight_block_size,
        )[2]

    def quant_state(self) -> dict[str, Any]:
        qweight, scale, _ = quantize_weight_block(
            self.weight.detach(),
            bits=self.weight_bits,
            block_size=self.weight_block_size,
        )
        return {
            "qweight": qweight.cpu(),
            "scale": scale.cpu(),
            "bias": None if self.bias is None else self.bias.detach().cpu(),
            "shape": tuple(self.weight.shape),
            "weight_bits": self.weight_bits,
            "weight_block_size": self.weight_block_size,
        }


def replace_linear_modules(
    module: nn.Module,
    act_bits: int,
    weight_bits: int,
    act_group_size: int,
    weight_block_size: int,
    include_pooler: bool,
    prefix: str = "",
) -> list[str]:
    replaced: list[str] = []
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        lower_name = full_name.lower()

        if isinstance(child, nn.Linear):
            if not include_pooler and "pooler" in lower_name:
                continue
            if any(skip in lower_name for skip in ("classifier", "qa_outputs")):
                continue

            setattr(
                module,
                child_name,
                FineGrainedQATLinear.from_float(
                    child,
                    act_bits=act_bits,
                    weight_bits=weight_bits,
                    act_group_size=act_group_size,
                    weight_block_size=weight_block_size,
                ),
            )
            replaced.append(full_name)
        else:
            replaced.extend(
                replace_linear_modules(
                    child,
                    act_bits=act_bits,
                    weight_bits=weight_bits,
                    act_group_size=act_group_size,
                    weight_block_size=weight_block_size,
                    include_pooler=include_pooler,
                    prefix=full_name,
                )
            )
    return replaced


def bake_qat_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, FineGrainedQATLinear):
                module.weight.copy_(module.baked_weight())


def export_quant_state(model: nn.Module, output_path: Path) -> None:
    state = {
        name: module.quant_state()
        for name, module in model.named_modules()
        if isinstance(module, FineGrainedQATLinear)
    }
    torch.save(state, output_path)


@dataclass(frozen=True)
class PairExample:
    query: str
    positive: str
    negatives: tuple[str, ...]


def first_value(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            return None
        return str(value[0])
    return str(value)


def as_text_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, list):
        return tuple(str(item) for item in value if item not in (None, ""))
    return (str(value),)


def parse_example(row: dict[str, Any]) -> PairExample:
    query = as_text(first_value(row, ("query", "anchor", "question", "sentence1", "text")))
    positive = as_text(
        first_value(
            row,
            ("positive", "pos", "passage", "document", "answer", "sentence2", "text_pos"),
        )
    )
    negatives = as_text_tuple(
        first_value(row, ("negative", "negatives", "hard_negative", "hard_negatives", "neg"))
    )
    if query is None or positive is None:
        raise ValueError(f"Could not parse query/positive fields from row: {row}")
    return PairExample(query=query, positive=positive, negatives=negatives)


class JsonlPairDataset(Dataset[PairExample]):
    def __init__(self, path: Path, limit: int | None = None) -> None:
        self.examples: list[PairExample] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    self.examples.append(parse_example(json.loads(stripped)))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"Invalid JSONL row {line_number} in {path}: {exc}") from exc
                if limit is not None and len(self.examples) >= limit:
                    break
        if not self.examples:
            raise ValueError(f"No training examples found in {path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PairExample:
        return self.examples[index]


def line_offsets_cache_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.offsets.json")


def build_line_offsets(path: Path, limit: int | None = None) -> list[int]:
    if limit is None:
        cache_path = line_offsets_cache_path(path)
        stat = path.stat()
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    cached.get("size") == stat.st_size
                    and cached.get("mtime_ns") == stat.st_mtime_ns
                ):
                    return [int(offset) for offset in cached["offsets"]]
            except Exception:
                pass

    offsets: list[int] = []
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.strip():
                offsets.append(offset)
                if limit is not None and len(offsets) >= limit:
                    break

    if limit is None:
        cache_path = line_offsets_cache_path(path)
        payload = {
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "offsets": offsets,
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    return offsets


def weighted_bucket_name(args: argparse.Namespace) -> str:
    buckets = (
        ("hard_negs", args.hard_prob),
        ("medium_negs", args.medium_prob),
        ("easy_negs", args.easy_prob),
    )
    total = sum(max(probability, 0.0) for _, probability in buckets)
    if total <= 0:
        return "hard_negs"

    sample = random.random() * total
    running = 0.0
    for name, probability in buckets:
        running += max(probability, 0.0)
        if sample <= running:
            return name
    return "hard_negs"


class MsmarcoBucketDataset(Dataset[PairExample]):
    def __init__(self, path: Path, args: argparse.Namespace) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"Indexing MS MARCO JSONL offsets: {path}")
        self.path = path
        self.args = args
        self.offsets = build_line_offsets(path, limit=args.limit_msmarco)
        self._handle: Any | None = None
        if not self.offsets:
            raise ValueError(f"No MS MARCO examples found in {path}")
        print(f"MS MARCO examples available: {len(self.offsets)}")

    def __len__(self) -> int:
        return len(self.offsets)

    def handle(self) -> Any:
        if self._handle is None or self._handle.closed:
            self._handle = self.path.open("rb")
        return self._handle

    def __getitem__(self, index: int) -> PairExample:
        handle = self.handle()
        handle.seek(self.offsets[index])
        row = json.loads(handle.readline().decode("utf-8"))
        query = str(row["text"])
        positive = str(row["positive"])
        negative = self.sample_negative(row)
        return PairExample(query=query, positive=positive, negatives=(negative,))

    def sample_negative(self, row: dict[str, Any]) -> str:
        preferred = weighted_bucket_name(self.args)
        bucket_names = [preferred, "hard_negs", "medium_negs", "easy_negs"]
        seen: set[str] = set()
        for bucket_name in bucket_names:
            if bucket_name in seen:
                continue
            seen.add(bucket_name)
            candidates = row.get(bucket_name) or []
            if candidates:
                chosen = random.choice(candidates)
                if isinstance(chosen, dict):
                    return str(chosen["text"])
                return str(chosen)
        raise ValueError(f"No negative bucket is available for qid={row.get('qid')}")


class NQDataset(Dataset[PairExample]):
    def __init__(self, path: Path, max_samples: int, seed: int) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        from datasets import load_from_disk

        self.dataset = load_from_disk(str(path))
        sample_count = min(max_samples, len(self.dataset))
        rng = random.Random(seed)
        self.indices = rng.sample(range(len(self.dataset)), sample_count)
        print(f"NQ examples sampled: {len(self.indices)} from {len(self.dataset)}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> PairExample:
        row = self.dataset[self.indices[index]]
        return PairExample(
            query=str(row["query"]),
            positive=str(row["answer"]),
            negatives=(str(row["negative"]),),
        )


class HomogeneousBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        group_lengths: list[int],
        batch_size: int,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        self.group_lengths = group_lengths
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self) -> Any:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        batches: list[list[int]] = []
        offset = 0
        for length in self.group_lengths:
            indices = list(range(offset, offset + length))
            rng.shuffle(indices)
            for start in range(0, length, self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) == self.batch_size or (batch and not self.drop_last):
                    batches.append(batch)
            offset += length

        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        if self.drop_last:
            return sum(length // self.batch_size for length in self.group_lengths)
        return sum(math.ceil(length / self.batch_size) for length in self.group_lengths)


def build_training_dataset(
    args: argparse.Namespace,
) -> tuple[Dataset[Any], Sampler[list[int]] | None, list[int] | None]:
    if args.train_jsonl is not None:
        dataset = JsonlPairDataset(args.train_jsonl, limit=args.limit_examples)
        return dataset, None, None

    datasets: list[Dataset[PairExample]] = []
    group_lengths: list[int] = []

    if args.use_msmarco:
        msmarco = MsmarcoBucketDataset(args.msmarco_jsonl, args)
        datasets.append(msmarco)
        group_lengths.append(len(msmarco))

    if args.use_nq:
        nq = NQDataset(args.nq_dir, max_samples=args.nq_max_samples, seed=args.seed)
        datasets.append(nq)
        group_lengths.append(len(nq))

    if not datasets:
        raise ValueError("No training dataset is enabled.")

    if len(datasets) == 1:
        return datasets[0], None, group_lengths

    combined = ConcatDataset(datasets)
    sampler = None
    if args.homogeneous_batches:
        sampler = HomogeneousBatchSampler(
            group_lengths=group_lengths,
            batch_size=args.batch_size,
            seed=args.seed,
            drop_last=False,
        )
    return combined, sampler, group_lengths


def collate_pairs(batch: list[PairExample]) -> dict[str, list[str]]:
    queries = [item.query for item in batch]
    positives = [item.positive for item in batch]
    negatives: list[str] = []
    for item in batch:
        negatives.extend(item.negatives)
    return {"queries": queries, "positives": positives, "negatives": negatives}


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1e-9)
    return summed / counts


def pool_embeddings(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    if pooling == "cls":
        return last_hidden_state[:, 0]
    if pooling == "mean":
        return mean_pool(last_hidden_state, attention_mask)
    raise ValueError(f"Unsupported pooling mode: {pooling}")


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


def train_step(
    model: nn.Module,
    tokenizer: Any,
    batch: dict[str, list[str]],
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    queries = [args.query_prefix + text for text in batch["queries"]]
    docs = batch["positives"] + batch["negatives"]
    labels = torch.arange(len(queries), device=device)

    with build_autocast(args, device):
        query_embeddings = encode_texts(
            model,
            tokenizer,
            queries,
            device,
            max_seq_length=args.max_seq_length,
            pooling=args.pooling,
            normalize=True,
        )
        doc_embeddings = encode_texts(
            model,
            tokenizer,
            docs,
            device,
            max_seq_length=args.max_seq_length,
            pooling=args.pooling,
            normalize=True,
        )
        logits = query_embeddings @ doc_embeddings.T / args.temperature
        loss = F.cross_entropy(logits.float(), labels)
    return loss


def build_autocast(args: argparse.Namespace, device: torch.device) -> Any:
    if device.type != "cuda" or args.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def smoke_examples() -> list[PairExample]:
    return [
        PairExample(
            query="what is quantization aware training",
            positive="quantization aware training simulates low precision arithmetic during training",
            negatives=("a tomato soup recipe with basil",),
        ),
        PairExample(
            query="how to search documents with embeddings",
            positive="embedding retrieval compares normalized dense vectors with dot product similarity",
            negatives=("the flight departs from gate seven",),
        ),
    ]


def run_smoke_test(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    model.train()
    batch = collate_pairs(smoke_examples())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    optimizer.zero_grad(set_to_none=True)
    loss = train_step(model, tokenizer, batch, device, args)
    loss.backward()
    optimizer.step()
    print(f"Smoke test loss: {loss.item():.6f}")


def save_outputs(
    model: Any,
    tokenizer: Any,
    replaced_modules: list[str],
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.bake_qat_weights:
        bake_qat_weights(model)

    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    quant_config = {
        "source_model": str(args.model_dir),
        "act_bits": args.act_bits,
        "weight_bits": args.weight_bits,
        "act_group_size": args.act_group_size,
        "weight_block_size": args.weight_block_size,
        "activation_quantization": "per-token per-group symmetric fake quant",
        "weight_quantization": "2D block-wise symmetric fake quant",
        "bake_qat_weights": args.bake_qat_weights,
        "replaced_linear_count": len(replaced_modules),
        "replaced_linear_modules": replaced_modules,
        "query_prefix": args.query_prefix,
        "pooling": args.pooling,
        "use_msmarco": args.use_msmarco,
        "msmarco_jsonl": str(args.msmarco_jsonl),
        "limit_msmarco": args.limit_msmarco,
        "hard_prob": args.hard_prob,
        "medium_prob": args.medium_prob,
        "easy_prob": args.easy_prob,
        "use_nq": args.use_nq,
        "nq_dir": str(args.nq_dir),
        "nq_max_samples": args.nq_max_samples,
        "homogeneous_batches": args.homogeneous_batches,
    }
    (args.output_dir / "qat_quant_config.json").write_text(
        json.dumps(quant_config, indent=2),
        encoding="utf-8",
    )

    if args.export_quant_state:
        export_quant_state(model, args.output_dir / "qat_quant_state.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-grained QAT for BAAI/bge-base-en-v1.5."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    parser.add_argument(
        "--homogeneous-batches",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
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
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--act-group-size", type=int, default=128)
    parser.add_argument("--weight-block-size", type=int, default=128)
    parser.add_argument("--include-pooler", action="store_true")
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bake-qat-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--export-quant-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--data-smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    if args.data_smoke_test:
        dataset, batch_sampler, group_lengths = build_training_dataset(args)
        if group_lengths is not None:
            print(f"Training group lengths: {group_lengths}")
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
        first_batch = next(iter(dataloader))
        print(
            "Data smoke batch: "
            f"queries={len(first_batch['queries'])}, "
            f"positives={len(first_batch['positives'])}, "
            f"negatives={len(first_batch['negatives'])}"
        )
        print(f"First query: {first_batch['queries'][0][:160]}")
        print(f"First positive: {first_batch['positives'][0][:160]}")
        print(f"First negative: {first_batch['negatives'][0][:160]}")
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        local_files_only=args.local_files_only,
    )
    model = AutoModel.from_pretrained(
        args.model_dir,
        local_files_only=args.local_files_only,
    )

    replaced_modules = replace_linear_modules(
        model,
        act_bits=args.act_bits,
        weight_bits=args.weight_bits,
        act_group_size=args.act_group_size,
        weight_block_size=args.weight_block_size,
        include_pooler=args.include_pooler,
    )
    print(f"Replaced Linear modules: {len(replaced_modules)}")

    if args.freeze_embeddings and hasattr(model, "embeddings"):
        for parameter in model.embeddings.parameters():
            parameter.requires_grad_(False)

    model.to(device)

    if args.smoke_test:
        run_smoke_test(model, tokenizer, device, args)
        return 0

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

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_optimizer_steps = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        for batch_index, batch in enumerate(dataloader, start=1):
            loss = train_step(model, tokenizer, batch, device, args)
            scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()

            is_last_batch = batch_index == len(dataloader)
            should_step = (
                batch_index % args.gradient_accumulation_steps == 0 or is_last_batch
            )
            if should_step:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_optimizer_steps += 1

                if total_optimizer_steps % args.log_every == 0:
                    print(
                        f"epoch={epoch + 1} step={total_optimizer_steps} "
                        f"loss={loss.item():.6f}"
                    )

                if total_optimizer_steps >= args.max_steps:
                    break

        if total_optimizer_steps >= args.max_steps:
            break

    print(f"Finished optimizer steps: {total_optimizer_steps}")
    if args.save_model:
        save_outputs(model, tokenizer, replaced_modules, args)
        print(f"Saved QAT model to: {args.output_dir}")
    else:
        print("Skipped saving model because --no-save-model was set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
