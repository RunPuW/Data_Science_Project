"""BF16 dual-output HotpotQA baseline for probe_L10_vcr_uni.

This script evaluates both the final/L12 embedding and the L10 early-exit
embedding in one corpus pass. It is intentionally baseline-only: no QAT, no
ONNX, and no TensorRT path is used here.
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
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_hotpotqa import (  # noqa: E402
    DEFAULT_QUERY_PREFIX,
    compute_metrics,
    count_corpus,
    exact_search,
    iter_corpus,
    load_queries,
    read_qrels,
)


DEFAULT_MODEL_DIR = ROOT / "probe_L10_vcr_uni"
DEFAULT_HOTPOTQA_DIR = ROOT / "hotpotqa"
DEFAULT_CACHE_DIR = ROOT / "eval_cache"


class LinearLayerNormHead(nn.Sequential):
    def __init__(self, dim: int = 768) -> None:
        super().__init__(nn.Linear(dim, dim), nn.LayerNorm(dim))


def load_probe_head(path: Path, dim: int, device: torch.device) -> nn.Module:
    head = LinearLayerNormHead(dim)
    state = torch.load(path, map_location="cpu")
    missing, unexpected = head.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Invalid probe head {path}: missing={missing}, unexpected={unexpected}")
    return head.to(device).eval()


class ProbeDualEncoder:
    dim = 768

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.args = args
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
        self.final_hidden_index = self.model.config.num_hidden_layers
        self.l10_hidden_index = args.l10_hidden_index
        if not (1 <= self.l10_hidden_index <= self.model.config.num_hidden_layers):
            raise ValueError(
                f"l10_hidden_index must be within [1, {self.model.config.num_hidden_layers}], "
                f"got {self.l10_hidden_index}"
            )

        if args.no_probe_heads:
            args.final_head_mode = "none"
            args.l10_head_mode = "none"
        self.use_probe_heads = args.final_head_mode == "probe" or args.l10_head_mode == "probe"
        self.final_head: nn.Module | None = None
        self.l10_head: nn.Module | None = None
        if args.final_head_mode == "probe":
            self.final_head = load_probe_head(args.final_probe_head, self.dim, device)
        if args.l10_head_mode == "probe":
            self.l10_head = load_probe_head(args.l10_probe_head, self.dim, device)

    def _autocast(self) -> Any:
        if self.device.type != "cuda" or self.args.precision == "fp32":
            return torch.amp.autocast(device_type="cuda", enabled=False)
        dtype = torch.bfloat16 if self.args.precision == "bf16" else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.args.max_seq_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self._autocast():
            output = self.model(**encoded, output_hidden_states=True, return_dict=True)
            final_emb = output.hidden_states[self.final_hidden_index][:, 0]
            l10_emb = output.hidden_states[self.l10_hidden_index][:, 0]
            if self.final_head is not None:
                final_emb = self.final_head(final_emb)
            if self.l10_head is not None:
                l10_emb = self.l10_head(l10_emb)

        final_emb = F.normalize(final_emb.float(), p=2, dim=-1)
        l10_emb = F.normalize(l10_emb.float(), p=2, dim=-1)
        return (
            final_emb.cpu().numpy().astype(np.float16),
            l10_emb.cpu().numpy().astype(np.float16),
        )


def cache_paths(args: argparse.Namespace) -> dict[str, Path]:
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.cache_prefix
    return {
        "corpus_ids": args.cache_dir / f"{prefix}_corpus_ids.u64.memmap",
        "corpus_final": args.cache_dir / f"{prefix}_final_corpus_768_f16.memmap",
        "corpus_l10": args.cache_dir / f"{prefix}_l10_corpus_768_f16.memmap",
        "corpus_meta": args.cache_dir / f"{prefix}_corpus_meta.json",
        "query_final": args.cache_dir / f"{prefix}_final_query_768_f16.memmap",
        "query_l10": args.cache_dir / f"{prefix}_l10_query_768_f16.memmap",
        "query_meta": args.cache_dir / f"{prefix}_query_meta.json",
        "metrics": args.cache_dir / f"{prefix}_hotpotqa_{args.qrels_split}_metrics.json",
    }


def ensure_corpus_embeddings(
    args: argparse.Namespace,
    encoder: ProbeDualEncoder,
    paths: dict[str, Path],
) -> tuple[np.memmap, np.memmap, np.memmap, dict[str, Any]]:
    if (
        paths["corpus_meta"].exists()
        and paths["corpus_ids"].exists()
        and paths["corpus_final"].exists()
        and paths["corpus_l10"].exists()
        and not args.rebuild
    ):
        meta = json.loads(paths["corpus_meta"].read_text(encoding="utf-8"))
        ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(meta["count"],))
        final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="r", shape=(meta["count"], encoder.dim))
        l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="r", shape=(meta["count"], encoder.dim))
        print(f"Loaded corpus caches: {paths['corpus_final']} and {paths['corpus_l10']}")
        return ids, final, l10, meta

    corpus_path = args.hotpotqa_dir / "corpus.jsonl"
    count = count_corpus(corpus_path, args.limit_corpus)
    ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="w+", shape=(count,))
    final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
    l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))

    batch_ids: list[int] = []
    batch_texts: list[str] = []
    written = 0
    started = time.perf_counter()
    for doc_id, text in iter_corpus(corpus_path, args.limit_corpus):
        batch_ids.append(doc_id)
        batch_texts.append(text)
        if len(batch_texts) >= args.corpus_batch_size:
            final_batch, l10_batch = encoder.encode(batch_texts)
            end = written + len(batch_texts)
            ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
            final[written:end] = final_batch
            l10[written:end] = l10_batch
            written = end
            if written % args.log_every_docs < len(batch_texts):
                elapsed = time.perf_counter() - started
                print(f"Encoded corpus: {written}/{count} ({written / max(elapsed, 1e-9):.1f} docs/s)")
                ids.flush()
                final.flush()
                l10.flush()
            batch_ids.clear()
            batch_texts.clear()

    if batch_texts:
        final_batch, l10_batch = encoder.encode(batch_texts)
        end = written + len(batch_texts)
        ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
        final[written:end] = final_batch
        l10[written:end] = l10_batch
        written = end

    ids.flush()
    final.flush()
    l10.flush()
    meta = {
        "count": written,
        "dim": encoder.dim,
        "model_dir": str(args.model_dir),
        "encoder": "probe_l10_bf16_dual",
        "precision": args.precision,
        "max_seq_length": args.max_seq_length,
        "pooling": "cls",
        "use_probe_heads": encoder.use_probe_heads,
        "final_head_mode": args.final_head_mode,
        "l10_head_mode": args.l10_head_mode,
        "head_arch": "Linear(768,768)+LayerNorm(768)" if encoder.use_probe_heads else None,
        "final_hidden_index": encoder.final_hidden_index,
        "l10_hidden_index": encoder.l10_hidden_index,
        "l10_transformer_layer_zero_based": encoder.l10_hidden_index - 1,
        "final_probe_head": str(args.final_probe_head) if args.final_head_mode == "probe" else None,
        "l10_probe_head": str(args.l10_probe_head) if args.l10_head_mode == "probe" else None,
    }
    paths["corpus_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(written,))
    final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="r", shape=(written, encoder.dim))
    l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="r", shape=(written, encoder.dim))
    return ids, final, l10, meta


def ensure_query_embeddings(
    args: argparse.Namespace,
    encoder: ProbeDualEncoder,
    query_ids: list[str],
    query_texts: list[str],
    paths: dict[str, Path],
) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    if (
        paths["query_meta"].exists()
        and paths["query_final"].exists()
        and paths["query_l10"].exists()
        and not args.rebuild
    ):
        meta = json.loads(paths["query_meta"].read_text(encoding="utf-8"))
        final = np.memmap(paths["query_final"], dtype=np.float16, mode="r", shape=(meta["count"], encoder.dim))
        l10 = np.memmap(paths["query_l10"], dtype=np.float16, mode="r", shape=(meta["count"], encoder.dim))
        print(f"Loaded query caches: {paths['query_final']} and {paths['query_l10']}")
        return final, l10, meta

    count = len(query_ids)
    final = np.memmap(paths["query_final"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
    l10 = np.memmap(paths["query_l10"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
    started = time.perf_counter()
    for start in range(0, count, args.query_batch_size):
        end = min(start + args.query_batch_size, count)
        batch = [args.query_prefix + text for text in query_texts[start:end]]
        final_batch, l10_batch = encoder.encode(batch)
        final[start:end] = final_batch
        l10[start:end] = l10_batch
    final.flush()
    l10.flush()
    elapsed = time.perf_counter() - started
    meta = {
        "count": count,
        "dim": encoder.dim,
        "encoder": "probe_l10_bf16_dual",
        "query_ids": query_ids,
        "queries_per_second": count / max(elapsed, 1e-9),
        "max_seq_length": args.max_seq_length,
        "use_probe_heads": encoder.use_probe_heads,
        "final_head_mode": args.final_head_mode,
        "l10_head_mode": args.l10_head_mode,
        "l10_hidden_index": encoder.l10_hidden_index,
    }
    paths["query_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    final = np.memmap(paths["query_final"], dtype=np.float16, mode="r", shape=(count, encoder.dim))
    l10 = np.memmap(paths["query_l10"], dtype=np.float16, mode="r", shape=(count, encoder.dim))
    return final, l10, meta


def run_search(
    name: str,
    query_ids: list[str],
    query_emb: np.ndarray | np.memmap,
    corpus_emb: np.memmap,
    corpus_ids: np.memmap,
    qrels: dict[str, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    print(f"Running exact search for {name}")
    started = time.perf_counter()
    top_indices = exact_search(np.asarray(query_emb), corpus_emb, args.top_k, device, args)
    elapsed = time.perf_counter() - started
    top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
    metrics = compute_metrics(query_ids, top_doc_ids, qrels)
    return {
        "metrics": metrics,
        "exact_search": {
            "seconds": elapsed,
            "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
            "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", default="probe_l10_vcr_uni_bf16_dual")
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--l10-hidden-index", type=int, default=10)
    parser.add_argument("--final-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head.pt")
    parser.add_argument("--l10-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head_L10.pt")
    parser.add_argument("--final-head-mode", choices=("probe", "none"), default="probe")
    parser.add_argument("--l10-head-mode", choices=("probe", "none"), default="probe")
    parser.add_argument("--no-probe-heads", action="store_true")
    parser.add_argument("--corpus-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--limit-corpus", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--log-every-docs", type=int, default=100000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    encoder = ProbeDualEncoder(args, device)
    print(
        json.dumps(
            {
                "model_dir": str(args.model_dir),
                "max_seq_length": args.max_seq_length,
                "precision": args.precision,
                "use_probe_heads": encoder.use_probe_heads,
                "final_head_mode": args.final_head_mode,
                "l10_head_mode": args.l10_head_mode,
                "final_hidden_index": encoder.final_hidden_index,
                "l10_hidden_index": encoder.l10_hidden_index,
                "l10_transformer_layer_zero_based": encoder.l10_hidden_index - 1,
            },
            indent=2,
        )
    )

    paths = cache_paths(args)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, args.limit_queries)
    corpus_ids, corpus_final, corpus_l10, corpus_meta = ensure_corpus_embeddings(args, encoder, paths)
    query_final, query_l10, query_meta = ensure_query_embeddings(args, encoder, query_ids, query_texts, paths)

    payload: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "cache_prefix": args.cache_prefix,
        "paths": {key: str(value) for key, value in paths.items()},
        "corpus_meta": corpus_meta,
        "query_meta": {key: value for key, value in query_meta.items() if key != "query_ids"},
        "notes": [
            "BF16 baseline for probe_L10_vcr_uni.",
            "final uses hidden_states[12]; L10 uses hidden_states[10], i.e. encoder.layer.9 output.",
            f"Head modes: final={args.final_head_mode}, l10={args.l10_head_mode}.",
        ],
    }
    if not args.skip_search:
        payload["final"] = run_search(
            "final",
            query_ids,
            query_final,
            corpus_final,
            corpus_ids,
            qrels,
            args,
            device,
        )
        payload["l10"] = run_search(
            "l10",
            query_ids,
            query_l10,
            corpus_l10,
            corpus_ids,
            qrels,
            args,
            device,
        )
        print(json.dumps({"final": payload["final"], "l10": payload["l10"]}, indent=2))

    paths["metrics"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics/report: {paths['metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
