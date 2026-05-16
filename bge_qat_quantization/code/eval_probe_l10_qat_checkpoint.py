"""Dual-output HotpotQA eval for probe_L10 QAT checkpoints.

This script intentionally reconstructs the same TRTQATLinear wrapper structure
before loading a QAT checkpoint. Do not evaluate these checkpoints with a plain
AutoModel path, because the fake-quant buffers are part of the deployed model
state being validated.
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from eval_probe_l10_dual_baseline import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_HOTPOTQA_DIR,
    DEFAULT_MODEL_DIR,
    ProbeDualEncoder,
    cache_paths,
    ensure_query_embeddings,
    load_probe_head,
    run_search,
)
from eval_hotpotqa import DEFAULT_QUERY_PREFIX, count_corpus, iter_corpus, load_queries, read_qrels  # noqa: E402
from probe_l10_qat_smoke import parse_skip_layers, replace_linear_with_skip  # noqa: E402
from qat_bge_v6 import check_fake_quant_health, disable_observer, enable_fake_quant  # noqa: E402


class ProbeQATDualEncoder(ProbeDualEncoder):
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.args = args
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(args.base_model_dir, local_files_only=True).to(device)
        self.skip_layers = parse_skip_layers(args.skip_layers)
        self.replaced_linear_modules = replace_linear_with_skip(self.model, self.skip_layers)

        state_path = args.checkpoint_dir / "model.safetensors"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing QAT checkpoint state: {state_path}")
        state = load_file(str(state_path))
        load_result = self.model.load_state_dict(state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                f"Invalid QAT checkpoint load: missing={load_result.missing_keys}, "
                f"unexpected={load_result.unexpected_keys}"
            )
        enable_fake_quant(self.model)
        disable_observer(self.model)
        check_fake_quant_health(self.model)
        self.model.eval()

        self.final_hidden_index = self.model.config.num_hidden_layers
        self.l10_hidden_index = args.l10_hidden_index
        self.use_probe_heads = args.final_head_mode == "probe" or args.l10_head_mode == "probe"
        self.final_head = None
        self.l10_head = None
        if args.final_head_mode == "probe":
            self.final_head = load_probe_head(args.final_probe_head, self.dim, device)
        if args.l10_head_mode == "probe":
            self.l10_head = load_probe_head(args.l10_probe_head, self.dim, device)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> tuple[Any, Any]:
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
        return final_emb.cpu().numpy().astype("float16"), l10_emb.cpu().numpy().astype("float16")


def count_contiguous_written_ids(ids_path: Path, count: int) -> int:
    if not ids_path.exists() or ids_path.stat().st_size != count * np.dtype(np.uint64).itemsize:
        return 0
    ids = np.memmap(ids_path, dtype=np.uint64, mode="r", shape=(count,))
    chunk = 100_000
    for start in range(0, count, chunk):
        block = np.asarray(ids[start : min(start + chunk, count)])
        zeros = np.nonzero(block == 0)[0]
        if zeros.size:
            return start + int(zeros[0])
    return count


def ensure_qat_corpus_embeddings(
    args: argparse.Namespace,
    encoder: ProbeQATDualEncoder,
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
    expected_ids_bytes = count * np.dtype(np.uint64).itemsize
    expected_emb_bytes = count * encoder.dim * np.dtype(np.float16).itemsize
    can_resume = (
        not args.rebuild
        and paths["corpus_ids"].exists()
        and paths["corpus_final"].exists()
        and paths["corpus_l10"].exists()
        and paths["corpus_ids"].stat().st_size == expected_ids_bytes
        and paths["corpus_final"].stat().st_size == expected_emb_bytes
        and paths["corpus_l10"].stat().st_size == expected_emb_bytes
    )

    if can_resume:
        written = count_contiguous_written_ids(paths["corpus_ids"], count)
        if args.resume_rewind_docs > 0 and written > 0:
            rewind_to = max(0, written - args.resume_rewind_docs)
            rewind_to = (rewind_to // args.corpus_batch_size) * args.corpus_batch_size
            print(f"Rewinding partial resume from doc {written} to {rewind_to} for safety")
            written = rewind_to
        ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r+", shape=(count,))
        final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="r+", shape=(count, encoder.dim))
        l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="r+", shape=(count, encoder.dim))
        if written < count:
            ids[written:] = 0
            ids.flush()
        print(f"Resuming partial corpus cache at doc {written}/{count}")
    else:
        written = 0
        ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="w+", shape=(count,))
        final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
        l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
        print(f"Creating new corpus cache for {count} docs")
    resume_start = written

    batch_ids: list[int] = []
    batch_texts: list[str] = []
    seen = 0
    started = time.perf_counter()
    for doc_id, text in iter_corpus(corpus_path, args.limit_corpus):
        if seen < written:
            seen += 1
            continue
        batch_ids.append(doc_id)
        batch_texts.append(text)
        if len(batch_texts) >= args.corpus_batch_size:
            final_batch, l10_batch = encoder.encode(batch_texts)
            end = written + len(batch_texts)
            ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
            final[written:end] = final_batch
            l10[written:end] = l10_batch
            written = end
            seen = written
            if written % args.log_every_docs < len(batch_texts):
                elapsed = time.perf_counter() - started
                print(f"Encoded corpus: {written}/{count} ({(written - resume_start) / max(elapsed, 1e-9):.1f} resumed docs/s)")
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
        "encoder": "probe_l10_qat_fakequant_dual",
        "base_model_dir": str(args.base_model_dir),
        "checkpoint_dir": str(args.checkpoint_dir),
        "skip_layers": sorted(encoder.skip_layers),
        "replaced_linear_modules": len(encoder.replaced_linear_modules),
        "precision": args.precision,
        "max_seq_length": args.max_seq_length,
        "pooling": "cls",
        "final_head_mode": args.final_head_mode,
        "l10_head_mode": args.l10_head_mode,
        "final_hidden_index": encoder.final_hidden_index,
        "l10_hidden_index": encoder.l10_hidden_index,
        "l10_transformer_layer_zero_based": encoder.l10_hidden_index - 1,
        "l10_probe_head": str(args.l10_probe_head) if args.l10_head_mode == "probe" else None,
        "resumed_from_partial_cache": can_resume,
    }
    paths["corpus_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(written,))
    final = np.memmap(paths["corpus_final"], dtype=np.float16, mode="r", shape=(written, encoder.dim))
    l10 = np.memmap(paths["corpus_l10"], dtype=np.float16, mode="r", shape=(written, encoder.dim))
    return ids, final, l10, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--skip-layers", default="2,8,9")
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", default="probe_l10_qat_v6_top3_1000")
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--l10-hidden-index", type=int, default=10)
    parser.add_argument("--final-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head.pt")
    parser.add_argument("--l10-probe-head", type=Path, default=DEFAULT_MODEL_DIR / "probe_head_L10.pt")
    parser.add_argument("--final-head-mode", choices=("probe", "none"), default="none")
    parser.add_argument("--l10-head-mode", choices=("probe", "none"), default="probe")
    parser.add_argument("--corpus-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--search-query-chunk-size", type=int, default=128)
    parser.add_argument("--search-corpus-chunk-size", type=int, default=65536)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--limit-corpus", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--resume-rewind-docs", type=int, default=2048)
    parser.add_argument("--log-every-docs", type=int, default=100000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # Reused cache helpers expect args.model_dir for metadata. Keep the value as
    # the checkpoint path so generated caches cannot be mistaken for BF16 base.
    args.model_dir = args.checkpoint_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    encoder = ProbeQATDualEncoder(args, device)
    print(
        json.dumps(
            {
                "base_model_dir": str(args.base_model_dir),
                "checkpoint_dir": str(args.checkpoint_dir),
                "skip_layers": sorted(encoder.skip_layers),
                "replaced_linear_modules": len(encoder.replaced_linear_modules),
                "max_seq_length": args.max_seq_length,
                "precision": args.precision,
                "final_head_mode": args.final_head_mode,
                "l10_head_mode": args.l10_head_mode,
                "final_hidden_index": encoder.final_hidden_index,
                "l10_hidden_index": encoder.l10_hidden_index,
            },
            indent=2,
        )
    )

    paths = cache_paths(args)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, args.limit_queries)
    corpus_ids, corpus_final, corpus_l10, corpus_meta = ensure_qat_corpus_embeddings(args, encoder, paths)
    query_final, query_l10, query_meta = ensure_query_embeddings(args, encoder, query_ids, query_texts, paths)

    payload: dict[str, Any] = {
        "base_model_dir": str(args.base_model_dir),
        "checkpoint_dir": str(args.checkpoint_dir),
        "cache_prefix": args.cache_prefix,
        "paths": {key: str(value) for key, value in paths.items()},
        "corpus_meta": corpus_meta,
        "query_meta": {key: value for key, value in query_meta.items() if key != "query_ids"},
        "skip_layers": sorted(encoder.skip_layers),
        "replaced_linear_modules": len(encoder.replaced_linear_modules),
        "notes": [
            "QAT fake-quant checkpoint evaluation for probe_L10_vcr_uni.",
            "Model was reconstructed with TRTQATLinear wrappers before loading model.safetensors.",
            "final uses raw hidden_states[12]; L10 uses hidden_states[10] plus frozen probe_head_L10.pt.",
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
