"""HotpotQA encoding + quality evaluation for v3 INT8 QDQ models.

This script fills the v3 runbook gap:
  * generate corpus/query embedding memmaps for v3-core/v3-full
  * run full HotpotQA exact-search quality gates (G8)
  * produce the files consumed by benchmark_mrl_retrieval_v3.py

Preferred deployment-faithful encoder:
  --encoder onnx_trt_int8 --onnx-path <QDQ ONNX>

The PyTorch v3 fake-quant encoder is available only for debugging and is
reported explicitly as fake-quant, not deployment INT8.
"""
from __future__ import annotations

import argparse
import json
import os
import site
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from eval_hotpotqa import (
    DEFAULT_QUERY_PREFIX,
    compute_metrics,
    count_corpus,
    exact_search,
    iter_corpus,
    load_queries,
    read_qrels,
)


DEFAULT_BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")


def add_runtime_dll_paths() -> None:
    try:
        import torch as _torch

        torch_lib = Path(_torch.__file__).parent / "lib"
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass

    for site_dir in site.getsitepackages():
        trt_libs = Path(site_dir) / "tensorrt_libs"
        if trt_libs.exists():
            os.environ["PATH"] = str(trt_libs) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(trt_libs))


class Encoder:
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class OnnxEncoder(Encoder):
    def __init__(self, args: argparse.Namespace) -> None:
        add_runtime_dll_paths()
        import onnxruntime as ort

        if not args.onnx_path or not args.onnx_path.exists():
            raise FileNotFoundError(args.onnx_path)
        if "TensorrtExecutionProvider" not in ort.get_available_providers() and args.encoder == "onnx_trt_int8":
            raise RuntimeError("TensorRT EP is unavailable; refusing to silently fall back.")

        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.max_seq_length = args.max_seq_length
        self.dim = args.dim
        args.engine_cache_dir.mkdir(parents=True, exist_ok=True)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if args.encoder == "onnx_trt_int8":
            providers: list[Any] = [
                (
                    "TensorrtExecutionProvider",
                    {
                        "device_id": 0,
                        "trt_fp16_enable": True,
                        "trt_int8_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(args.engine_cache_dir),
                        "trt_timing_cache_enable": True,
                        "trt_profile_min_shapes": f"input_ids:1x{args.max_seq_length},attention_mask:1x{args.max_seq_length},token_type_ids:1x{args.max_seq_length}",
                        "trt_profile_opt_shapes": f"input_ids:32x{args.max_seq_length},attention_mask:32x{args.max_seq_length},token_type_ids:32x{args.max_seq_length}",
                        "trt_profile_max_shapes": f"input_ids:128x{args.max_seq_length},attention_mask:128x{args.max_seq_length},token_type_ids:128x{args.max_seq_length}",
                    },
                ),
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
        else:
            providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(args.onnx_path), sess_options, providers=providers)
        print(f"ORT providers for encoding: {self.session.get_providers()}")

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="np",
        )
        inputs = {
            item.name: encoded[item.name].astype(np.int64)
            for item in self.session.get_inputs()
            if item.name in encoded
        }
        output = self.session.run(None, inputs)[0]
        return output.astype(np.float16)


class PyTorchV3FakeQuantEncoder(Encoder):
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from qat_bge_v3 import (
            disable_observer,
            enable_fake_quant,
            make_trt_qconfig,
            replace_linear_with_v3_qat,
            set_qat_phase,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.max_seq_length = args.max_seq_length
        self.device = device
        self.dim = args.dim
        model = AutoModel.from_pretrained(args.model_dir, local_files_only=True)
        replaced = replace_linear_with_v3_qat(model, make_trt_qconfig())
        set_qat_phase(model, 3)
        ckpt_path = args.model_dir / "model.safetensors"
        if ckpt_path.exists():
            from safetensors.torch import load_file

            state = load_file(str(ckpt_path))
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"Loaded v3 fake-quant checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        print(f"PyTorch v3 fake-quant modules: {len(replaced)}")
        disable_observer(model)
        enable_fake_quant(model)
        self.model = model.to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            output = self.model(**encoded)
            emb = output.last_hidden_state[:, 0]
        return F.normalize(emb.float(), p=2, dim=-1).cpu().numpy().astype(np.float16)


def build_encoder(args: argparse.Namespace, device: torch.device) -> Encoder:
    if args.encoder in {"onnx_trt_int8", "onnx_cuda"}:
        return OnnxEncoder(args)
    if args.encoder == "pytorch_v3_fakequant":
        return PyTorchV3FakeQuantEncoder(args, device)
    raise ValueError(args.encoder)


def cache_paths(args: argparse.Namespace) -> dict[str, Path]:
    prefix = args.cache_prefix
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    return {
        "corpus_emb": args.cache_dir / f"{prefix}_corpus_768_f16.memmap",
        "corpus_ids": args.cache_dir / f"{prefix}_corpus_ids.u64.memmap",
        "corpus_meta": args.cache_dir / f"{prefix}_corpus_meta.json",
        "query_emb": args.cache_dir / f"{prefix}_query_768_f16.memmap",
        "query_meta": args.cache_dir / f"{prefix}_query_meta.json",
        "metrics": args.cache_dir / f"{prefix}_hotpotqa_{args.qrels_split}_metrics.json",
    }


def ensure_corpus_embeddings(args: argparse.Namespace, encoder: Encoder, paths: dict[str, Path]) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    if paths["corpus_meta"].exists() and paths["corpus_emb"].exists() and paths["corpus_ids"].exists() and not args.rebuild:
        meta = json.loads(paths["corpus_meta"].read_text(encoding="utf-8"))
        emb = np.memmap(paths["corpus_emb"], dtype=np.float16, mode="r", shape=(meta["count"], meta["dim"]))
        ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(meta["count"],))
        print(f"Loaded corpus cache: {paths['corpus_emb']}")
        return emb, ids, meta

    corpus_path = args.hotpotqa_dir / "corpus.jsonl"
    count = count_corpus(corpus_path, args.limit_corpus)
    emb = np.memmap(paths["corpus_emb"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
    ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="w+", shape=(count,))
    batch_ids: list[int] = []
    batch_texts: list[str] = []
    written = 0
    started = time.perf_counter()
    for doc_id, text in iter_corpus(corpus_path, args.limit_corpus):
        batch_ids.append(doc_id)
        batch_texts.append(text)
        if len(batch_texts) >= args.corpus_batch_size:
            encoded = encoder.encode(batch_texts)
            end = written + len(batch_texts)
            emb[written:end] = encoded
            ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
            written = end
            if written % args.log_every_docs < len(batch_texts):
                elapsed = time.perf_counter() - started
                print(f"Encoded corpus: {written}/{count} ({written / max(elapsed, 1e-9):.1f} docs/s)")
            batch_ids.clear()
            batch_texts.clear()
    if batch_texts:
        encoded = encoder.encode(batch_texts)
        end = written + len(batch_texts)
        emb[written:end] = encoded
        ids[written:end] = np.asarray(batch_ids, dtype=np.uint64)
        written = end
    emb.flush()
    ids.flush()
    meta = {
        "count": written,
        "dim": encoder.dim,
        "encoder": args.encoder,
        "onnx_path": str(args.onnx_path) if args.onnx_path else None,
        "model_dir": str(args.model_dir),
        "max_seq_length": args.max_seq_length,
    }
    paths["corpus_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emb = np.memmap(paths["corpus_emb"], dtype=np.float16, mode="r", shape=(written, encoder.dim))
    ids = np.memmap(paths["corpus_ids"], dtype=np.uint64, mode="r", shape=(written,))
    return emb, ids, meta


def ensure_query_embeddings(
    args: argparse.Namespace,
    encoder: Encoder,
    query_ids: list[str],
    query_texts: list[str],
    paths: dict[str, Path],
) -> tuple[np.memmap, dict[str, Any]]:
    if paths["query_meta"].exists() and paths["query_emb"].exists() and not args.rebuild:
        meta = json.loads(paths["query_meta"].read_text(encoding="utf-8"))
        emb = np.memmap(paths["query_emb"], dtype=np.float16, mode="r", shape=(meta["count"], meta["dim"]))
        print(f"Loaded query cache: {paths['query_emb']}")
        return emb, meta

    count = len(query_ids)
    emb = np.memmap(paths["query_emb"], dtype=np.float16, mode="w+", shape=(count, encoder.dim))
    started = time.perf_counter()
    for start in range(0, count, args.query_batch_size):
        end = min(start + args.query_batch_size, count)
        batch = [args.query_prefix + text for text in query_texts[start:end]]
        emb[start:end] = encoder.encode(batch)
    emb.flush()
    elapsed = time.perf_counter() - started
    meta = {
        "count": count,
        "dim": encoder.dim,
        "encoder": args.encoder,
        "onnx_path": str(args.onnx_path) if args.onnx_path else None,
        "query_ids": query_ids,
        "queries_per_second": count / max(elapsed, 1e-9),
    }
    paths["query_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emb = np.memmap(paths["query_emb"], dtype=np.float16, mode="r", shape=(count, encoder.dim))
    return emb, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode/evaluate HotpotQA with v3 INT8 QDQ.")
    parser.add_argument("--encoder", choices=("onnx_trt_int8", "onnx_cuda", "pytorch_v3_fakequant"), default="onnx_trt_int8")
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", required=True)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--engine-cache-dir", type=Path, default=Path(r"F:\bge_qat\eval_cache\v3_eval_trt_cache"))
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

    encoder = build_encoder(args, device)
    paths = cache_paths(args)
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    query_ids, query_texts = load_queries(args.hotpotqa_dir / "queries.jsonl", qrels, args.limit_queries)
    corpus_emb, corpus_ids, corpus_meta = ensure_corpus_embeddings(args, encoder, paths)
    query_emb, query_meta = ensure_query_embeddings(args, encoder, query_ids, query_texts, paths)

    payload: dict[str, Any] = {
        "encoder": args.encoder,
        "onnx_path": str(args.onnx_path) if args.onnx_path else None,
        "model_dir": str(args.model_dir),
        "cache_prefix": args.cache_prefix,
        "paths": {key: str(value) for key, value in paths.items()},
        "corpus_meta": corpus_meta,
        "query_meta": {k: v for k, v in query_meta.items() if k != "query_ids"},
    }

    if not args.skip_search:
        started = time.perf_counter()
        top_indices = exact_search(np.asarray(query_emb), corpus_emb, args.top_k, device, args)
        elapsed = time.perf_counter() - started
        top_doc_ids = np.asarray(corpus_ids[top_indices], dtype=np.uint64)
        metrics = compute_metrics(query_ids, top_doc_ids, qrels)
        payload["exact_search"] = {
            "seconds": elapsed,
            "queries_per_second": len(query_ids) / max(elapsed, 1e-9),
            "ms_per_query": elapsed * 1000.0 / max(len(query_ids), 1),
        }
        payload["metrics"] = metrics
        print(json.dumps({"metrics": metrics, "exact_search": payload["exact_search"]}, indent=2))

    paths["metrics"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics/report: {paths['metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
