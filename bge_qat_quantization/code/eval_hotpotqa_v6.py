"""HotpotQA encoding + quality evaluation for v6 INT8 QDQ models.
"""
from __future__ import annotations

import argparse
import json
import os
import site
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

def setup_dll_paths() -> None:
    paths = [
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\tensorrt_libs",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\onnxruntime\capi",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\torch\lib",
        r"D:\Anaconda2025\envs\ESE\Library\bin",
    ]
    for item in paths:
        if os.path.exists(item):
            os.environ["PATH"] = item + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(item)
                except OSError:
                    pass

setup_dll_paths()
import onnxruntime as ort  # noqa: E402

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
DEFAULT_ONNX_QDQ = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx")
DEFAULT_HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
DEFAULT_CACHE_DIR = Path(r"F:\bge_qat\eval_cache")
DEFAULT_ENGINE_CACHE_DIR = DEFAULT_CACHE_DIR / "v6_full_hotpotqa_trt_cache"

class Encoder:
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

class PyTorchV6FakeQuantEncoder(Encoder):
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from qat_bge_v6 import (
            disable_observer,
            enable_fake_quant,
            make_trt_qconfig,
            replace_linear_with_trt_qat,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.max_seq_length = args.max_seq_length
        self.device = device
        self.dim = args.dim
        model = AutoModel.from_pretrained(args.model_dir, local_files_only=True)
        replaced = replace_linear_with_trt_qat(model, make_trt_qconfig())
        
        ckpt_path = args.model_dir / "model.safetensors"
        if ckpt_path.exists():
            from safetensors.torch import load_file
            state = load_file(str(ckpt_path))
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"Loaded v6 fake-quant checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        print(f"PyTorch v6 fake-quant modules: {len(replaced)}")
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


class OnnxQDQEncoder(Encoder):
    def __init__(self, args: argparse.Namespace, mode: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.max_seq_length = args.max_seq_length
        self.dim = args.dim
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if mode == "onnx_qdq_cuda":
            providers: list[Any] = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        elif mode == "onnx_qdq_trt":
            args.engine_cache_dir.mkdir(parents=True, exist_ok=True)
            profile_batch = args.trt_profile_batch_size
            shape_min = (
                f"input_ids:1x{args.max_seq_length},"
                f"attention_mask:1x{args.max_seq_length},"
                f"token_type_ids:1x{args.max_seq_length}"
            )
            shape_opt = (
                f"input_ids:{profile_batch}x{args.max_seq_length},"
                f"attention_mask:{profile_batch}x{args.max_seq_length},"
                f"token_type_ids:{profile_batch}x{args.max_seq_length}"
            )
            trt_options = {
                "device_id": 0,
                "trt_fp16_enable": True,
                "trt_int8_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(args.engine_cache_dir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(args.engine_cache_dir),
                "trt_profile_min_shapes": shape_min,
                "trt_profile_opt_shapes": shape_opt,
                "trt_profile_max_shapes": shape_opt,
            }
            providers = [
                ("TensorrtExecutionProvider", trt_options),
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(mode)

        self.session = ort.InferenceSession(str(args.onnx_qdq), opts, providers=providers)
        self.providers = self.session.get_providers()
        print(f"ONNX session providers for {mode}: {self.providers}")
        if mode == "onnx_qdq_trt" and "TensorrtExecutionProvider" not in self.providers:
            raise RuntimeError(f"TensorRT EP not registered: {self.providers}")

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="np",
        )
        inputs = {inp.name: encoded[inp.name].astype(np.int64) for inp in self.session.get_inputs()}
        emb = self.session.run(None, inputs)[0].astype(np.float32)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norm, 1e-12)
        return emb.astype(np.float16)


def build_encoder(args: argparse.Namespace, device: torch.device) -> Encoder:
    if args.encoder == "pytorch_v6_fakequant":
        return PyTorchV6FakeQuantEncoder(args, device)
    if args.encoder in {"onnx_qdq_cuda", "onnx_qdq_trt"}:
        return OnnxQDQEncoder(args, args.encoder)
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
                emb.flush()
                ids.flush()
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
        "model_dir": str(args.model_dir),
        "onnx_qdq": str(args.onnx_qdq) if args.encoder.startswith("onnx_") else None,
        "engine_cache_dir": str(args.engine_cache_dir) if args.encoder == "onnx_qdq_trt" else None,
        "trt_profile_batch_size": args.trt_profile_batch_size if args.encoder == "onnx_qdq_trt" else None,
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
        "query_ids": query_ids,
        "queries_per_second": count / max(elapsed, 1e-9),
    }
    paths["query_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emb = np.memmap(paths["query_emb"], dtype=np.float16, mode="r", shape=(count, encoder.dim))
    return emb, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=("pytorch_v6_fakequant", "onnx_qdq_cuda", "onnx_qdq_trt"), default="pytorch_v6_fakequant")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--onnx-qdq", type=Path, default=DEFAULT_ONNX_QDQ)
    parser.add_argument("--engine-cache-dir", type=Path, default=DEFAULT_ENGINE_CACHE_DIR)
    parser.add_argument("--trt-profile-batch-size", type=int, default=None)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-prefix", required=True)
    parser.add_argument("--qrels-split", choices=("dev", "test", "train"), default="test")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=768)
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
    if args.trt_profile_batch_size is None:
        args.trt_profile_batch_size = max(args.corpus_batch_size, args.query_batch_size)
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
