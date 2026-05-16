"""Validate exported v6 ONNX/TensorRT quality against PyTorch fake-quant.

Phase B checks whether the deployed INT8 path remains close to the original
BF16/FP32 BGE embedding space.  It does not benchmark speed and it does not
treat provider registration alone as success.  The main comparison is:

- PyTorch BF16/FP32 base -> ONNX QDQ TensorRT: actual deployment quality loss.

PyTorch fakequant comparisons can still be enabled as diagnostics, but they are
not the primary gate because fake quant is not an exact hardware INT8 proxy.

The script uses a HotpotQA text subset and reports embedding cosine, sampled
query-doc similarity correlation, and top-10 ranking overlap.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import site
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


ROOT = Path(r"F:\bge_qat")
DEFAULT_BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_V6_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000")
DEFAULT_ONNX = DEFAULT_V6_MODEL / "onnx" / "model_qdq_sim.onnx"
DEFAULT_HOTPOTQA = ROOT / "hotpotqa"
DEFAULT_OUT_DIR = ROOT / "eval_cache" / "export_quality_v6"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

LEGACY_DIR = ROOT / "legacy_experiments"
if LEGACY_DIR.exists() and str(LEGACY_DIR) not in sys.path:
    sys.path.append(str(LEGACY_DIR))


def setup_dll_paths() -> None:
    paths: list[str] = [
        r"D:\Program Files\Bin\win64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
    ]
    try:
        import torch as _torch

        paths.append(str(Path(_torch.__file__).parent / "lib"))
    except Exception:
        pass
    for site_dir in site.getsitepackages():
        paths.append(str(Path(site_dir) / "tensorrt_libs"))
        paths.append(str(Path(site_dir) / "onnxruntime" / "capi"))
    for path in paths:
        if os.path.exists(path):
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(path)
                except Exception:
                    pass


setup_dll_paths()
import onnxruntime as ort  # noqa: E402


class TextEncoder:
    name: str
    providers: list[str] | None = None

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        raise NotImplementedError


class PyTorchBaseEncoder(TextEncoder):
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.name = "pytorch_base_bf16"
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(args.base_model_dir, local_files_only=True).to(device).eval()
        self.device = device
        self.max_seq_length = args.max_seq_length
        self.use_autocast = args.pytorch_autocast

    @torch.inference_mode()
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        batch = [QUERY_PREFIX + text for text in texts] if is_query else texts
        encoded = self.tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda" and self.use_autocast,
        ):
            out = self.model(**encoded)
            emb = out.last_hidden_state[:, 0]
        return F.normalize(emb.float(), dim=-1).cpu().numpy().astype(np.float32)


class PyTorchV6FakeQuantEncoder(TextEncoder):
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from qat_bge_v6 import (
            disable_observer,
            enable_fake_quant,
            make_trt_qconfig,
            replace_linear_with_trt_qat,
        )

        self.name = "pytorch_v6_fakequant"
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        model = AutoModel.from_pretrained(args.v6_model_dir, local_files_only=True)
        replaced = replace_linear_with_trt_qat(model, make_trt_qconfig())
        ckpt_path = args.v6_model_dir / "model.safetensors"
        if ckpt_path.exists():
            from safetensors.torch import load_file

            missing, unexpected = model.load_state_dict(load_file(str(ckpt_path)), strict=False)
            print(f"Loaded v6 checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        print(f"PyTorch fakequant Linear modules: {len(replaced)}")
        disable_observer(model)
        enable_fake_quant(model)
        self.model = model.to(device).eval()
        self.device = device
        self.max_seq_length = args.max_seq_length
        self.use_autocast = args.pytorch_autocast

    @torch.inference_mode()
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        batch = [QUERY_PREFIX + text for text in texts] if is_query else texts
        encoded = self.tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda" and self.use_autocast,
        ):
            out = self.model(**encoded)
            emb = out.last_hidden_state[:, 0]
        return F.normalize(emb.float(), dim=-1).cpu().numpy().astype(np.float32)


class OnnxQDQEncoder(TextEncoder):
    def __init__(self, args: argparse.Namespace, mode: str) -> None:
        self.name = mode
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        self.max_seq_length = args.max_seq_length
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if mode == "onnx_qdq_cuda":
            providers: list[Any] = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        elif mode == "onnx_qdq_trt":
            cache_dir = args.output_dir / "trt_engine_cache" / f"b{args.batch_size}_s{args.max_seq_length}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            shape_min = f"input_ids:1x{args.max_seq_length},attention_mask:1x{args.max_seq_length},token_type_ids:1x{args.max_seq_length}"
            shape_opt = f"input_ids:{args.batch_size}x{args.max_seq_length},attention_mask:{args.batch_size}x{args.max_seq_length},token_type_ids:{args.batch_size}x{args.max_seq_length}"
            shape_max = shape_opt
            trt_options = {
                "device_id": 0,
                "trt_fp16_enable": True,
                "trt_int8_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache_dir),
                "trt_profile_min_shapes": shape_min,
                "trt_profile_opt_shapes": shape_opt,
                "trt_profile_max_shapes": shape_max,
            }
            providers = [
                ("TensorrtExecutionProvider", trt_options),
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(mode)
        self.session = ort.InferenceSession(str(args.onnx_qdq), sess_options=opts, providers=providers)
        self.providers = self.session.get_providers()
        if mode == "onnx_qdq_trt" and "TensorrtExecutionProvider" not in self.providers:
            raise RuntimeError(f"TensorRT EP not registered: {self.providers}")

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        batch = [QUERY_PREFIX + text for text in texts] if is_query else texts
        encoded = self.tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="np",
        )
        inputs = {inp.name: encoded[inp.name].astype(np.int64) for inp in self.session.get_inputs()}
        emb = self.session.run(None, inputs)[0].astype(np.float32)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.maximum(norm, 1e-12)


def read_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        header = next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, docid, score = parts[:3]
            try:
                if float(score) <= 0:
                    continue
            except ValueError:
                continue
            qrels.setdefault(qid, set()).add(docid)
    return qrels


def read_jsonl_limited(path: Path, limit: int | None = None):
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            if line.strip():
                yield json.loads(line)


def load_hotpotqa_subset(args: argparse.Namespace) -> tuple[list[str], list[str], list[str], list[str], dict[str, Any]]:
    qrels = read_qrels(args.hotpotqa_dir / "qrels" / f"{args.qrels_split}.tsv")
    queries: list[tuple[str, str]] = []
    for row in read_jsonl_limited(args.hotpotqa_dir / "queries.jsonl"):
        qid = str(row["_id"])
        if qid in qrels:
            queries.append((qid, row["text"]))
        if len(queries) >= args.limit_queries:
            break

    needed_relevant = {docid for qid, _ in queries for docid in qrels.get(qid, set())}
    docs: dict[str, str] = {}
    found_relevant: set[str] = set()
    scanned = 0
    for row in read_jsonl_limited(args.hotpotqa_dir / "corpus.jsonl", args.max_corpus_scan):
        scanned += 1
        docid = str(row["_id"])
        text = (row.get("title", "") + " " + row.get("text", "")).strip()
        if len(docs) < args.limit_docs or docid in needed_relevant:
            docs[docid] = text
        if docid in needed_relevant:
            found_relevant.add(docid)
        if len(docs) >= args.limit_docs and found_relevant >= needed_relevant:
            break

    doc_items = list(docs.items())[: args.limit_docs]
    qids = [qid for qid, _ in queries]
    qtexts = [text for _, text in queries]
    docids = [docid for docid, _ in doc_items]
    doctexts = [text for _, text in doc_items]
    meta = {
        "qrels_split": args.qrels_split,
        "queries": len(qids),
        "docs": len(docids),
        "needed_relevant_docs": len(needed_relevant),
        "found_relevant_docs": len(found_relevant),
        "corpus_rows_scanned": scanned,
    }
    return qids, qtexts, docids, doctexts, meta


def encode_all(encoder: TextEncoder, texts: list[str], is_query: bool, batch_size: int) -> np.ndarray:
    outputs: list[np.ndarray] = []
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        outputs.append(encoder.encode(texts[start : start + batch_size], is_query=is_query))
    emb = np.concatenate(outputs, axis=0)
    elapsed = time.perf_counter() - started
    print(f"{encoder.name}: encoded {len(texts)} {'queries' if is_query else 'docs'} in {elapsed:.2f}s")
    return emb.astype(np.float32)


def cosine_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    sims = np.sum(a * b, axis=1)
    return {
        "mean": float(np.mean(sims)),
        "p1": float(np.percentile(sims, 1)),
        "p5": float(np.percentile(sims, 5)),
        "min": float(np.min(sims)),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a -= np.mean(a)
    b -= np.mean(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, 1e-12))


def rankdata_no_ties(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def compare_rankings(
    ref_q: np.ndarray,
    ref_d: np.ndarray,
    other_q: np.ndarray,
    other_d: np.ndarray,
    rng: np.random.Generator,
    sim_pairs: int,
) -> dict[str, float]:
    ref_sim = ref_q @ ref_d.T
    other_sim = other_q @ other_d.T
    q_count, d_count = ref_sim.shape
    total = q_count * d_count
    sample = min(sim_pairs, total)
    flat_idx = rng.choice(total, size=sample, replace=False)
    ref_vals = ref_sim.reshape(-1)[flat_idx]
    other_vals = other_sim.reshape(-1)[flat_idx]
    ref_top10 = topk_indices(ref_sim, 10)
    other_top10 = topk_indices(other_sim, 10)
    overlaps = []
    for a, b in zip(ref_top10, other_top10):
        overlaps.append(len(set(a.tolist()) & set(b.tolist())) / max(len(a), 1))
    return {
        "sim_pearson": pearson(ref_vals, other_vals),
        "sim_spearman": pearson(rankdata_no_ties(ref_vals), rankdata_no_ties(other_vals)),
        "top10_overlap_mean": float(np.mean(overlaps)),
        "top10_overlap_p5": float(np.percentile(overlaps, 5)),
    }


def build_encoder(name: str, args: argparse.Namespace, device: torch.device) -> TextEncoder:
    if name == "pytorch_base_bf16":
        return PyTorchBaseEncoder(args, device)
    if name == "pytorch_v6_fakequant":
        return PyTorchV6FakeQuantEncoder(args, device)
    if name in {"onnx_qdq_cuda", "onnx_qdq_trt"}:
        return OnnxQDQEncoder(args, name)
    raise ValueError(name)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = ["# v6 Export Quality Validation", ""]
    lines.append("This is Phase B evidence: exported ONNX/TensorRT quality, not speed.")
    lines.append("")
    lines.append("## Dataset Subset")
    lines.append("")
    for key, value in report["dataset"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Providers")
    lines.append("")
    for name, providers in report["providers"].items():
        lines.append(f"- {name}: `{providers}`")
    lines.append("")
    ref_name = report["reference_encoder"]
    lines.append(f"## Comparisons vs {ref_name}")
    lines.append("")
    lines.append("| Compared encoder | Query cos mean/p1 | Doc cos mean/p1 | Pearson | Spearman | Top10 overlap mean/p5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, item in report["comparisons_vs_reference"].items():
        qc = item["query_cosine"]
        dc = item["doc_cosine"]
        rk = item["ranking"]
        lines.append(
            f"| {name} | {qc['mean']:.6f}/{qc['p1']:.6f} | {dc['mean']:.6f}/{dc['p1']:.6f} | "
            f"{rk['sim_pearson']:.6f} | {rk['sim_spearman']:.6f} | "
            f"{rk['top10_overlap_mean']:.4f}/{rk['top10_overlap_p5']:.4f} |"
        )
    lines.append("")
    lines.append("## Phase B Gate")
    lines.append("")
    gate = report["phase_b_gate"]
    lines.append(f"- Reference: `{gate['reference_encoder']}`")
    lines.append(f"- Mean cosine threshold: `{gate['mean_cosine_threshold']}`")
    lines.append(f"- Primary deployed encoder: `{gate['primary_deployed_encoder']}`")
    lines.append(f"- Result: `{gate['status']}`")
    lines.append(f"- Query mean/doc mean: `{gate.get('query_mean')}` / `{gate.get('doc_mean')}`")
    if "onnx_cuda_vs_trt" in report:
        lines.append("")
        lines.append("## ONNX CUDA vs ONNX TensorRT")
        item = report["onnx_cuda_vs_trt"]
        lines.append("")
        lines.append(
            f"- Query cosine mean/p1: `{item['query_cosine']['mean']:.6f}` / `{item['query_cosine']['p1']:.6f}`"
        )
        lines.append(
            f"- Doc cosine mean/p1: `{item['doc_cosine']['mean']:.6f}` / `{item['doc_cosine']['p1']:.6f}`"
        )
        lines.append(
            f"- Ranking Spearman/top10 overlap: `{item['ranking']['sim_spearman']:.6f}` / "
            f"`{item['ranking']['top10_overlap_mean']:.4f}`"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=["pytorch_base_bf16", "onnx_qdq_cuda", "onnx_qdq_trt"],
        choices=["pytorch_base_bf16", "pytorch_v6_fakequant", "onnx_qdq_cuda", "onnx_qdq_trt"],
    )
    parser.add_argument(
        "--reference-encoder",
        default="pytorch_base_bf16",
        choices=["pytorch_base_bf16", "pytorch_v6_fakequant", "onnx_qdq_cuda", "onnx_qdq_trt"],
    )
    parser.add_argument("--primary-deployed-encoder", default="onnx_qdq_trt")
    parser.add_argument("--mean-cosine-threshold", type=float, default=0.980)
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--v6-model-dir", type=Path, default=DEFAULT_V6_MODEL)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--onnx-qdq", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA)
    parser.add_argument("--qrels-split", default="test", choices=["dev", "test", "train"])
    parser.add_argument("--limit-queries", type=int, default=200)
    parser.add_argument("--limit-docs", type=int, default=2000)
    parser.add_argument("--max-corpus-scan", type=int, default=500000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument(
        "--pytorch-autocast",
        action="store_true",
        help="Use BF16 autocast for PyTorch encoders. Disabled by default for export-equivalence checks.",
    )
    parser.add_argument("--sim-pairs", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUT_DIR / "export_quality_report.json")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUT_DIR / "export_quality_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.reference_encoder not in args.encoders:
        args.encoders = [args.reference_encoder] + args.encoders
    qids, qtexts, docids, doctexts, dataset_meta = load_hotpotqa_subset(args)
    print(f"Loaded subset: {dataset_meta}")
    embeddings: dict[str, dict[str, np.ndarray]] = {}
    providers: dict[str, list[str] | None] = {}

    for name in args.encoders:
        print(f"\n=== {name} ===", flush=True)
        encoder = build_encoder(name, args, device)
        providers[name] = encoder.providers
        q_emb = encode_all(encoder, qtexts, is_query=True, batch_size=args.batch_size)
        d_emb = encode_all(encoder, doctexts, is_query=False, batch_size=args.batch_size)
        embeddings[name] = {"queries": q_emb, "docs": d_emb}
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.reference_encoder not in embeddings:
        raise RuntimeError(f"Reference encoder was not run: {args.reference_encoder}")

    ref = embeddings[args.reference_encoder]
    comparisons: dict[str, Any] = {}
    for name, emb in embeddings.items():
        if name == args.reference_encoder:
            continue
        comparisons[name] = {
            "query_cosine": cosine_stats(ref["queries"], emb["queries"]),
            "doc_cosine": cosine_stats(ref["docs"], emb["docs"]),
            "ranking": compare_rankings(
                ref["queries"],
                ref["docs"],
                emb["queries"],
                emb["docs"],
                rng,
                args.sim_pairs,
            ),
        }

    primary = comparisons.get(args.primary_deployed_encoder)
    if primary:
        query_mean = primary["query_cosine"]["mean"]
        doc_mean = primary["doc_cosine"]["mean"]
        gate_status = (
            "PASS"
            if query_mean >= args.mean_cosine_threshold and doc_mean >= args.mean_cosine_threshold
            else "FAIL"
        )
    else:
        query_mean = None
        doc_mean = None
        gate_status = "NOT_RUN"

    report: dict[str, Any] = {
        "dataset": dataset_meta,
        "encoders": args.encoders,
        "reference_encoder": args.reference_encoder,
        "providers": providers,
        "pytorch_autocast": args.pytorch_autocast,
        "paths": {
            "base_model_dir": str(args.base_model_dir),
            "v6_model_dir": str(args.v6_model_dir),
            "onnx_qdq": str(args.onnx_qdq),
        },
        "comparisons_vs_reference": comparisons,
        "phase_b_gate": {
            "reference_encoder": args.reference_encoder,
            "primary_deployed_encoder": args.primary_deployed_encoder,
            "mean_cosine_threshold": args.mean_cosine_threshold,
            "query_mean": query_mean,
            "doc_mean": doc_mean,
            "status": gate_status,
        },
    }
    if "onnx_qdq_cuda" in embeddings and "onnx_qdq_trt" in embeddings:
        cuda = embeddings["onnx_qdq_cuda"]
        trt_emb = embeddings["onnx_qdq_trt"]
        report["onnx_cuda_vs_trt"] = {
            "query_cosine": cosine_stats(cuda["queries"], trt_emb["queries"]),
            "doc_cosine": cosine_stats(cuda["docs"], trt_emb["docs"]),
            "ranking": compare_rankings(
                cuda["queries"],
                cuda["docs"],
                trt_emb["queries"],
                trt_emb["docs"],
                rng,
                args.sim_pairs,
            ),
        }

    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
