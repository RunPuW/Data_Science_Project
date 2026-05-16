"""Probe-L10 latency benchmark: BF16 early-exit vs real ONNX/TensorRT INT8.

This script separates three effects:
1. Early exit: L10 vs L12 at the same precision.
2. Deployment engine: PyTorch BF16 vs ONNX Runtime TensorRT FP16.
3. True INT8 QDQ deployment: ONNX QDQ + TensorRT INT8, not fake-quant PyTorch.
"""
from __future__ import annotations

import argparse
import json
import os
import site
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from eval_probe_l10_dual_baseline import LinearLayerNormHead, load_probe_head
from probe_l10_qat_smoke import replace_linear_with_skip
from qat_bge_v6 import check_fake_quant_health, disable_observer, enable_fake_quant


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "probe_L10_vcr_uni"
DEFAULT_QAT_CKPT = ROOT / "train_res" / "probe_l10_qat_pilot_1000" / "v6_probe_top3_no_l10_nce_1000" / "checkpoint_1000"
DEFAULT_OUTPUT_DIR = ROOT / "latency_probe_l10_int8"
DEFAULT_HOTPOTQA_DIR = ROOT / "hotpotqa"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def setup_dll_paths() -> None:
    paths: list[str] = []
    try:
        import torch as _torch

        paths.append(str(Path(_torch.__file__).parent / "lib"))
    except Exception:
        pass
    paths.extend(
        [
            r"D:\Program Files\Bin\win64",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        ]
    )
    for sd in site.getsitepackages():
        paths.append(str(Path(sd) / "tensorrt_libs"))
        paths.append(str(Path(sd) / "onnxruntime" / "capi"))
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


class EarlyExitBertWrapper(nn.Module):
    def __init__(self, model: nn.Module, exit_layer: int, l10_head: nn.Module | None = None) -> None:
        super().__init__()
        self.model = model
        self.exit_layer = exit_layer
        self.l10_head = l10_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        extended_attention_mask = self.model.get_extended_attention_mask(
            attention_mask,
            input_ids.shape,
        )
        hidden = self.model.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        for layer in self.model.encoder.layer[: self.exit_layer]:
            layer_outputs = layer(hidden, extended_attention_mask)
            hidden = layer_outputs[0]
        cls = hidden[:, 0]
        if self.l10_head is not None:
            cls = self.l10_head(cls)
        return F.normalize(cls.float(), p=2, dim=-1)


def load_bf16_wrappers(args: argparse.Namespace, device: torch.device) -> dict[str, nn.Module]:
    base = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    # Separate model instances keep benchmark paths independent.
    l10_model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    l10_head = load_probe_head(args.model_dir / "probe_head_L10.pt", 768, device)
    return {
        "torch_bf16_l12": EarlyExitBertWrapper(base, 12, None).to(device).eval(),
        "torch_bf16_l10": EarlyExitBertWrapper(l10_model, 10, l10_head).to(device).eval(),
    }


def load_qat_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device)
    replaced = replace_linear_with_skip(model, {2, 8, 9})
    state_path = args.qat_checkpoint / "model.safetensors"
    state = load_file(str(state_path))
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Bad QAT load: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    enable_fake_quant(model)
    disable_observer(model)
    check_fake_quant_health(model)
    model.eval()
    print(f"Loaded QAT checkpoint with {len(replaced)} TRTQATLinear modules")
    return model


def tokenize_batch(tokenizer: Any, texts: list[str], seq_len: int, device: torch.device | None = None) -> dict[str, Any]:
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    if device is not None:
        enc = {k: v.to(device) for k, v in enc.items()}
    return enc


def load_texts(args: argparse.Namespace) -> list[str]:
    texts: list[str] = []
    corpus_path = args.hotpotqa_dir / "corpus.jsonl"
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            texts.append(f"{row.get('title', '')} {row.get('text', '')}".strip())
            if len(texts) >= args.num_texts:
                break
    if len(texts) < args.num_texts:
        raise RuntimeError(f"Only loaded {len(texts)} texts")
    return texts


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def p95(values: list[float]) -> float:
    if len(values) >= 20:
        return statistics.quantiles(values, n=20)[18]
    return max(values) if values else 0.0


@torch.inference_mode()
def benchmark_torch(
    name: str,
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    precision: str,
    warmup_batches: int,
) -> dict[str, Any]:
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    def run(batch: list[str]) -> None:
        enc = tokenize_batch(tokenizer, batch, seq_len, device)
        with torch.amp.autocast(device_type="cuda", dtype=dtype):
            model(**enc)

    for start in range(0, min(len(texts), warmup_batches * batch_size), batch_size):
        run(texts[start : start + batch_size])
    sync()

    times: list[float] = []
    total = 0
    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tb = time.perf_counter()
        run(batch)
        sync()
        times.append(time.perf_counter() - tb)
        total += len(batch)
    elapsed = time.perf_counter() - t0
    return {
        "mode": name,
        "batch_size": batch_size,
        "num_texts": total,
        "texts_per_second": total / elapsed,
        "ms_per_text": elapsed * 1000 / total,
        "mean_batch_ms": statistics.mean(times) * 1000,
        "p50_batch_ms": statistics.median(times) * 1000,
        "p95_batch_ms": p95(times) * 1000,
    }


def export_onnx(
    wrapper: nn.Module,
    tokenizer: Any,
    output: Path,
    batch_size: int,
    seq_len: int,
    opset: int,
    force: bool,
) -> None:
    if output.exists() and not force:
        print(f"Using existing ONNX: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper.cpu().eval()
    texts = ["hello world"] * batch_size
    enc = tokenize_batch(tokenizer, texts, seq_len, None)
    inputs = (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    print(f"Exporting ONNX: {output}")
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(output),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["embedding"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                "embedding": {0: "batch_size"},
            },
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"Exported {output} ({output.stat().st_size / 1e6:.1f} MB)")


def validate_qdq(path: Path) -> dict[str, int]:
    import onnx

    model = onnx.load(str(path))
    ops = [node.op_type for node in model.graph.node]
    return {
        "nodes": len(ops),
        "QuantizeLinear": ops.count("QuantizeLinear"),
        "DequantizeLinear": ops.count("DequantizeLinear"),
    }


def make_session(
    onnx_path: Path,
    cache_dir: Path,
    batch_size: int,
    seq_len: int,
    int8: bool,
    fp16: bool,
) -> ort.InferenceSession:
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    trt_opts = {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_profile_min_shapes": f"input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}",
        "trt_profile_opt_shapes": f"input_ids:{batch_size}x{seq_len},attention_mask:{batch_size}x{seq_len},token_type_ids:{batch_size}x{seq_len}",
        "trt_profile_max_shapes": f"input_ids:{batch_size}x{seq_len},attention_mask:{batch_size}x{seq_len},token_type_ids:{batch_size}x{seq_len}",
    }
    providers = [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    sess = ort.InferenceSession(str(onnx_path), opts, providers=providers)
    print(f"Session {onnx_path.name}: providers={sess.get_providers()} cache={cache_dir}")
    return sess


def benchmark_ort(
    name: str,
    session: ort.InferenceSession,
    tokenizer: Any,
    texts: list[str],
    batch_size: int,
    seq_len: int,
    warmup_batches: int,
) -> dict[str, Any]:
    input_names = {inp.name for inp in session.get_inputs()}

    def run(batch: list[str]) -> None:
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        inputs = {name: enc[name].astype(np.int64) for name in input_names if name in enc}
        session.run(None, inputs)

    for start in range(0, min(len(texts), warmup_batches * batch_size), batch_size):
        run(texts[start : start + batch_size])
    sync()

    times: list[float] = []
    total = 0
    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tb = time.perf_counter()
        run(batch)
        sync()
        times.append(time.perf_counter() - tb)
        total += len(batch)
    elapsed = time.perf_counter() - t0
    return {
        "mode": name,
        "batch_size": batch_size,
        "num_texts": total,
        "texts_per_second": total / elapsed,
        "ms_per_text": elapsed * 1000 / total,
        "mean_batch_ms": statistics.mean(times) * 1000,
        "p50_batch_ms": statistics.median(times) * 1000,
        "p95_batch_ms": p95(times) * 1000,
        "providers": session.get_providers(),
    }


def write_report(payload: dict[str, Any], path: Path) -> None:
    rows = payload["benchmarks"]
    by_mode = {row["mode"]: row for row in rows}
    lines = ["# Probe L10 INT8 Latency Benchmark", ""]
    lines.append("## Results")
    lines.append("")
    lines.append("| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| `{row['mode']}` | {row['batch_size']} | {row['texts_per_second']:.2f} | "
            f"{row['ms_per_text']:.4f} | {row['p50_batch_ms']:.2f} | {row['p95_batch_ms']:.2f} |"
        )
    lines.append("")
    lines.append("## Speedups")
    lines.append("")
    def sp(a: str, b: str) -> str:
        if a not in by_mode or b not in by_mode:
            return "n/a"
        return f"{by_mode[a]['texts_per_second'] / by_mode[b]['texts_per_second']:.3f}x"
    lines.append(f"- PyTorch BF16 L10 vs PyTorch BF16 L12: `{sp('torch_bf16_l10', 'torch_bf16_l12')}`")
    lines.append(f"- ORT TensorRT FP16 L10 vs FP16 L12: `{sp('trt_fp16_l10', 'trt_fp16_l12')}`")
    lines.append(f"- ORT TensorRT INT8 L12 vs FP16 L12: `{sp('trt_int8_l12', 'trt_fp16_l12')}`")
    lines.append(f"- ORT TensorRT INT8 L10 vs FP16 L10: `{sp('trt_int8_l10', 'trt_fp16_l10')}`")
    lines.append(f"- ORT TensorRT INT8 L10 vs PyTorch BF16 L12: `{sp('trt_int8_l10', 'torch_bf16_l12')}`")
    lines.append(f"- ORT TensorRT INT8 L10 vs ORT TensorRT FP16 L12: `{sp('trt_int8_l10', 'trt_fp16_l12')}`")
    lines.append("")
    lines.append("## Deployment Notes")
    lines.append("")
    lines.append("- PyTorch QAT fake-quant is not counted as real INT8 speedup.")
    lines.append("- INT8 rows use exported ONNX QDQ graphs and ORT TensorRT EP with `trt_int8_enable=True`.")
    lines.append("- TensorRT provider registration is reported in JSON; actual tactic coverage still requires trtexec/layer inspection.")
    lines.append("- L10 executes only the first 10 encoder layers plus `probe_head_L10`; L12 executes all 12 layers.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--qat-checkpoint", type=Path, default=DEFAULT_QAT_CKPT)
    parser.add_argument("--hotpotqa-dir", type=Path, default=DEFAULT_HOTPOTQA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-texts", type=int, default=2048)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--skip-trt", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    onnx_dir = args.output_dir / "onnx"
    onnx_paths = {
        "fp16_l12": onnx_dir / "probe_l12_bf16.onnx",
        "fp16_l10": onnx_dir / "probe_l10_bf16.onnx",
        "int8_l12": onnx_dir / "probe_l12_qdq_int8.onnx",
        "int8_l10": onnx_dir / "probe_l10_qdq_int8.onnx",
    }

    if not args.benchmark_only:
        bf16_l12 = AutoModel.from_pretrained(args.model_dir, local_files_only=True).eval()
        bf16_l10 = AutoModel.from_pretrained(args.model_dir, local_files_only=True).eval()
        l10_head_cpu = load_probe_head(args.model_dir / "probe_head_L10.pt", 768, torch.device("cpu"))
        export_onnx(EarlyExitBertWrapper(bf16_l12, 12, None), tokenizer, onnx_paths["fp16_l12"], args.batch_size, args.seq_len, args.opset, args.force_export)
        export_onnx(EarlyExitBertWrapper(bf16_l10, 10, l10_head_cpu), tokenizer, onnx_paths["fp16_l10"], args.batch_size, args.seq_len, args.opset, args.force_export)

        qat_l12 = load_qat_model(args, torch.device("cpu"))
        qat_l10 = load_qat_model(args, torch.device("cpu"))
        l10_head_cpu = load_probe_head(args.model_dir / "probe_head_L10.pt", 768, torch.device("cpu"))
        export_onnx(EarlyExitBertWrapper(qat_l12, 12, None), tokenizer, onnx_paths["int8_l12"], args.batch_size, args.seq_len, args.opset, args.force_export)
        export_onnx(EarlyExitBertWrapper(qat_l10, 10, l10_head_cpu), tokenizer, onnx_paths["int8_l10"], args.batch_size, args.seq_len, args.opset, args.force_export)

    export_info = {name: validate_qdq(path) for name, path in onnx_paths.items() if path.exists()}
    if args.export_only:
        print(json.dumps(export_info, indent=2))
        return 0

    texts = load_texts(args)
    benchmarks: list[dict[str, Any]] = []

    wrappers = load_bf16_wrappers(args, device)
    for name, wrapper in wrappers.items():
        benchmarks.append(benchmark_torch(name, wrapper, tokenizer, texts, args.batch_size, args.seq_len, device, args.precision, args.warmup_batches))

    if not args.skip_trt:
        sessions = {
            "trt_fp16_l12": make_session(onnx_paths["fp16_l12"], args.output_dir / "trt_cache" / "fp16_l12", args.batch_size, args.seq_len, int8=False, fp16=True),
            "trt_fp16_l10": make_session(onnx_paths["fp16_l10"], args.output_dir / "trt_cache" / "fp16_l10", args.batch_size, args.seq_len, int8=False, fp16=True),
            "trt_int8_l12": make_session(onnx_paths["int8_l12"], args.output_dir / "trt_cache" / "int8_l12", args.batch_size, args.seq_len, int8=True, fp16=True),
            "trt_int8_l10": make_session(onnx_paths["int8_l10"], args.output_dir / "trt_cache" / "int8_l10", args.batch_size, args.seq_len, int8=True, fp16=True),
        }
        for name, session in sessions.items():
            benchmarks.append(benchmark_ort(name, session, tokenizer, texts, args.batch_size, args.seq_len, args.warmup_batches))

    payload = {
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "num_texts": args.num_texts,
        "export_info": export_info,
        "benchmarks": benchmarks,
    }
    json_path = args.output_dir / "probe_l10_int8_latency_results.json"
    md_path = ROOT / "probe_l10_int8_latency_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, md_path)
    print(f"Saved JSON: {json_path}")
    print(f"Saved report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
