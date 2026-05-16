from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from qat_bge_base_en_v15 import pool_embeddings, replace_linear_modules


BASE_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5")
QAT_MODEL_DIR = Path(r"F:\models\bge\bge-base-en-v1.5-qat-int8")
HOTPOTQA_DIR = Path(r"F:\bge_qat\hotpotqa")
OUTPUT_JSON = Path(r"F:\bge_qat\eval_cache\bge_efficiency_benchmark.json")
OUTPUT_MD = Path(r"F:\bge_qat\eval_cache\bge_efficiency_benchmark.md")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def folder_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def fmt_mb(value: float) -> str:
    return f"{value / 1024 / 1024:.2f} MB"


def load_hotpotqa_texts(hotpotqa_dir: Path, num_queries: int, num_corpus: int) -> dict[str, list[str]]:
    queries: list[str] = []
    with (hotpotqa_dir / "queries.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries.append(QUERY_PREFIX + str(row["text"]))
            if len(queries) >= num_queries:
                break

    corpus: list[str] = []
    with (hotpotqa_dir / "corpus.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            title = str(row.get("title") or "")
            text = str(row.get("text") or "")
            corpus.append(f"{title} {text}".strip())
            if len(corpus) >= num_corpus:
                break

    return {"queries": queries, "corpus": corpus}


def autocast_context(precision: str, device: torch.device) -> Any:
    if device.type != "cuda" or precision == "fp32":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def encode_batch(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_seq_length: int,
    pooling: str,
    precision: str,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with autocast_context(precision, device):
        output = model(**encoded)
        embeddings = pool_embeddings(
            output.last_hidden_state,
            encoded["attention_mask"],
            pooling=pooling,
        )
    return F.normalize(embeddings.float(), p=2, dim=-1)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_texts(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    batch_size: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    warmup_batches = min(args.warmup_batches, max(1, len(texts) // batch_size))
    for start in range(0, warmup_batches * batch_size, batch_size):
        encode_batch(
            model,
            tokenizer,
            texts[start : start + batch_size],
            device,
            args.max_seq_length,
            args.pooling,
            args.precision,
        )
    synchronize(device)

    batch_times: list[float] = []
    total_texts = 0
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_started = time.perf_counter()
        encode_batch(
            model,
            tokenizer,
            batch,
            device,
            args.max_seq_length,
            args.pooling,
            args.precision,
        )
        synchronize(device)
        batch_times.append(time.perf_counter() - batch_started)
        total_texts += len(batch)
    elapsed = time.perf_counter() - started

    return {
        "batch_size": float(batch_size),
        "num_texts": float(total_texts),
        "total_seconds": elapsed,
        "texts_per_second": total_texts / elapsed,
        "ms_per_text": elapsed * 1000.0 / total_texts,
        "mean_batch_ms": statistics.mean(batch_times) * 1000.0,
        "p50_batch_ms": statistics.median(batch_times) * 1000.0,
        "p95_batch_ms": statistics.quantiles(batch_times, n=20)[18] * 1000.0
        if len(batch_times) >= 20
        else max(batch_times) * 1000.0,
    }


def load_standard_model(path: Path, device: torch.device) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True)
    model.to(device)
    model.eval()
    return model, tokenizer


def load_fakequant_model(path: Path, device: torch.device, args: argparse.Namespace) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True)
    config_path = path / "qat_quant_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    replaced = replace_linear_modules(
        model,
        act_bits=int(config.get("act_bits", args.act_bits)),
        weight_bits=int(config.get("weight_bits", args.weight_bits)),
        act_group_size=int(config.get("act_group_size", args.act_group_size)),
        weight_block_size=int(config.get("weight_block_size", args.weight_block_size)),
        include_pooler=False,
    )
    print(f"Fake-quant Linear modules: {len(replaced)}")
    model.to(device)
    model.eval()
    return model, tokenizer


def load_bnb_int8_model(path: Path) -> tuple[Any, Any]:
    from transformers import BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    quant_config = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        quantization_config=quant_config,
        device_map={"": 0},
    )
    model.eval()
    return model, tokenizer


def byte_size(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def storage_report(base_dir: Path, qat_dir: Path) -> dict[str, Any]:
    base_st = base_dir / "model.safetensors"
    qat_st = qat_dir / "model.safetensors"
    quant_state_path = qat_dir / "qat_quant_state.pt"
    config_path = qat_dir / "qat_quant_config.json"

    base_state = load_file(base_st, device="cpu")
    total_fp_bytes = sum(byte_size(tensor) for tensor in base_state.values())

    config = json.loads(config_path.read_text(encoding="utf-8"))
    quantized_names = set(config["replaced_linear_modules"])
    quantized_keys = {f"{name}.weight" for name in quantized_names} | {
        f"{name}.bias" for name in quantized_names
    }
    quantized_fp_bytes = sum(
        byte_size(tensor) for key, tensor in base_state.items() if key in quantized_keys
    )
    other_fp_bytes = total_fp_bytes - quantized_fp_bytes

    quant_state = torch.load(quant_state_path, map_location="cpu", weights_only=False)
    quant_state_bytes = 0
    for state in quant_state.values():
        quant_state_bytes += byte_size(state["qweight"])
        quant_state_bytes += byte_size(state["scale"])
        if state["bias"] is not None:
            quant_state_bytes += byte_size(state["bias"])

    estimated_mixed_int8_bytes = other_fp_bytes + quant_state_bytes

    return {
        "base_folder_bytes": folder_size(base_dir),
        "qat_folder_bytes": folder_size(qat_dir),
        "base_model_safetensors_bytes": base_st.stat().st_size,
        "qat_baked_model_safetensors_bytes": qat_st.stat().st_size,
        "qat_quant_state_file_bytes": quant_state_path.stat().st_size,
        "base_state_tensor_bytes": total_fp_bytes,
        "fp_bytes_of_qat_linear_params": quantized_fp_bytes,
        "fp_bytes_of_non_qat_params": other_fp_bytes,
        "estimated_int8_linear_state_bytes": quant_state_bytes,
        "estimated_full_mixed_int8_state_bytes": estimated_mixed_int8_bytes,
        "quant_state_vs_base_safetensors_ratio": quant_state_path.stat().st_size
        / base_st.stat().st_size,
        "estimated_full_mixed_int8_vs_base_tensor_ratio": estimated_mixed_int8_bytes
        / total_fp_bytes,
    }


def run_mode(
    mode: str,
    texts: dict[str, list[str]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    if mode == "base_bf16":
        model, tokenizer = load_standard_model(args.base_model_dir, device)
    elif mode == "qat_baked_bf16":
        model, tokenizer = load_standard_model(args.qat_model_dir, device)
    elif mode == "qat_fakequant_bf16":
        model, tokenizer = load_fakequant_model(args.qat_model_dir, device, args)
    elif mode == "bnb_int8_base":
        model, tokenizer = load_bnb_int8_model(args.base_model_dir)
    elif mode == "bnb_int8_qat":
        model, tokenizer = load_bnb_int8_model(args.qat_model_dir)
    else:
        raise ValueError(f"Unknown benchmark mode: {mode}")

    mode_result: dict[str, Any] = {"mode": mode, "benchmarks": {}}
    for workload, workload_texts in texts.items():
        rows: list[dict[str, float]] = []
        for batch_size in args.batch_sizes:
            print(f"Benchmarking mode={mode} workload={workload} batch_size={batch_size}")
            rows.append(benchmark_texts(model, tokenizer, workload_texts, batch_size, args, device))
        mode_result["benchmarks"][workload] = rows

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return mode_result


def markdown_report(payload: dict[str, Any]) -> str:
    lines = ["# BGE Efficiency Benchmark", ""]
    lines.append("## Storage")
    storage = payload["storage"]
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for key, value in storage.items():
        if key.endswith("_bytes"):
            lines.append(f"| {key} | {fmt_mb(float(value))} |")
        elif key.endswith("_ratio"):
            lines.append(f"| {key} | {value:.4f} ({value * 100:.2f}%) |")
        else:
            lines.append(f"| {key} | {value} |")

    for workload in ("queries", "corpus"):
        lines.append("")
        lines.append(f"## Encoding: {workload}")
        lines.append("")
        lines.append("| Mode | Batch | Texts/s | ms/text | Mean batch ms | P50 batch ms | P95 batch ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mode_result in payload["modes"]:
            mode = mode_result["mode"]
            for row in mode_result["benchmarks"].get(workload, []):
                lines.append(
                    f"| {mode} | {int(row['batch_size'])} | "
                    f"{row['texts_per_second']:.2f} | {row['ms_per_text']:.3f} | "
                    f"{row['mean_batch_ms']:.2f} | {row['p50_batch_ms']:.2f} | "
                    f"{row['p95_batch_ms']:.2f} |"
                )

    lines.append("")
    lines.append("## Speedup Vs Base")
    lines.append("")
    lines.append("| Workload | Mode | Batch | Speedup |")
    lines.append("|---|---|---:|---:|")
    for workload in ("queries", "corpus"):
        base_rows = {
            int(row["batch_size"]): row["texts_per_second"]
            for mode_result in payload["modes"]
            if mode_result["mode"] == "base_bf16"
            for row in mode_result["benchmarks"].get(workload, [])
        }
        for mode_result in payload["modes"]:
            if mode_result["mode"] == "base_bf16":
                continue
            for row in mode_result["benchmarks"].get(workload, []):
                batch = int(row["batch_size"])
                base_speed = base_rows.get(batch)
                if base_speed:
                    lines.append(
                        f"| {workload} | {mode_result['mode']} | {batch} | "
                        f"{row['texts_per_second'] / base_speed:.3f}x |"
                    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark BGE base vs QAT quantized models.")
    parser.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    parser.add_argument("--qat-model-dir", type=Path, default=QAT_MODEL_DIR)
    parser.add_argument("--hotpotqa-dir", type=Path, default=HOTPOTQA_DIR)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    parser.add_argument(
        "--modes",
        default="base_bf16,qat_baked_bf16,qat_fakequant_bf16,bnb_int8_qat",
    )
    parser.add_argument("--batch-sizes", default="1,8,32,64,128")
    parser.add_argument("--num-queries", type=int, default=512)
    parser.add_argument("--num-corpus", type=int, default=2048)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--act-group-size", type=int, default=128)
    parser.add_argument("--weight-block-size", type=int, default=128)
    args = parser.parse_args()
    args.modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    args.batch_sizes = [int(item) for item in args.batch_sizes.split(",") if item.strip()]
    return args


def main() -> int:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    texts = load_hotpotqa_texts(args.hotpotqa_dir, args.num_queries, args.num_corpus)
    payload: dict[str, Any] = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "max_seq_length": args.max_seq_length,
        "pooling": args.pooling,
        "precision": args.precision,
        "num_queries": len(texts["queries"]),
        "num_corpus": len(texts["corpus"]),
        "batch_sizes": args.batch_sizes,
        "storage": storage_report(args.base_model_dir, args.qat_model_dir),
        "modes": [],
        "errors": {},
    }

    for mode in args.modes:
        try:
            payload["modes"].append(run_mode(mode, texts, args, device))
        except Exception as exc:  # noqa: BLE001
            payload["errors"][mode] = repr(exc)
            print(f"Mode failed: {mode}: {exc}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_md.write_text(markdown_report(payload), encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
