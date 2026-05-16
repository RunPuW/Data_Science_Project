"""Benchmark INT8 QAT v6 BGE encoding vs baseline.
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
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Ensure DLLs loadable.
def setup_dll_paths():
    paths = []
    # Torch libs
    try:
        import torch
        paths.append(str(Path(torch.__file__).parent / "lib"))
    except: pass
    
    # Common locations
    paths.extend([
        r"D:\Program Files\Bin\win64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
    ])
    
    # site-packages tensorrt_libs
    for _sd in site.getsitepackages():
        paths.append(str(Path(_sd) / "tensorrt_libs"))
        paths.append(str(Path(_sd) / "onnxruntime" / "capi"))

    for p in paths:
        if os.path.exists(p):
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p)
                except: pass

setup_dll_paths()
import onnxruntime as ort

# Paths
BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")


def prefer_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


QAT_ONNX_QDQ = prefer_existing(
    Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx"),
    Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq.onnx"),
)
BASE_ONNX = prefer_existing(
    Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_base_sim.onnx"),
    Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_base.onnx"),
)
HOTPOTQA = Path(r"F:\bge_qat\hotpotqa")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
OUTPUT_DIR = Path(r"F:\bge_qat\eval_cache")


def load_texts(hotpotqa_dir: Path, num_queries: int, num_corpus: int) -> dict[str, list[str]]:
    queries = []
    if (hotpotqa_dir / "queries.jsonl").exists():
        with (hotpotqa_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                queries.append(QUERY_PREFIX + str(row["text"]))
                if len(queries) >= num_queries:
                    break
    corpus = []
    if (hotpotqa_dir / "corpus.jsonl").exists():
        with (hotpotqa_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                corpus.append(f"{row.get('title', '')} {row.get('text', '')}".strip())
                if len(corpus) >= num_corpus:
                    break
    return {"queries": queries, "corpus": corpus}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def p95(v: list[float]) -> float:
    if len(v) >= 20:
        return statistics.quantiles(v, n=20)[18]
    return max(v) if v else 0.0


@torch.inference_mode()
def torch_encode_batch(model, tokenizer, texts, device, max_seq_len, precision):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_seq_len, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        out = model(**enc)
        emb = out.last_hidden_state[:, 0]  # CLS
    return F.normalize(emb.float(), p=2, dim=-1)


def ort_encode_batch(session, tokenizer, texts, max_seq_len):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_seq_len, return_tensors="np")
    inputs = {inp.name: enc[inp.name].astype(np.int64)
              for inp in session.get_inputs() if inp.name in enc}
    out = session.run(None, inputs)[0]  # (B, 768) normalized embedding
    return out


def benchmark(fn, texts, batch_size, warmup=10):
    if not texts: return {}
    # Warmup
    for i in range(0, min(warmup * batch_size, len(texts)), batch_size):
        fn(texts[i:i+batch_size])
    sync()

    batch_times = []
    total = 0
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        tb = time.perf_counter()
        fn(batch)
        sync()
        batch_times.append(time.perf_counter() - tb)
        total += len(batch)
    elapsed = time.perf_counter() - t0

    return {
        "batch_size": batch_size,
        "num_texts": total,
        "texts_per_second": total / elapsed,
        "ms_per_text": elapsed * 1000 / total,
        "mean_batch_ms": statistics.mean(batch_times) * 1000,
        "p50_batch_ms": statistics.median(batch_times) * 1000,
        "p95_batch_ms": p95(batch_times) * 1000,
    }


def make_ort_session(
    onnx_path,
    cache_name,
    fp16=True,
    int8=False,
    seq_len=128,
    allow_provider_fallback=False,
    detailed_build_log=False,
    engine_cache_dir=None,
    trt_profile_mode="seq-len",
):
    if engine_cache_dir is not None:
        cache_subdir = "int8" if int8 else "fp16"
        cache_dir = Path(engine_cache_dir) / cache_subdir
    else:
        cache_dir = OUTPUT_DIR / "trt_engines_v6" / cache_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if trt_profile_mode == "peak-cache":
        profile_min = "input_ids:1x32,attention_mask:1x32,token_type_ids:1x32"
        profile_opt = "input_ids:32x128,attention_mask:32x128,token_type_ids:32x128"
        profile_max = "input_ids:256x512,attention_mask:256x512,token_type_ids:256x512"
    else:
        profile_min = f"input_ids:1x{seq_len},attention_mask:1x{seq_len},token_type_ids:1x{seq_len}"
        profile_opt = f"input_ids:32x{seq_len},attention_mask:32x{seq_len},token_type_ids:32x{seq_len}"
        profile_max = f"input_ids:128x{seq_len},attention_mask:128x{seq_len},token_type_ids:128x{seq_len}"
    trt_opts = {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_detailed_build_log": detailed_build_log,
        "trt_profile_min_shapes": profile_min,
        "trt_profile_opt_shapes": profile_opt,
        "trt_profile_max_shapes": profile_max,
    }
    providers = [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
    actual = session.get_providers()
    print(f"  Session providers for {cache_name}: {actual}")
    print(f"  TensorRT cache for {cache_name}: {cache_dir}")
    print(f"  TensorRT profile mode for {cache_name}: {trt_profile_mode}")
    if not allow_provider_fallback and "TensorrtExecutionProvider" not in actual:
        raise RuntimeError(
            f"{cache_name} did not use TensorRT EP; actual providers={actual}. "
            "Refusing to report CPU/CUDA fallback numbers as TensorRT results."
        )
    return session


def generate_report(results: dict) -> str:
    lines = ["# BGE INT8 QAT v6 Mixed-Precision Speed Benchmark", ""]

    provider_checks = results.get("provider_checks", {})
    if provider_checks:
        lines.append("## Provider Checks")
        lines.append("")
        lines.append("| Mode | Providers | TensorRT EP |")
        lines.append("|---|---|---:|")
        for mode, providers in provider_checks.items():
            has_trt = "TensorrtExecutionProvider" in providers
            lines.append(f"| {mode} | `{', '.join(providers)}` | {'YES' if has_trt else 'NO'} |")
        lines.append("")

    # Base reference: TRT FP16 Base (not PyTorch BF16)
    ref_mode = "onnx_trt_fp16_base"
    ref_throughputs = {}
    for mr in results["modes"]:
        if mr["mode"] == ref_mode:
            for wl, rows in mr["benchmarks"].items():
                for r in rows:
                    ref_throughputs[(wl, r["batch_size"])] = r["texts_per_second"]

    lines.append("## Encoding Latency & Throughput (v6 INT8 vs TRT FP16)")
    lines.append("")
    lines.append("| Workload | Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | **Speedup (vs TRT FP16)** |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for workload in ("queries", "corpus"):
        for mr in results["modes"]:
            if mr["mode"] == "torch_base_bf16": continue # Skip torch base in this table
            for r in mr["benchmarks"].get(workload, []):
                ref = ref_throughputs.get((workload, r["batch_size"]))
                sp = r["texts_per_second"] / ref if ref else 1.0
                lines.append(
                    f"| {workload} | {mr['mode']} | {r['batch_size']} | {r['texts_per_second']:.1f} | "
                    f"{r['ms_per_text']:.3f} | {r['p50_batch_ms']:.2f} | {r['p95_batch_ms']:.2f} | "
                    f"**{sp:.3f}x** |"
                )
    
    lines.append("")
    lines.append("## Comparison with PyTorch BF16 (Reference Only)")
    lines.append("")
    lines.append("| Workload | Mode | Batch | Texts/s | Speedup (vs Torch) |")
    lines.append("|---|---|---:|---:|---:|")
    torch_ref = {}
    for mr in results["modes"]:
        if mr["mode"] == "torch_base_bf16":
            for wl, rows in mr["benchmarks"].items():
                for r in rows:
                    torch_ref[(wl, r["batch_size"])] = r["texts_per_second"]
                    lines.append(f"| {wl} | torch_base_bf16 | {r['batch_size']} | {r['texts_per_second']:.1f} | 1.00x |")
    
    for workload in ("queries", "corpus"):
        for mr in results["modes"]:
            if mr["mode"] == "onnx_trt_int8_v6":
                for r in mr["benchmarks"].get(workload, []):
                    ref = torch_ref.get((workload, r["batch_size"]))
                    sp = r["texts_per_second"] / ref if ref else 1.0
                    lines.append(f"| {workload} | onnx_trt_int8_v6 | {r['batch_size']} | {r['texts_per_second']:.1f} | {sp:.2f}x |")

    if results.get("errors"):
        lines.append("")
        lines.append("## Errors")
        lines.append("")
        for m, e in results["errors"].items():
            lines.append(f"- `{m}`: {e}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--num-corpus", type=int, default=500)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--base-onnx", type=Path, default=BASE_ONNX)
    parser.add_argument("--int8-onnx", type=Path, default=QAT_ONNX_QDQ)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_DIR / "int8_benchmark_v6.json")
    parser.add_argument("--output-md", type=Path, default=OUTPUT_DIR / "int8_benchmark_v6.md")
    parser.add_argument(
        "--engine-cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional TensorRT engine cache root. When set, fp16/int8 subdirectories "
            "are used so existing peak-cache engines can be reused."
        ),
    )
    parser.add_argument(
        "--trt-profile-mode",
        choices=("seq-len", "peak-cache"),
        default=None,
        help=(
            "`seq-len` uses the benchmark seq-len profile. `peak-cache` matches "
            "benchmark_int8_peak.py and is needed to reuse v6_trt_peak_cache."
        ),
    )
    parser.add_argument(
        "--allow-provider-fallback",
        action="store_true",
        help="Allow ORT to fall back away from TensorRT. Do not use for final speed claims.",
    )
    parser.add_argument(
        "--trt-detailed-build-log",
        action="store_true",
        help="Enable very verbose TensorRT layer build logs. Slower; use only for diagnostics.",
    )
    args = parser.parse_args()
    if args.trt_profile_mode is None:
        args.trt_profile_mode = "peak-cache" if args.engine_cache_dir is not None else "seq-len"
    
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"ORT: {ort.__version__}, providers: {ort.get_available_providers()}")

    seq_len = args.seq_len
    texts = load_texts(HOTPOTQA, args.num_queries, args.num_corpus)
    print(f"Loaded {len(texts['queries'])} queries, {len(texts['corpus'])} corpus texts")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    results = {
        "modes": [],
        "errors": {},
        "provider_checks": {},
        "onnx_paths": {
            "base": str(args.base_onnx),
            "int8": str(args.int8_onnx),
        },
        "trt_engine_cache_dir": str(args.engine_cache_dir) if args.engine_cache_dir else None,
        "trt_profile_mode": args.trt_profile_mode,
    }

    # --- Mode 1: torch_base_bf16 ---
    print("\n=== torch_base_bf16 ===")
    try:
        model = AutoModel.from_pretrained(args.base_model, local_files_only=True).to(device).eval()
        fn = lambda t: torch_encode_batch(model, tokenizer, t, device, seq_len, "bf16")
        mode_result = {"mode": "torch_base_bf16", "benchmarks": {}}
        for workload in ("queries", "corpus"):
            rows = []
            batch_sizes = [1, 8] if workload == "queries" else [32, 64]
            for bs in batch_sizes:
                print(f"  {workload} bs={bs}...")
                rows.append(benchmark(fn, texts[workload], bs))
            mode_result["benchmarks"][workload] = rows
        results["modes"].append(mode_result)
        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ERROR: {e}")

    # --- Mode 2: onnx_trt_fp16_base ---
    if args.base_onnx.exists():
        print("\n=== onnx_trt_fp16_base ===")
        try:
            sess = make_ort_session(
                args.base_onnx,
                "base_fp16",
                fp16=True,
                int8=False,
                seq_len=seq_len,
                allow_provider_fallback=args.allow_provider_fallback,
                detailed_build_log=args.trt_detailed_build_log,
                engine_cache_dir=args.engine_cache_dir,
                trt_profile_mode=args.trt_profile_mode,
            )
            results["provider_checks"]["onnx_trt_fp16_base"] = sess.get_providers()
            fn = lambda t: ort_encode_batch(sess, tokenizer, t, seq_len)
            mode_result = {"mode": "onnx_trt_fp16_base", "benchmarks": {}}
            for workload in ("queries", "corpus"):
                rows = []
                batch_sizes = [1, 8] if workload == "queries" else [32, 64]
                for bs in batch_sizes:
                    print(f"  {workload} bs={bs}...")
                    rows.append(benchmark(fn, texts[workload], bs))
                mode_result["benchmarks"][workload] = rows
            results["modes"].append(mode_result)
            del sess
        except Exception as e:
            results["errors"]["onnx_trt_fp16_base"] = str(e)
            print(f"  ERROR: {e}")
        torch.cuda.empty_cache()

    # --- Mode 3: onnx_trt_int8_v6 ---
    if args.int8_onnx.exists():
        print("\n=== onnx_trt_int8_v6 ===")
        try:
            sess = make_ort_session(
                args.int8_onnx,
                "v6_int8",
                fp16=True,
                int8=True,
                seq_len=seq_len,
                allow_provider_fallback=args.allow_provider_fallback,
                detailed_build_log=args.trt_detailed_build_log,
                engine_cache_dir=args.engine_cache_dir,
                trt_profile_mode=args.trt_profile_mode,
            )
            results["provider_checks"]["onnx_trt_int8_v6"] = sess.get_providers()
            fn = lambda t: ort_encode_batch(sess, tokenizer, t, seq_len)
            mode_result = {"mode": "onnx_trt_int8_v6", "benchmarks": {}}
            for workload in ("queries", "corpus"):
                rows = []
                batch_sizes = [1, 8] if workload == "queries" else [32, 64]
                for bs in batch_sizes:
                    print(f"  {workload} bs={bs}...")
                    rows.append(benchmark(fn, texts[workload], bs))
                mode_result["benchmarks"][workload] = rows
            results["modes"].append(mode_result)
            del sess
        except Exception as e:
            results["errors"]["onnx_trt_int8_v6"] = str(e)
            print(f"  ERROR: {e}")
        torch.cuda.empty_cache()


    # --- Generate report ---
    md = generate_report(results)
    out_json = args.output_json
    out_md = args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"\nSaved: {out_json}")
    print(f"Saved: {out_md}")
    print(f"\n{md}")


if __name__ == "__main__":
    main()
