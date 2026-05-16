import os
import site
from pathlib import Path

# Ensure DLLs loadable.
def setup_dll_paths():
    paths = [
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\tensorrt_libs",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\onnxruntime\capi",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\torch\lib",
        r"D:\Anaconda2025\envs\ESE\Library\bin",
    ]
    for p in paths:
        if os.path.exists(p):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p)
                except: pass
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

setup_dll_paths()
import onnxruntime as ort
import numpy as np
import time

# Configuration
BATCH_SIZES  = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SEQ_LENGTHS  = [32, 64, 128, 256, 512]
WARMUP_RUNS  = 20
BENCH_RUNS   = 100

FP16_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_base_sim.onnx")
INT8_ONNX = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx")
CACHE_DIR = Path(r"F:\bge_qat\eval_cache\v6_trt_peak_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def benchmark_session(session, batch, seq_len):
    input_ids      = np.ones((batch, seq_len), dtype=np.int64)
    attention_mask = np.ones((batch, seq_len), dtype=np.int64)
    token_type_ids = np.zeros((batch, seq_len), dtype=np.int64)
    feed = {"input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids}

    for _ in range(WARMUP_RUNS):
        session.run(None, feed)

    t0 = time.perf_counter()
    for _ in range(BENCH_RUNS):
        session.run(None, feed)
    elapsed = time.perf_counter() - t0

    texts_per_sec = batch * BENCH_RUNS / elapsed
    ms_per_text   = elapsed * 1000 / (batch * BENCH_RUNS)
    return texts_per_sec, ms_per_text

# Load sessions
def make_session(onnx_path, int8=False):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    trt_opts = {
        "device_id": 0,
        "trt_fp16_enable": True,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(CACHE_DIR / ("int8" if int8 else "fp16")),
        "trt_profile_min_shapes": "input_ids:1x32,attention_mask:1x32,token_type_ids:1x32",
        "trt_profile_opt_shapes": "input_ids:32x128,attention_mask:32x128,token_type_ids:32x128",
        "trt_profile_max_shapes": "input_ids:256x512,attention_mask:256x512,token_type_ids:256x512",
    }
    (CACHE_DIR / ("int8" if int8 else "fp16")).mkdir(exist_ok=True)
    return ort.InferenceSession(str(onnx_path), opts, providers=[("TensorrtExecutionProvider", trt_opts), "CUDAExecutionProvider"])

print("Building engines...")
fp16_session = make_session(FP16_ONNX, int8=False)
int8_session = make_session(INT8_ONNX, int8=True)

print(f"\n{'batch':>6} {'seq':>5} {'fp16 t/s':>10} {'int8 t/s':>10} {'ratio':>7}")
print("-" * 45)

results = []
for seq_len in SEQ_LENGTHS:
    for batch in BATCH_SIZES:
        try:
            fp16_tps, _ = benchmark_session(fp16_session, batch, seq_len)
            int8_tps, _ = benchmark_session(int8_session, batch, seq_len)
            ratio = int8_tps / fp16_tps
            print(f"{batch:>6} {seq_len:>5} {fp16_tps:>10.1f} {int8_tps:>10.1f} {ratio:>7.3f}x")
            results.append({"batch": batch, "seq_len": seq_len, "fp16_tps": fp16_tps, "int8_tps": int8_tps, "ratio": ratio})
        except Exception as e:
            # Check if it's OOM
            if "out of memory" in str(e).lower():
                print(f"{batch:>6} {seq_len:>5}  OOM")
            else:
                print(f"{batch:>6} {seq_len:>5}  Error: {str(e)[:40]}...")
            continue

# Save results
import json
with open(CACHE_DIR / "peak_results.json", "w") as f:
    json.dump(results, f, indent=2)
