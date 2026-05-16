"""
Encoder-only latency benchmark, no Milvus, no Azure.
Reproduces PDF Latency Benchmark Section 11 numbers.
"""
import os
import sys
import time
import statistics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv
from encoder import MultiExitEncoder, EXIT_L12, EXIT_L10

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

N_WARMUP = 20
N_TRIALS = 200
BATCH_SIZE = 64

# Construct a batch of sentences approximating ~128 tokens
sample_texts = ["This is a benchmark sentence with some words to fill the length " * 10] * BATCH_SIZE


def bench(encoder, exit_mode):
    # warmup
    for _ in range(N_WARMUP):
        encoder.encode(sample_texts, exit_mode=exit_mode, batch_size=BATCH_SIZE)
    # measure
    times_ms = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        encoder.encode(sample_texts, exit_mode=exit_mode, batch_size=BATCH_SIZE)
        times_ms.append((time.perf_counter() - t0) * 1000)
    times_ms.sort()
    return {
        "exit_mode": exit_mode,
        "p50_ms": times_ms[N_TRIALS // 2],
        "p95_ms": times_ms[int(N_TRIALS * 0.95)],
        "throughput_per_s": BATCH_SIZE / (statistics.median(times_ms) / 1000),
    }


if __name__ == "__main__":
    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device="cuda",
    )

    print(f"\nEncoder-only benchmark | batch={BATCH_SIZE} | trials={N_TRIALS}")
    print(f"Active ONNX providers: {encoder.ort_session.get_providers()}")
    print(f"{'mode':<8} {'p50_ms':>10} {'p95_ms':>10} {'throughput/s':>14}")
    print("-" * 50)

    results = {}
    for mode in [EXIT_L12, EXIT_L10]:
        r = bench(encoder, mode)
        results[mode] = r
        print(f"{r['exit_mode']:<8} {r['p50_ms']:>10.2f} {r['p95_ms']:>10.2f} "
              f"{r['throughput_per_s']:>14.1f}")

    if EXIT_L12 in results and EXIT_L10 in results:
        ratio = results[EXIT_L12]["p50_ms"] / results[EXIT_L10]["p50_ms"]
        print(f"\nL12/L10 throughput ratio: {ratio:.3f}x")
        if ratio > 1.0:
            print(f"L10 is {ratio:.2f}x faster than L12 (encoder-only)")
        else:
            print(f"L12 is {1/ratio:.2f}x faster than L10 (encoder-only)")
