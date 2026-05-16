"""Isolate Milvus jitter: separate encode vs search timings for L10/L12."""
import os
import statistics
import sys
import time

import numpy as np
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder
from retriever import build_retriever

QUERIES = [
    "when was the last time anyone was on the moon",
    "who wrote the book of psalms",
    "what is the capital of france",
    "how many people live in tokyo",
    "what is photosynthesis",
]
N_ITERS = 100


def probe(encoder, retriever, exit_mode, queries):
    enc_times = []
    search_times = []
    total_times = []
    timeouts = 0

    for i in range(N_ITERS):
        q = queries[i % len(queries)]

        # Encode
        t0 = time.perf_counter()
        q_vec = encoder.encode([q], exit_mode=exit_mode)
        t_enc = (time.perf_counter() - t0) * 1000

        # Search
        anns_field = "vec_l12" if exit_mode == EXIT_L12 else "vec_l10"
        t0 = time.perf_counter()
        try:
            retriever.client.search(
                collection_name=retriever.collection,
                data=q_vec.tolist(),
                anns_field=anns_field,
                limit=5,
                output_fields=["doc_id", "title", "content"],
            )
            t_search = (time.perf_counter() - t0) * 1000
        except Exception as e:
            t_search = (time.perf_counter() - t0) * 1000
            timeouts += 1
            print(f"  [WARN] search timeout/error: {e}")

        enc_times.append(t_enc)
        search_times.append(t_search)
        total_times.append(t_enc + t_search)

    return enc_times, search_times, total_times, timeouts


def report(label, enc_times, search_times, total_times, timeouts):
    print(f"\n{'=' * 60}")
    print(f"{label} ({N_ITERS} iterations)")
    print(f"{'=' * 60}")
    print(
        f"  Encode:  p50={statistics.median(enc_times):.1f}ms  "
        f"p95={np.percentile(enc_times, 95):.1f}ms  max={max(enc_times):.1f}ms"
    )
    print(
        f"  Search:  p50={statistics.median(search_times):.1f}ms  "
        f"p95={np.percentile(search_times, 95):.1f}ms  max={max(search_times):.1f}ms"
    )
    print(
        f"  Total:   p50={statistics.median(total_times):.1f}ms  "
        f"p95={np.percentile(total_times, 95):.1f}ms  max={max(total_times):.1f}ms"
    )
    print(f"  Timeouts: {timeouts}/{N_ITERS}")
    slow = [t for t in total_times if t > 5000]
    if slow:
        print(
            f"  Slow queries (>5s): {len(slow)}, "
            f"values: {[f'{t:.0f}ms' for t in slow[:5]]}"
        )


def main():
    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )
    retriever = build_retriever(encoder)

    for mode in [EXIT_L12, EXIT_L10]:
        enc, search, total, touts = probe(encoder, retriever, mode, QUERIES)
        report(mode, enc, search, total, touts)


if __name__ == "__main__":
    main()
