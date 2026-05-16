"""Analyze encode vs search sub-span timings from OTEL spans JSON."""
import json
import numpy as np

SPANS_FILE = "readiness/artifacts/2026-05-03_otel_spans.json"

with open(SPANS_FILE) as f:
    spans = json.load(f)

for mode in ["L12", "L10"]:
    enc_times = []
    search_times = []
    for s in spans:
        if s.get("exit_mode_run") != mode:
            continue
        if s["name"] == "rag.retrieve.encode":
            enc_times.append(s["attributes"]["encode_ms"])
        elif s["name"] == "rag.retrieve.search":
            search_times.append(s["attributes"]["search_ms"])

    enc = np.array(enc_times)
    search = np.array(search_times)
    print(f"\n=== {mode} ===")
    print(f"  Encode:  n={len(enc)}  p50={np.median(enc):.1f}ms  p95={np.percentile(enc, 95):.1f}ms  max={max(enc):.1f}ms")
    print(f"  Search:  n={len(search)}  p50={np.median(search):.1f}ms  p95={np.percentile(search, 95):.1f}ms  max={max(search):.1f}ms")
    spikes = [t for t in enc_times if t > 1000]
    print(f"  Encode spikes (>1s): {len(spikes)}/{len(enc)}")
    if spikes:
        vals = ", ".join(f"{t:.0f}ms" for t in spikes[:10])
        print(f"    values: {vals}")
    slow = [t for t in search_times if t > 500]
    print(f"  Search slow (>500ms): {len(slow)}/{len(search)}")
