"""Diagnose EM=0: print first 10 per_query records with normalization."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from readiness.metrics_collector import _exact_match_nq, _normalize_nq, _token_f1_nq

ARTIFACT = os.path.join(ROOT, "readiness", "artifacts", "2026-05-03_readiness_run.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

# Use L12 data (first element)
records = data[0]["per_query"][:10]
for i, r in enumerate(records):
    q = r["question"]
    gt = r["ground_truth"]
    ans = r["answer"]
    gt_norm = _normalize_nq(gt)
    ans_norm = _normalize_nq(ans)
    em = _exact_match_nq(ans, gt)
    f1 = _token_f1_nq(ans, gt)
    print(f"\n--- Q{i+1} ---")
    print(f"  question:    {q}")
    print(f"  ground_truth: {gt!r}")
    print(f"  answer:      {ans[:120]!r}...")
    print(f"  gt_norm:     {gt_norm!r}")
    print(f"  ans_norm:    {ans_norm[:80]!r}...")
    print(f"  EM={em:.1f}  F1={f1:.4f}")
