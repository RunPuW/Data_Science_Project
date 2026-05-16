"""Diagnose signal strength: paired t-test, Cohen's d, required n."""
import json
import os
import sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "experiments", "paper_artifacts",
                        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

records_l12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
records_l10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

f1_l12 = np.array([r["f1"] for r in records_l12])
f1_l10 = np.array([r["f1"] for r in records_l10])
em_l12 = np.array([r["em"] for r in records_l12])
em_l10 = np.array([r["em"] for r in records_l10])

print(f"n(L12)={len(records_l12)}, n(L10)={len(records_l10)}")
print()

for name, arr12, arr10 in [("F1", f1_l12, f1_l10), ("EM", em_l12, em_l10)]:
    n = min(len(arr12), len(arr10))
    a12, a10 = arr12[:n], arr10[:n]
    diff = a12 - a10
    mean_diff = diff.mean()
    std_diff = diff.std(ddof=1)
    sem = std_diff / np.sqrt(n)

    t_stat, p_val = stats.ttest_rel(a12, a10)
    d = mean_diff / std_diff if std_diff > 0 else 0.0

    if abs(d) > 0.01:
        n_required = ((1.96 + 0.84) / d) ** 2
    else:
        n_required = float("inf")

    print(f"=== {name} ===")
    print(f"  L12 mean: {a12.mean():.4f}")
    print(f"  L10 mean: {a10.mean():.4f}")
    print(f"  Paired d mean: {mean_diff:+.4f}")
    print(f"  Paired d std:  {std_diff:.4f}")
    print(f"  SEM:           {sem:.4f}")
    print(f"  t-stat: {t_stat:.3f}")
    print(f"  p-value: {p_val:.6f}")
    print(f"  Cohen's d: {d:.3f}")
    print(f"  Required n for 80% power (alpha=0.05): {n_required:.0f}")
    print()

# Alignment check
print("Query order alignment check:")
print(f"  L12[0]  = {records_l12[0]['question'][:70]}")
print(f"  L10[0]  = {records_l10[0]['question'][:70]}")
print(f"  L12[10] = {records_l12[10]['question'][:70]}")
print(f"  L10[10] = {records_l10[10]['question'][:70]}")
aligned = records_l12[0]["question"] == records_l10[0]["question"]
print(f"  Aligned: {aligned}")

if not aligned:
    print("\n  WARNING: queries not aligned! Building alignment by question text...")
    l10_map = {r["question"]: r for r in records_l10}
    paired_l12, paired_l10 = [], []
    for r12 in records_l12:
        if r12["question"] in l10_map:
            paired_l12.append(r12)
            paired_l10.append(l10_map[r12["question"]])
    print(f"  Paired: {len(paired_l12)} / {len(records_l12)}")
