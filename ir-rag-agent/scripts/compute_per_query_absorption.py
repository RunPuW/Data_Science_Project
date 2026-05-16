"""Compute per-query absorption events (new framework).

Instead of ratio of means, count per-query binary events:
- absorption_rate = P(L10 E2E ok | L12 E2E ok)
- strong_absorption = P(L10 E2E ok | L12 retrieval ok, L10 retrieval fail)
"""
import json
import os
import sys
import numpy as np
from scipy.stats import binom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 1:
    ARTIFACT = sys.argv[1]
else:
    ARTIFACT = os.path.join(ROOT, "experiments", "paper_artifacts",
                            "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

records_l12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
records_l10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

# Align by question text (order may differ between L12 and L10 runs)
l10_map = {r["question"]: r for r in records_l10}
paired = [(r12, l10_map[r12["question"]]) for r12 in records_l12 if r12["question"] in l10_map]
records_l12 = [p[0] for p in paired]
records_l10 = [p[1] for p in paired]
n = len(paired)
print(f"n = {n} (paired by question text)\n")

SUCCESS_THRESH = 0.5  # F1 >= 0.5 means generation substantially correct

# -- Category 1: E2E success/failure cross-tab --
cats = {
    "both_ok": 0,
    "both_fail": 0,
    "l12_ok_l10_fail": 0,
    "l12_fail_l10_ok": 0,
}

for r12, r10 in zip(records_l12, records_l10):
    e12 = r12["f1"] >= SUCCESS_THRESH
    e10 = r10["f1"] >= SUCCESS_THRESH
    if e12 and e10:
        cats["both_ok"] += 1
    elif (not e12) and (not e10):
        cats["both_fail"] += 1
    elif e12 and not e10:
        cats["l12_ok_l10_fail"] += 1
    else:
        cats["l12_fail_l10_ok"] += 1

print("=== E2E cross-tab (F1 threshold = 0.5) ===")
for k, v in cats.items():
    print(f"  {k}: {v} ({v/n*100:.1f}%)")


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0, centre - radius), min(1, centre + radius))


# Absorption rate: P(L10 ok | L12 ok)
n_l12_ok = cats["both_ok"] + cats["l12_ok_l10_fail"]
absorption_rate = cats["both_ok"] / n_l12_ok if n_l12_ok > 0 else float("nan")
ci_lo, ci_hi = wilson_ci(cats["both_ok"], n_l12_ok)

print(f"\n=== Absorption Rate (E2E level) ===")
print(f"  P(L10 ok | L12 ok) = {cats['both_ok']}/{n_l12_ok} = {absorption_rate:.3f}")
print(f"  Wilson 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
print(f"  CI width: {ci_hi - ci_lo:.3f}")
print(f"  Interpretation: When L12 E2E succeeds, {absorption_rate*100:.1f}% of the time")
print(f"  L10 also succeeds, despite 21% NDCG drop.")

# -- Category 2: Retrieval-level absorption --
ret_cats = {
    "l12_ret_ok_l10_ret_ok": 0,
    "l12_ret_ok_l10_ret_fail": 0,
    "l12_ret_fail_l10_ret_ok": 0,
    "both_ret_fail": 0,
}

for r12, r10 in zip(records_l12, records_l10):
    r12_ok = r12["n_relevant"] > 0
    r10_ok = r10["n_relevant"] > 0
    if r12_ok and r10_ok:
        ret_cats["l12_ret_ok_l10_ret_ok"] += 1
    elif r12_ok and not r10_ok:
        ret_cats["l12_ret_ok_l10_ret_fail"] += 1
    elif not r12_ok and r10_ok:
        ret_cats["l12_ret_fail_l10_ret_ok"] += 1
    else:
        ret_cats["both_ret_fail"] += 1

print(f"\n=== Retrieval cross-tab (n_relevant > 0) ===")
for k, v in ret_cats.items():
    print(f"  {k}: {v} ({v/n*100:.1f}%)")

# Strong absorption: L12 retrieval ok, L10 retrieval fail, but L10 E2E ok
strong_abs = 0
strong_total = 0
for r12, r10 in zip(records_l12, records_l10):
    l12_ret_ok = r12["n_relevant"] > 0
    l10_ret_ok = r10["n_relevant"] > 0
    l10_e2e_ok = r10["f1"] >= SUCCESS_THRESH
    if l12_ret_ok and not l10_ret_ok:
        strong_total += 1
        if l10_e2e_ok:
            strong_abs += 1

print(f"\n=== Strong Absorption Events ===")
print(f"  L12 retrieval ok, L10 retrieval fail: {strong_total}")
if strong_total > 0:
    rate = strong_abs / strong_total
    ci_lo, ci_hi = wilson_ci(strong_abs, strong_total)
    print(f"  Of these, L10 E2E still succeeds: {strong_abs} ({rate*100:.1f}%)")
    print(f"  Wilson 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"  CI width: {ci_hi - ci_lo:.3f}")
    print(f"  This is the strongest evidence of absorption.")
else:
    print(f"  No strong absorption events found (retrieval hit@k too similar).")

# -- Fallback: using EM instead of F1 --
print(f"\n=== EM-based cross-tab (threshold: exact match) ===")
em_cats = {"both_ok": 0, "both_fail": 0, "l12_ok_l10_fail": 0, "l12_fail_l10_ok": 0}
for r12, r10 in zip(records_l12, records_l10):
    e12 = r12["em"] > 0
    e10 = r10["em"] > 0
    if e12 and e10:
        em_cats["both_ok"] += 1
    elif (not e12) and (not e10):
        em_cats["both_fail"] += 1
    elif e12 and not e10:
        em_cats["l12_ok_l10_fail"] += 1
    else:
        em_cats["l12_fail_l10_ok"] += 1

for k, v in em_cats.items():
    print(f"  {k}: {v} ({v/n*100:.1f}%)")

n_l12_em_ok = em_cats["both_ok"] + em_cats["l12_ok_l10_fail"]
if n_l12_em_ok > 0:
    em_rate = em_cats["both_ok"] / n_l12_em_ok
    ci_lo, ci_hi = wilson_ci(em_cats["both_ok"], n_l12_em_ok)
    print(f"\n  EM absorption rate: {em_cats['both_ok']}/{n_l12_em_ok} = {em_rate:.3f}")
    print(f"  Wilson 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
