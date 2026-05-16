"""Quick check: F1-based vs EM-based absorption CI width."""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from absorption import compute_absorption, bootstrap_absorption_ci

# Latest artifact
ARTIFACT = os.path.join(ROOT, "experiments", "paper_artifacts",
                        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

NDCG_L12, NDCG_L10 = 0.5239, 0.4149

for mode in ["L12", "L10"]:
    recs = [r for r in data["results"][mode]["records"] if not r["is_warmup"]]
    print(f"\n{mode}: {len(recs)} warm records")
    print(f"  EM  mean={np.mean([r['em'] for r in recs]):.4f}")
    print(f"  F1  mean={np.mean([r['f1'] for r in recs]):.4f}")

# Extract warm records
warm12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
warm10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

em12 = [r["em"] for r in warm12]
em10 = [r["em"] for r in warm10]
f1_12 = [r["f1"] for r in warm12]
f1_10 = [r["f1"] for r in warm10]

# EM-based absorption
em_point = compute_absorption(np.mean(em12), np.mean(em10), NDCG_L12, NDCG_L10)
em_ci = bootstrap_absorption_ci(em12, em10, NDCG_L12, NDCG_L10)
em_width = em_ci["ci95_high"] - em_ci["ci95_low"]

print(f"\n{'='*60}")
print(f"EM-based absorption: {em_point['absorption']:.3f}")
print(f"  95% CI: [{em_ci['ci95_low']:.3f}, {em_ci['ci95_high']:.3f}]")
print(f"  CI width: {em_width:.3f}")

# F1-based absorption
f1_point = compute_absorption(np.mean(f1_12), np.mean(f1_10), NDCG_L12, NDCG_L10)
f1_ci = bootstrap_absorption_ci(f1_12, f1_10, NDCG_L12, NDCG_L10)
f1_width = f1_ci["ci95_high"] - f1_ci["ci95_low"]

print(f"\nF1-based absorption: {f1_point['absorption']:.3f}")
print(f"  95% CI: [{f1_ci['ci95_low']:.3f}, {f1_ci['ci95_high']:.3f}]")
print(f"  CI width: {f1_width:.3f}")

# Deltas
print(f"\n{'='*60}")
print(f"dEM(rel)  = {em_point['delta_em_rel']*100:+.1f}%")
print(f"dF1(rel)  = {f1_point['delta_em_rel']*100:+.1f}%")
print(f"dNDCG(rel)= {em_point['delta_ndcg_rel']*100:+.1f}%")

# Verdict
print(f"\n{'='*60}")
if f1_width < 0.4:
    print(f"VERDICT: F1 CI width={f1_width:.3f} < 0.4 -> paper-grade with F1 as primary metric")
elif f1_width < 0.7:
    print(f"VERDICT: F1 CI width={f1_width:.3f} in [0.4, 0.7] -> borderline, consider n=400")
else:
    print(f"VERDICT: F1 CI width={f1_width:.3f} > 0.7 -> must expand to n=600+")
