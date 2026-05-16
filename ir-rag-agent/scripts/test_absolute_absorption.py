"""Test absolute-delta absorption CI width."""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "experiments", "paper_artifacts",
                        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

NDCG_L12, NDCG_L10 = 0.5239, 0.4149

warm12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
warm10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

f1_l12 = np.array([r["f1"] for r in warm12])
f1_l10 = np.array([r["f1"] for r in warm10])
em_l12 = np.array([r["em"] for r in warm12])
em_l10 = np.array([r["em"] for r in warm10])


def absorption_abs(m12, m10, ndcg12, ndcg10):
    d = abs(m10 - m12)
    d_ndcg = abs(ndcg10 - ndcg12)
    if d_ndcg < 0.01:
        return float("nan")
    return 1 - d / d_ndcg


# Point estimates
f1_point = absorption_abs(f1_l12.mean(), f1_l10.mean(), NDCG_L12, NDCG_L10)
em_point = absorption_abs(em_l12.mean(), em_l10.mean(), NDCG_L12, NDCG_L10)

print(f"F1: L12={f1_l12.mean():.4f}, L10={f1_l10.mean():.4f}")
print(f"EM: L12={em_l12.mean():.4f}, L10={em_l10.mean():.4f}")
print(f"dF1(abs)   = {f1_l10.mean() - f1_l12.mean():+.4f}")
print(f"dEM(abs)   = {em_l10.mean() - em_l12.mean():+.4f}")
print(f"dNDCG(abs) = {NDCG_L10 - NDCG_L12:+.4f}")
print(f"\nAbsorption (absolute, F1): {f1_point:.3f}")
print(f"Absorption (absolute, EM): {em_point:.3f}")

# Bootstrap
rng = np.random.default_rng(42)
N = 5000
f1_samples = []
em_samples = []
for _ in range(N):
    idx = rng.integers(0, len(f1_l12), len(f1_l12))
    f1_samples.append(absorption_abs(f1_l12[idx].mean(), f1_l10[idx].mean(),
                                      NDCG_L12, NDCG_L10))
    em_samples.append(absorption_abs(em_l12[idx].mean(), em_l10[idx].mean(),
                                      NDCG_L12, NDCG_L10))

f1_samples = np.array([s for s in f1_samples if not np.isnan(s)])
em_samples = np.array([s for s in em_samples if not np.isnan(s)])

f1_lo, f1_hi = np.percentile(f1_samples, 2.5), np.percentile(f1_samples, 97.5)
em_lo, em_hi = np.percentile(em_samples, 2.5), np.percentile(em_samples, 97.5)

print(f"\n{'='*60}")
print(f"F1 absolute absorption CI: [{f1_lo:.3f}, {f1_hi:.3f}]  width={f1_hi-f1_lo:.3f}")
print(f"EM absolute absorption CI: [{em_lo:.3f}, {em_hi:.3f}]  width={em_hi-em_lo:.3f}")
print(f"\nComparison (relative-delta versions):")
print(f"  F1 relative: [-0.451, 1.000]  width=1.451")
print(f"  EM relative: [-0.837, 1.000]  width=1.837")
