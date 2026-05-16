"""Check per-query F1 distribution to understand why std is so high."""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "experiments", "paper_artifacts",
                        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")

with open(ARTIFACT, encoding="utf-8") as f:
    data = json.load(f)

warm12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
warm10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

# Align by question
l10_map = {r["question"]: r for r in warm10}
paired = [(r12, l10_map[r12["question"]]) for r12 in warm12 if r12["question"] in l10_map]

f1_12 = np.array([r12["f1"] for r12, _ in paired])
f1_10 = np.array([r10["f1"] for _, r10 in paired])
diff = f1_12 - f1_10

print(f"Paired n = {len(paired)}")
print(f"\nF1_L12 distribution:")
print(f"  mean={f1_12.mean():.4f}, std={f1_12.std(ddof=1):.4f}")
print(f"  quartiles: {np.percentile(f1_12, [0, 25, 50, 75, 100])}")
print(f"  zeros: {(f1_12 == 0).sum()} / {len(f1_12)} ({(f1_12 == 0).mean()*100:.1f}%)")
print(f"  ones:  {(f1_12 == 1).sum()} / {len(f1_12)} ({(f1_12 == 1).mean()*100:.1f}%)")

print(f"\nF1_L10 distribution:")
print(f"  mean={f1_10.mean():.4f}, std={f1_10.std(ddof=1):.4f}")
print(f"  quartiles: {np.percentile(f1_10, [0, 25, 50, 75, 100])}")
print(f"  zeros: {(f1_10 == 0).sum()} / {len(f1_10)} ({(f1_10 == 0).mean()*100:.1f}%)")
print(f"  ones:  {(f1_10 == 1).sum()} / {len(f1_10)} ({(f1_10 == 1).mean()*100:.1f}%)")

print(f"\nPer-query diff (L12 - L10):")
print(f"  mean={diff.mean():+.4f}, std={diff.std(ddof=1):.4f}")
print(f"  quartiles: {np.percentile(diff, [0, 25, 50, 75, 100])}")
print(f"  positive (L12 better): {(diff > 0).sum()} ({(diff > 0).mean()*100:.1f}%)")
print(f"  negative (L10 better): {(diff < 0).sum()} ({(diff < 0).mean()*100:.1f}%)")
print(f"  zero (tied):           {(diff == 0).sum()} ({(diff == 0).mean()*100:.1f}%)")

# How many queries have BOTH F1 > 0?
both_nonzero = (f1_12 > 0) & (f1_10 > 0)
print(f"\nQueries with both F1 > 0: {both_nonzero.sum()} ({both_nonzero.mean()*100:.1f}%)")
if both_nonzero.sum() > 0:
    diff_both = f1_12[both_nonzero] - f1_10[both_nonzero]
    print(f"  Among these: dF1 mean={diff_both.mean():+.4f}, std={diff_both.std(ddof=1):.4f}")
    from scipy import stats
    t, p = stats.ttest_rel(f1_12[both_nonzero], f1_10[both_nonzero])
    d = diff_both.mean() / diff_both.std(ddof=1)
    print(f"  Paired t: t={t:.3f}, p={p:.4f}, Cohen's d={d:.3f}")
