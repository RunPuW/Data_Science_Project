"""LLM ablation summary: compute P_abs and P_strong for all models."""
import json
import sys
import numpy as np
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "experiments" / "paper_artifacts"
SUCCESS_THRESH = 0.5

MODELS = {
    "gpt-4o-mini":           "GPT-4o-mini (baseline)",
    "gpt-5.2":               "GPT-5.2",
    "deepseek-v3.2":         "DeepSeek-V3.2",
    "kimi-k2.5":             "Kimi-K2.5",
    "o4-mini":               "o4-mini (reasoning)",
}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0, centre - radius), min(1, centre + radius))


def compute_metrics(artifact_path):
    with open(artifact_path, encoding="utf-8") as f:
        data = json.load(f)

    r12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
    r10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]

    # Text-based alignment
    q2r10 = {r["question"]: r for r in r10}
    pairs = [(r, q2r10[r["question"]]) for r in r12 if r["question"] in q2r10]
    n = len(pairs)

    f1_l12 = np.mean([a["f1"] for a, _ in pairs])
    f1_l10 = np.mean([b["f1"] for _, b in pairs])

    # P_abs
    both_ok = sum(1 for a, b in pairs if a["f1"] >= SUCCESS_THRESH and b["f1"] >= SUCCESS_THRESH)
    l12_ok_fail = sum(1 for a, b in pairs if a["f1"] >= SUCCESS_THRESH and b["f1"] < SUCCESS_THRESH)
    pabs_den = both_ok + l12_ok_fail

    # P_strong
    strong_num = sum(1 for a, b in pairs
                     if a["n_relevant"] > 0 and b["n_relevant"] == 0 and b["f1"] >= SUCCESS_THRESH)
    strong_den = sum(1 for a, b in pairs
                     if a["n_relevant"] > 0 and b["n_relevant"] == 0)

    pabs = both_ok / pabs_den if pabs_den else float("nan")
    pstrong = strong_num / strong_den if strong_den else float("nan")

    return {
        "n": n, "f1_l12": f1_l12, "f1_l10": f1_l10,
        "pabs_num": both_ok, "pabs_den": pabs_den,
        "pabs": pabs, "pabs_ci": wilson_ci(both_ok, pabs_den),
        "pstrong_num": strong_num, "pstrong_den": strong_den,
        "pstrong": pstrong, "pstrong_ci": wilson_ci(strong_num, strong_den),
    }


def find_artifact(model_key):
    candidates = sorted(ARTIFACTS_DIR.glob(f"*nq_open*k5*{model_key}*.json"))
    # Exclude _spans files
    candidates = [c for c in candidates if "_spans" not in c.name]
    return candidates[-1] if candidates else None


results = {}
for model_key, model_label in MODELS.items():
    path = find_artifact(model_key)
    if path is None:
        print(f"[SKIP] {model_label}: artifact not found")
        continue
    m = compute_metrics(path)
    results[model_key] = (model_label, m)
    print(f"[OK]   {model_label}: {path.name}")

print(f"\n{'='*90}")
print("LLM ABLATION SUMMARY  (NQ Open, k=5, n~180 warm)")
print(f"{'='*90}\n")

print(f"{'Model':<30} {'n':>5} {'F1_L12':>8} {'F1_L10':>8} "
      f"{'P_abs':>7} {'P_abs_CI':>20} {'P_str':>7} {'P_str_CI':>20}")
print("-" * 105)

for model_key in MODELS:
    if model_key not in results:
        print(f"  {MODELS[model_key]:<28} {'--':>5}")
        continue
    label, m = results[model_key]
    pa_lo, pa_hi = m["pabs_ci"]
    ps_lo, ps_hi = m["pstrong_ci"]
    print(f"  {label:<28} {m['n']:>5} {m['f1_l12']:>8.3f} {m['f1_l10']:>8.3f} "
          f"{m['pabs']:>6.1%} [{pa_lo:.1%}, {pa_hi:.1%}]  "
          f"{m['pstrong']:>6.1%} [{ps_lo:.1%}, {ps_hi:.1%}]")

# Fisher test vs baseline
if "gpt-4o-mini" in results:
    print(f"\n{'='*90}")
    print("Fisher exact test vs GPT-4o-mini (P_abs)")
    print(f"{'='*90}")
    _, base = results["gpt-4o-mini"]
    for mk, (label, m) in results.items():
        if mk == "gpt-4o-mini" or m["pabs_den"] == 0:
            continue
        table = [[base["pabs_num"], base["pabs_den"] - base["pabs_num"]],
                 [m["pabs_num"], m["pabs_den"] - m["pabs_num"]]]
        _, p = fisher_exact(table)
        sig = "**" if p < 0.01 else ("*" if p < 0.05 else "ns")
        print(f"  {label:<35} p={p:.4f} {sig}")

# Pooled
print(f"\n{'='*90}")
print("Pooled P_abs across all LLMs")
print(f"{'='*90}")
tn = sum(m["pabs_num"] for _, m in results.values())
td = sum(m["pabs_den"] for _, m in results.values())
tp = tn / td if td else float("nan")
tci = wilson_ci(tn, td)
print(f"  P_abs = {tn}/{td} = {tp:.1%}  CI [{tci[0]:.1%}, {tci[1]:.1%}]")
