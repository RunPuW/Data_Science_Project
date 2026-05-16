"""
Selective Early-Exit RAG: confidence-gated L10→CB routing.

Three methods:
  1. Naive L10 — unconditional early exit (baseline)
  2. Oracle Selective — use n_relevant as gate (upper bound, not deployable)
  3. Real Selective L10→CB — use L10 top_score as gate (deployable)
  4. Random Gate — random routing with same L10 usage (ablation baseline)

Usage:
    python scripts/selective_early_exit.py
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
for p in [ROOT, EXP]:
    if p not in sys.path:
        sys.path.insert(0, p)

ARTIFACT_DIR = os.path.join(EXP, "paper_artifacts")


def load_data():
    """Load RAG artifact + spans + CB, merge top_score into records."""
    artifact_path = os.path.join(ARTIFACT_DIR, "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json")
    spans_path = os.path.join(ARTIFACT_DIR, "2026-05-04_nq_open_n200_k5_gpt-4o-mini_spans.json")
    cb_path = os.path.join(ARTIFACT_DIR, "2026-05-07_nq_open_n200_closedbook_gpt-4o-mini.json")

    with open(artifact_path, encoding="utf-8") as f:
        artifact = json.load(f)
    with open(spans_path, encoding="utf-8") as f:
        spans = json.load(f)
    with open(cb_path, encoding="utf-8") as f:
        cb_data = json.load(f)

    # Extract top_score from spans
    score_map = {}
    for s in spans:
        if s.get("name") == "rag.retrieve":
            idx = s.get("query_idx")
            mode = s.get("exit_mode")
            ts = s.get("attributes", {}).get("top_score")
            if idx is not None and mode and ts is not None:
                score_map[(idx, mode)] = ts

    # Build records with scores
    l10_records = {}
    l12_records = {}

    for r in artifact["results"]["L10"]["records"]:
        if r.get("is_warmup", False):
            continue
        idx = r["query_idx"]
        r["top_score"] = score_map.get((idx, "L10"))
        l10_records[idx] = r

    for r in artifact["results"]["L12"]["records"]:
        if r.get("is_warmup", False):
            continue
        idx = r["query_idx"]
        l12_records[idx] = r

    # CB records keyed by question
    cb_records = {}
    for r in cb_data["results"]["CB"]["records"]:
        if r.get("is_warmup", False):
            continue
        cb_records[r["question"]] = r

    shared_idx = sorted(set(l10_records) & set(l12_records))
    print(f"Shared queries: {len(shared_idx)}")
    print(f"L10 with top_score: {sum(1 for i in shared_idx if l10_records[i].get('top_score') is not None)}")
    print(f"CB records: {len(cb_records)}")

    return l10_records, l12_records, cb_records, shared_idx


def eval_selective_cb(l10_records, cb_records, query_indices, tau):
    """Evaluate selective L10→CB routing with given threshold."""
    f1s = []
    ems = []
    use_l10 = 0
    use_cb = 0

    for idx in query_indices:
        r10 = l10_records[idx]
        q = r10["question"]

        ts = r10.get("top_score")
        if ts is not None and ts >= tau:
            r = r10
            use_l10 += 1
        else:
            if q in cb_records:
                r = cb_records[q]
                use_cb += 1
            else:
                # fallback to L10 if no CB record
                r = r10
                use_l10 += 1

        f1s.append(r["f1"])
        ems.append(r["em"])

    n = len(query_indices)
    return {
        "tau": tau,
        "f1": float(np.mean(f1s)),
        "em": float(np.mean(ems)),
        "use_l10_ratio": use_l10 / n if n else 0,
        "use_l10_count": use_l10,
        "use_cb_count": use_cb,
        "n": n,
    }


def eval_random_gate_cb(l10_records, cb_records, query_indices, l10_ratio, n_trials=100):
    """Evaluate random routing with same L10 usage ratio."""
    rng = np.random.RandomState(42)
    all_f1s = []
    all_ems = []

    for trial in range(n_trials):
        f1s = []
        ems = []
        for idx in query_indices:
            r10 = l10_records[idx]
            q = r10["question"]

            if rng.random() < l10_ratio:
                r = r10
            else:
                if q in cb_records:
                    r = cb_records[q]
                else:
                    r = r10

            f1s.append(r["f1"])
            ems.append(r["em"])

        all_f1s.append(np.mean(f1s))
        all_ems.append(np.mean(ems))

    return {
        "f1_mean": float(np.mean(all_f1s)),
        "f1_std": float(np.std(all_f1s)),
        "f1_min": float(np.min(all_f1s)),
        "f1_max": float(np.max(all_f1s)),
        "em_mean": float(np.mean(all_ems)),
        "em_std": float(np.std(all_ems)),
        "l10_ratio": l10_ratio,
        "n_trials": n_trials,
        "n_queries": len(query_indices),
    }


def main():
    l10_records, l12_records, cb_records, shared_idx = load_data()

    # Dev/test split (first 50 dev, rest test)
    dev_idx = shared_idx[:50]
    test_idx = shared_idx[50:]
    print(f"Dev: {len(dev_idx)}, Test: {len(test_idx)}")

    # === Baselines ===
    l10_f1 = np.mean([l10_records[i]["f1"] for i in test_idx])
    l10_em = np.mean([l10_records[i]["em"] for i in test_idx])
    l12_f1 = np.mean([l12_records[i]["f1"] for i in test_idx])
    l12_em = np.mean([l12_records[i]["em"] for i in test_idx])

    # CB baseline
    cb_f1s = [cb_records[l10_records[i]["question"]]["f1"] for i in test_idx if l10_records[i]["question"] in cb_records]
    cb_ems = [cb_records[l10_records[i]["question"]]["em"] for i in test_idx if l10_records[i]["question"] in cb_records]
    cb_f1 = np.mean(cb_f1s) if cb_f1s else 0
    cb_em = np.mean(cb_ems) if cb_ems else 0

    print(f"\n{'=' * 70}")
    print(f"Baselines (test set, n={len(test_idx)})")
    print(f"{'=' * 70}")
    print(f"  Naive L10:   F1={l10_f1:.3f}  EM={l10_em:.3f}")
    print(f"  L12 RAG:     F1={l12_f1:.3f}  EM={l12_em:.3f}")
    print(f"  Closed-book: F1={cb_f1:.3f}  EM={cb_em:.3f}")

    # === Real Selective L10→CB (top_score gate) ===
    thresholds_score = np.arange(0.30, 0.95, 0.05).tolist()

    # Dev sweep
    dev_results = []
    for tau in thresholds_score:
        res = eval_selective_cb(l10_records, cb_records, dev_idx, tau)
        dev_results.append(res)

    best_dev = max(dev_results, key=lambda x: x["f1"])
    best_tau = best_dev["tau"]

    print(f"\n{'=' * 70}")
    print(f"Selective L10→CB (top_score gate) — Dev sweep")
    print(f"{'=' * 70}")
    print(f"  {'tau':>6} {'F1':>6} {'EM':>6} {'L10%':>6}")
    for r in dev_results:
        marker = " <-- best" if r["tau"] == best_tau else ""
        print(f"  {r['tau']:>6.2f} {r['f1']:>6.3f} {r['em']:>6.3f} {r['use_l10_ratio']:>5.0%}{marker}")

    # Test with best tau
    test_result = eval_selective_cb(l10_records, cb_records, test_idx, best_tau)
    print(f"\n  Test result (tau={best_tau:.2f}, n={len(test_idx)}):")
    print(f"    F1={test_result['f1']:.3f}  EM={test_result['em']:.3f}  "
          f"L10 usage={test_result['use_l10_ratio']:.1%} ({test_result['use_l10_count']}/{test_result['n']})")

    # === Threshold robustness table (dev/test side-by-side) ===
    print(f"\n{'=' * 70}")
    print(f"Threshold Robustness (Dev vs Test)")
    print(f"{'=' * 70}")
    print(f"  {'tau':>6} {'Dev F1':>8} {'Test F1':>8} {'Test EM':>8} {'L10%':>6}")
    test_at_tau = {}
    for tau in thresholds_score:
        dev_r = next(r for r in dev_results if r["tau"] == tau)
        test_r = eval_selective_cb(l10_records, cb_records, test_idx, tau)
        test_at_tau[tau] = test_r
        marker = " <-- selected" if tau == best_tau else ""
        print(f"  {tau:>6.2f} {dev_r['f1']:>8.3f} {test_r['f1']:>8.3f} {test_r['em']:>8.3f} {test_r['use_l10_ratio']:>5.0%}{marker}")

    # === Random Gate Ablation ===
    print(f"\n{'=' * 70}")
    print(f"Random Gate Ablation (100 trials, same L10 usage)")
    print(f"{'=' * 70}")

    random_result = eval_random_gate_cb(l10_records, cb_records, test_idx, test_result["use_l10_ratio"])
    print(f"  Top-score gate:  F1={test_result['f1']:.3f}  EM={test_result['em']:.3f}")
    print(f"  Random gate:     F1={random_result['f1_mean']:.3f} ± {random_result['f1_std']:.3f}  "
          f"EM={random_result['em_mean']:.3f} ± {random_result['em_std']:.3f}")
    print(f"  L10 usage: {test_result['use_l10_ratio']:.1%} (both)")
    print(f"  F1 improvement over random: {test_result['f1'] - random_result['f1_mean']:+.3f}")

    # Random gate at multiple L10 ratios for comparison
    print(f"\n  Random gate at various L10 ratios:")
    for ratio in [0.60, 0.70, 0.80, 0.90, 1.00]:
        rr = eval_random_gate_cb(l10_records, cb_records, test_idx, ratio, n_trials=100)
        print(f"    L10={ratio:.0%}: F1={rr['f1_mean']:.3f} ± {rr['f1_std']:.3f}")

    # === Summary ===
    print(f"\n{'=' * 70}")
    print(f"Summary Table")
    print(f"{'=' * 70}")
    print(f"  {'Method':<40} {'F1':>6} {'EM':>6} {'L10%':>6}")
    print(f"  {'-'*40} {'-'*6} {'-'*6} {'-'*6}")
    print(f"  {'Naive L10':<40} {l10_f1:>6.3f} {l10_em:>6.3f} {'100%':>6}")
    print(f"  {'L12 RAG':<40} {l12_f1:>6.3f} {l12_em:>6.3f} {'0%':>6}")
    print(f"  {'Closed-book':<40} {cb_f1:>6.3f} {cb_em:>6.3f} {'N/A':>6}")
    print(f"  {f'Selective L10→CB (tau={best_tau:.2f})':<40} {test_result['f1']:>6.3f} {test_result['em']:>6.3f} "
          f"{test_result['use_l10_ratio']:>5.0%}")
    rg_label = f"Random gate (same L10%={test_result['use_l10_ratio']:.0%})"
    print(f"  {rg_label:<40} {random_result['f1_mean']:>6.3f} {random_result['em_mean']:>6.3f} "
          f"{test_result['use_l10_ratio']:>5.0%}")

    # Save
    out = {
        "baselines": {"l10_f1": float(l10_f1), "l10_em": float(l10_em),
                       "l12_f1": float(l12_f1), "l12_em": float(l12_em),
                       "cb_f1": float(cb_f1), "cb_em": float(cb_em)},
        "dev_results": dev_results,
        "selected_tau": float(best_tau),
        "test_result": test_result,
        "threshold_robustness": {str(t): test_at_tau[t] for t in test_at_tau},
        "random_gate": random_result,
    }
    out_path = os.path.join(ARTIFACT_DIR, "selective_early_exit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
