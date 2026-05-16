"""
Selective Early-Exit RAG on SciFact: confidence-gated L10→CB routing.

Uses top_score from L10 retrieval as gate. Falls back to closed-book when
L10 confidence is low.

Usage:
    python scripts/scifact_selective_early_exit.py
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
    """Load SciFact RAG artifact + spans + CB, merge top_score into records."""
    artifact_path = os.path.join(ARTIFACT_DIR, "2026-05-06_scifact_n250_k5_gpt-4o-mini.json")
    spans_path = os.path.join(ARTIFACT_DIR, "2026-05-06_scifact_n250_k5_gpt-4o-mini_spans.json")
    cb_path = os.path.join(ARTIFACT_DIR, "2026-05-07_scifact_n200_closedbook_gpt-4o-mini.json")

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

    # Build L10 records with scores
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

    # Build CB records (by question for cross-artifact matching)
    cb_records = {}
    for r in cb_data["results"]["CB"]["records"]:
        if r.get("is_warmup", False):
            continue
        cb_records[r["question"]] = r

    shared_idx = sorted(set(l10_records) & set(l12_records))
    print(f"Shared L10/L12 queries: {len(shared_idx)}")
    print(f"L10 with top_score: {sum(1 for i in shared_idx if l10_records[i].get('top_score') is not None)}")
    print(f"CB records: {len(cb_records)}")

    return l10_records, l12_records, cb_records, shared_idx


def eval_selective_cb(l10_records, cb_records, query_indices, tau):
    """Evaluate selective L10→CB routing with given threshold."""
    f1s = []
    ems = []
    use_l10 = 0
    use_cb = 0
    matched = 0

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
                r = r10
                use_l10 += 1
            matched += 1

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

    # CB baseline (match by question)
    cb_f1s = []
    cb_ems = []
    for i in test_idx:
        q = l10_records[i]["question"]
        if q in cb_records:
            cb_f1s.append(cb_records[q]["f1"])
            cb_ems.append(cb_records[q]["em"])
    cb_f1 = np.mean(cb_f1s) if cb_f1s else 0
    cb_em = np.mean(cb_ems) if cb_ems else 0

    print(f"\n{'=' * 60}")
    print(f"Baselines (test set, n={len(test_idx)})")
    print(f"{'=' * 60}")
    print(f"  Naive L10:      F1={l10_f1:.3f}  EM={l10_em:.3f}")
    print(f"  L12 RAG:        F1={l12_f1:.3f}  EM={l12_em:.3f}")
    print(f"  Closed-book:    F1={cb_f1:.3f}  EM={cb_em:.3f}  (n={len(cb_f1s)})")

    # === Dev sweep for optimal threshold ===
    thresholds = np.arange(0.30, 0.95, 0.05).tolist()

    dev_results = []
    for tau in thresholds:
        res = eval_selective_cb(l10_records, cb_records, dev_idx, tau)
        dev_results.append(res)

    best_dev = max(dev_results, key=lambda x: x["f1"])
    best_tau = best_dev["tau"]

    print(f"\n{'=' * 60}")
    print(f"Selective L10→CB (top_score gate) — Dev sweep")
    print(f"{'=' * 60}")
    for r in dev_results:
        marker = " <-- best" if r["tau"] == best_tau else ""
        print(f"  tau={r['tau']:.2f}: F1={r['f1']:.3f}  EM={r['em']:.3f}  "
              f"L10={r['use_l10_ratio']:.1%}{marker}")

    # === Test with best tau ===
    test_result = eval_selective_cb(l10_records, cb_records, test_idx, best_tau)
    print(f"\n  Test result (tau={best_tau:.2f}, n={len(test_idx)}):")
    print(f"    F1={test_result['f1']:.3f}  EM={test_result['em']:.3f}  "
          f"L10 usage={test_result['use_l10_ratio']:.1%} ({test_result['use_l10_count']}/{test_result['n']})")

    # === Test with NQ threshold (tau=0.60) ===
    nq_tau_result = eval_selective_cb(l10_records, cb_records, test_idx, 0.60)
    print(f"\n  Test result (tau=0.60 NQ threshold, n={len(test_idx)}):")
    print(f"    F1={nq_tau_result['f1']:.3f}  EM={nq_tau_result['em']:.3f}  "
          f"L10 usage={nq_tau_result['use_l10_ratio']:.1%} ({nq_tau_result['use_l10_count']}/{test_result['n']})")

    # === Summary ===
    print(f"\n{'=' * 60}")
    print(f"Summary Table (SciFact)")
    print(f"{'=' * 60}")
    print(f"  {'Method':<35} {'F1':>6} {'EM':>6} {'L10%':>6}")
    print(f"  {'-'*35} {'-'*6} {'-'*6} {'-'*6}")
    print(f"  {'Naive L10':<35} {l10_f1:>6.3f} {l10_em:>6.3f} {'100%':>6}")
    print(f"  {'L12 RAG':<35} {l12_f1:>6.3f} {l12_em:>6.3f} {'0%':>6}")
    print(f"  {'Closed-book':<35} {cb_f1:>6.3f} {cb_em:>6.3f} {'N/A':>6}")
    print(f"  {f'Selective L10→CB (tau={best_tau:.2f})':<35} {test_result['f1']:>6.3f} {test_result['em']:>6.3f} "
          f"{test_result['use_l10_ratio']:>5.0%}")
    print(f"  {f'Selective L10→CB (tau=0.60)':<35} {nq_tau_result['f1']:>6.3f} {nq_tau_result['em']:>6.3f} "
          f"{nq_tau_result['use_l10_ratio']:>5.0%}")

    # Save
    out = {
        "baselines": {"l10_f1": float(l10_f1), "l10_em": float(l10_em),
                       "l12_f1": float(l12_f1), "l12_em": float(l12_em),
                       "cb_f1": float(cb_f1), "cb_em": float(cb_em)},
        "dev_results": dev_results,
        "best_tau": float(best_tau),
        "test_result": test_result,
        "nq_tau_result": nq_tau_result,
    }
    out_path = os.path.join(ARTIFACT_DIR, "scifact_selective_early_exit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
