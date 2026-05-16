"""
Per-query parametric vs retrieval-driven analysis.

Classifies each query into one of four categories:
  P (Parametric): closed-book ok AND L10 E2E ok  → LLM used parametric knowledge
  R (Retrieval):  closed-book fail AND L10 E2E ok → L10 retrieval helped
  F (Fallback):   closed-book ok AND L10 E2E fail → L10 retrieval hurt
  B (Both fail):  both fail

Usage:
    python scripts/parametric_vs_retrieval.py \
        --closed_book experiments/paper_artifacts/2026-05-07_nq_open_n200_closedbook_gpt-4o-mini.json \
        --rag experiments/paper_artifacts/2026-05-04_nq_open_n200_k5_gpt-4o-mini.json \
        --exit L10
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def wilson_ci(p_hat: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = p_hat / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0, center - margin), min(1, center + margin)


def main():
    parser = argparse.ArgumentParser(description="Parametric vs retrieval-driven analysis")
    parser.add_argument("--closed_book", required=True, help="Path to closed-book artifact JSON")
    parser.add_argument("--rag", required=True, help="Path to RAG artifact JSON")
    parser.add_argument("--exit", default="L10", choices=["L10", "L12"], help="Which exit to compare")
    parser.add_argument("--threshold", type=float, default=0.5, help="F1 threshold for 'ok'")
    args = parser.parse_args()

    # Load closed-book results
    with open(args.closed_book, encoding="utf-8") as f:
        cb_data = json.load(f)
    cb_records = [r for r in cb_data["results"]["CB"]["records"] if not r["is_warmup"]]
    cb_map = {r["question"]: r for r in cb_records}

    # Load RAG results
    with open(args.rag, encoding="utf-8") as f:
        rag_data = json.load(f)
    rag_records = [r for r in rag_data["results"][args.exit]["records"] if not r["is_warmup"]]
    rag_map = {r["question"]: r for r in rag_records}

    # Pair by question text
    shared = set(cb_map) & set(rag_map)
    print(f"Paired queries: {len(shared)} (CB: {len(cb_map)}, RAG {args.exit}: {len(rag_map)})")

    # Classify
    cats = {"P": [], "R": [], "F": [], "B": []}
    for q in shared:
        cb_ok = cb_map[q]["f1"] >= args.threshold
        rag_ok = rag_map[q]["f1"] >= args.threshold
        if cb_ok and rag_ok:
            cats["P"].append(q)
        elif not cb_ok and rag_ok:
            cats["R"].append(q)
        elif cb_ok and not rag_ok:
            cats["F"].append(q)
        else:
            cats["B"].append(q)

    n = len(shared)
    print(f"\n{'=' * 60}")
    print(f"Per-Query Classification (F1 threshold = {args.threshold})")
    print(f"{'=' * 60}")
    for k, label in [("P", "Parametric"), ("R", "Retrieval-driven"), ("F", "Fallback (retrieval hurt)"), ("B", "Both fail")]:
        count = len(cats[k])
        pct = count / n * 100 if n else 0
        print(f"  {k} ({label}): {count} ({pct:.1f}%)")

    # Key ratios
    pr_total = len(cats["P"]) + len(cats["R"])
    if pr_total > 0:
        r_ratio = len(cats["R"]) / pr_total
        p_ratio = len(cats["P"]) / pr_total
        lo_r, hi_r = wilson_ci(len(cats["R"]), pr_total)
        lo_p, hi_p = wilson_ci(len(cats["P"]), pr_total)
        print(f"\n{'=' * 60}")
        print(f"Among successful queries (P+R = {pr_total})")
        print(f"{'=' * 60}")
        print(f"  Retrieval-driven:  {len(cats['R'])}/{pr_total} = {r_ratio:.1%} [{lo_r:.1%}, {hi_r:.1%}]")
        print(f"  Parametric-driven: {len(cats['P'])}/{pr_total} = {p_ratio:.1%} [{lo_p:.1%}, {hi_p:.1%}]")

    # Comparison with closed-book overall
    cb_em_vals = [cb_map[q]["em"] for q in shared]
    cb_f1_vals = [cb_map[q]["f1"] for q in shared]
    rag_em_vals = [rag_map[q]["em"] for q in shared]
    rag_f1_vals = [rag_map[q]["f1"] for q in shared]

    import numpy as np
    cb_em = np.mean(cb_em_vals)
    cb_f1 = np.mean(cb_f1_vals)
    rag_em = np.mean(rag_em_vals)
    rag_f1 = np.mean(rag_f1_vals)

    print(f"\n{'=' * 60}")
    print(f"Mean Performance Comparison")
    print(f"{'=' * 60}")
    print(f"  Closed-book:  EM={cb_em:.3f}  F1={cb_f1:.3f}")
    print(f"  RAG ({args.exit}):    EM={rag_em:.3f}  F1={rag_f1:.3f}")
    print(f"  ΔEM: {rag_em - cb_em:+.3f}  ΔF1: {rag_f1 - cb_f1:+.3f}")

    # Fallback analysis
    if cats["F"]:
        print(f"\n{'=' * 60}")
        print(f"Fallback Analysis (retrieval hurt: CB ok but RAG fail)")
        print(f"{'=' * 60}")
        f_cb_f1 = [cb_map[q]["f1"] for q in cats["F"]]
        f_rag_f1 = [rag_map[q]["f1"] for q in cats["F"]]
        print(f"  Count: {len(cats['F'])}")
        print(f"  Mean CB F1: {np.mean(f_cb_f1):.3f}")
        print(f"  Mean RAG F1: {np.mean(f_rag_f1):.3f}")


if __name__ == "__main__":
    main()
