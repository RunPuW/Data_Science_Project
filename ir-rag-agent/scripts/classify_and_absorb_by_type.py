"""Classify NQ queries by type and compute per-type absorption.

Usage:
    python scripts/classify_and_absorb_by_type.py
    python scripts/classify_and_absorb_by_type.py --artifact path/to/artifact.json
    python scripts/classify_and_absorb_by_type.py --classify_only
    python scripts/classify_and_absorb_by_type.py --absorb_only
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for p in [SRC, ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

CLASSIFIER_PROMPT = """\
Classify the following question into ONE of these categories:

1. PERSON_FACTOID  - asking about a specific person (who wrote, who invented)
2. ENTITY_FACTOID  - asking about a non-person entity (what is, where is)
3. TIME_SENSITIVE  - answer is a date, year, or time period
4. NUMERIC         - answer is a number, count, or quantity
5. DEFINITION      - asking what something means or is defined as
6. CAUSAL          - asking why or how something happens
7. LIST            - asking for multiple items or a list
8. OTHER           - does not fit any category above

Output ONLY the category label. Nothing else.

Question: {question}
Category:"""

VALID_LABELS = {
    "PERSON_FACTOID", "ENTITY_FACTOID", "TIME_SENSITIVE", "NUMERIC",
    "DEFINITION", "CAUSAL", "LIST", "OTHER",
}


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0, centre - radius), min(1, centre + radius))


def classify_queries(records, llm, out_path, batch_delay=0.5):
    """Classify all queries and save to JSON."""
    from tqdm import tqdm

    classifications = {}
    errors = 0

    for r in tqdm(records, desc="Classifying"):
        q = r["question"]
        try:
            resp = llm.invoke(CLASSIFIER_PROMPT.format(question=q))
            label = resp.content.strip().upper().replace(" ", "_")
            if label not in VALID_LABELS:
                label = "OTHER"
            classifications[q] = label
        except Exception as e:
            print(f"  [WARN] classify error: {e}")
            classifications[q] = "OTHER"
            errors += 1
        time.sleep(batch_delay)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(classifications, f, indent=2, ensure_ascii=False)

    print(f"\nClassified {len(classifications)} queries ({errors} errors)")
    print(f"Saved to {out_path}")

    # Distribution
    from collections import Counter
    counts = Counter(classifications.values())
    print("\nDistribution:")
    for label, cnt in counts.most_common():
        print(f"  {label}: {cnt}")

    return classifications


def compute_absorption_by_type(records_l12, records_l10, classifications, threshold=0.5):
    """Compute P_abs and P_strong per query type."""
    l10_map = {r["question"]: r for r in records_l10}
    paired = []
    for r12 in records_l12:
        q = r12["question"]
        if q in l10_map:
            paired.append((r12, l10_map[q]))

    print(f"\nPaired: {len(paired)} queries")

    # Group by type
    type_groups = {}
    for r12, r10 in paired:
        qtype = classifications.get(r12["question"], "OTHER")
        type_groups.setdefault(qtype, []).append((r12, r10))

    results = []
    print(f"\n{'Type':<20} {'n':>4} {'n_L12ok':>8} {'both_ok':>8} "
          f"{'P_abs':>10} {'95% CI':>18} {'P_strong':>10}")
    print("-" * 100)

    for qtype in sorted(type_groups.keys()):
        group = type_groups[qtype]
        n = len(group)

        # P_abs: P(L10 E2E ok | L12 E2E ok)
        n_l12_ok = 0
        both_ok = 0
        for r12, r10 in group:
            if r12["f1"] >= threshold:
                n_l12_ok += 1
                if r10["f1"] >= threshold:
                    both_ok += 1

        if n_l12_ok > 0:
            p_abs = both_ok / n_l12_ok
            ci_lo, ci_hi = wilson_ci(both_ok, n_l12_ok)
        else:
            p_abs = float("nan")
            ci_lo, ci_hi = 0.0, 1.0

        # P_strong: P(L10 E2E ok | L12 ret ok, L10 ret fail)
        strong_n = 0
        strong_ok = 0
        for r12, r10 in group:
            if r12["n_relevant"] > 0 and r10["n_relevant"] == 0:
                strong_n += 1
                if r10["f1"] >= threshold:
                    strong_ok += 1

        p_strong = strong_ok / strong_n if strong_n > 0 else float("nan")

        ci_str = f"[{ci_lo:.1%}, {ci_hi:.1%}]"
        ps_str = f"{p_strong:.1%} ({strong_ok}/{strong_n})" if strong_n > 0 else "N/A"

        print(f"{qtype:<20} {n:>4} {n_l12_ok:>8} {both_ok:>8} "
              f"{p_abs:>9.1%} {ci_str:>18} {ps_str:>10}")

        results.append({
            "type": qtype,
            "n": n,
            "n_l12_ok": n_l12_ok,
            "both_ok": both_ok,
            "p_abs": p_abs,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "strong_n": strong_n,
            "strong_ok": strong_ok,
            "p_strong": p_strong if strong_n > 0 else None,
        })

    return results


def main():
    ap = argparse.ArgumentParser(description="Query type classification + per-type absorption")
    ap.add_argument("--artifact", default=os.path.join(
        ROOT, "experiments", "paper_artifacts",
        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json"))
    ap.add_argument("--types_path", default=os.path.join(
        ROOT, "experiments", "paper_artifacts", "nq_query_types.json"))
    ap.add_argument("--classify_only", action="store_true")
    ap.add_argument("--absorb_only", action="store_true")
    ap.add_argument("--llm", default="gpt-5.2",
                    help="LLM for classification (default: gpt-5.2)")
    ap.add_argument("--batch_delay", type=float, default=0.5,
                    help="Seconds between LLM calls")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))

    # Load artifact
    with open(args.artifact, encoding="utf-8") as f:
        data = json.load(f)

    records_l12 = [r for r in data["results"]["L12"]["records"] if not r["is_warmup"]]
    records_l10 = [r for r in data["results"]["L10"]["records"] if not r["is_warmup"]]
    print(f"Loaded {len(records_l12)} L12 records, {len(records_l10)} L10 records")

    # Classify
    if not args.absorb_only:
        from experiments.llm_factory import make_llm
        llm = make_llm(args.llm, max_tokens=16)
        classifications = classify_queries(records_l12, llm, args.types_path, args.batch_delay)
    else:
        with open(args.types_path, encoding="utf-8") as f:
            classifications = json.load(f)
        print(f"Loaded {len(classifications)} classifications from {args.types_path}")

    if args.classify_only:
        return

    # Compute per-type absorption
    results = compute_absorption_by_type(records_l12, records_l10, classifications)

    # Save results
    out_path = args.types_path.replace(".json", "_absorption.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved absorption results to {out_path}")


if __name__ == "__main__":
    main()
