"""
Confidence distribution plot: NQ vs SciFact L10 top-1 similarity score.

Usage:
    python scripts/plot_confidence_distribution.py
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(ROOT, "experiments", "paper_artifacts")


def load_scores(spans_path):
    """Extract L10 top_score from OTEL spans."""
    with open(spans_path, encoding="utf-8") as f:
        spans = json.load(f)
    scores = []
    for s in spans:
        if s.get("name") == "rag.retrieve" and s.get("exit_mode") == "L10":
            ts = s.get("attributes", {}).get("top_score")
            if ts is not None:
                scores.append(ts)
    return np.array(scores)


def main():
    nq_scores = load_scores(os.path.join(ARTIFACT_DIR, "2026-05-04_nq_open_n200_k5_gpt-4o-mini_spans.json"))
    sf_scores = load_scores(os.path.join(ARTIFACT_DIR, "2026-05-06_scifact_n250_k5_gpt-4o-mini_spans.json"))

    tau = 0.60

    print(f"NQ Open L10 top_score: n={len(nq_scores)}")
    print(f"  mean={np.mean(nq_scores):.3f}, median={np.median(nq_scores):.3f}")
    print(f"  min={np.min(nq_scores):.3f}, max={np.max(nq_scores):.3f}")
    print(f"  < tau={tau}: {np.sum(nq_scores < tau)} ({np.mean(nq_scores < tau):.1%})")
    print(f"  >= tau={tau}: {np.sum(nq_scores >= tau)} ({np.mean(nq_scores >= tau):.1%})")

    print(f"\nSciFact L10 top_score: n={len(sf_scores)}")
    print(f"  mean={np.mean(sf_scores):.3f}, median={np.median(sf_scores):.3f}")
    print(f"  min={np.min(sf_scores):.3f}, max={np.max(sf_scores):.3f}")
    print(f"  < tau={tau}: {np.sum(sf_scores < tau)} ({np.mean(sf_scores < tau):.1%})")
    print(f"  >= tau={tau}: {np.sum(sf_scores >= tau)} ({np.mean(sf_scores >= tau):.1%})")

    # Histogram bins
    bins = np.arange(0.2, 1.05, 0.05)
    nq_hist, _ = np.histogram(nq_scores, bins=bins)
    sf_hist, _ = np.histogram(sf_scores, bins=bins)

    print(f"\n=== Distribution Table ===")
    print(f"  {'Bin':>12} {'NQ':>6} {'NQ%':>6} {'SciFact':>8} {'SF%':>6}")
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        nq_pct = nq_hist[i] / len(nq_scores) * 100
        sf_pct = sf_hist[i] / len(sf_scores) * 100
        marker = " <-- tau" if lo <= tau < hi else ""
        print(f"  [{lo:.2f},{hi:.2f}): {nq_hist[i]:>6} {nq_pct:>5.1f}% {sf_hist[i]:>8} {sf_pct:>5.1f}%{marker}")

    # ASCII bar chart
    print(f"\n=== NQ Open ===")
    max_pct = max(nq_hist) / len(nq_scores) * 100
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        pct = nq_hist[i] / len(nq_scores) * 100
        bar = "#" * int(pct / max_pct * 40)
        marker = " <-- tau" if lo <= tau < hi else ""
        print(f"  [{lo:.2f},{hi:.2f}) {bar} {pct:.1f}%{marker}")

    print(f"\n=== SciFact ===")
    max_pct = max(sf_hist) / len(sf_scores) * 100
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        pct = sf_hist[i] / len(sf_scores) * 100
        bar = "#" * int(pct / max_pct * 40) if pct > 0 else ""
        marker = " <-- tau" if lo <= tau < hi else ""
        print(f"  [{lo:.2f},{hi:.2f}) {bar} {pct:.1f}%{marker}")

    # Save data for plotting
    out = {
        "nq": {"scores": nq_scores.tolist(), "n": len(nq_scores),
               "mean": float(np.mean(nq_scores)), "median": float(np.median(nq_scores))},
        "scifact": {"scores": sf_scores.tolist(), "n": len(sf_scores),
                    "mean": float(np.mean(sf_scores)), "median": float(np.median(sf_scores))},
        "tau": tau,
        "nq_below_tau": int(np.sum(nq_scores < tau)),
        "nq_above_tau": int(np.sum(nq_scores >= tau)),
        "sf_below_tau": int(np.sum(sf_scores < tau)),
        "sf_above_tau": int(np.sum(sf_scores >= tau)),
    }
    out_path = os.path.join(ARTIFACT_DIR, "confidence_distribution.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
