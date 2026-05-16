"""Paper-grade absorption ratio with statistical guards.

Core formula: absorption = 1 - |dEM/EM_L12| / |dNDCG/NDCG_L12|

Guards:
  1. |dNDCG/NDCG| < min_ndcg_drop_rel -> unstable ratio, return NaN
  2. dEM and dNDCG same sign required; opposite signs -> anomaly
"""
import numpy as np


def compute_absorption(
    em_l12: float,
    em_l10: float,
    ndcg_l12: float,
    ndcg_l10: float,
    min_ndcg_drop_rel: float = 0.05,
) -> dict:
    """Point estimate of absorption ratio with sanity guards.

    Returns dict with keys:
      delta_em_rel, delta_ndcg_rel, absorption, guard_status
    """
    d_em = (em_l10 - em_l12) / em_l12 if em_l12 else 0.0
    d_ndcg = (ndcg_l10 - ndcg_l12) / ndcg_l12 if ndcg_l12 else 0.0

    result = {
        "delta_em_rel": d_em,
        "delta_ndcg_rel": d_ndcg,
        "absorption": float("nan"),
        "guard_status": "ok",
    }

    if abs(d_ndcg) < min_ndcg_drop_rel:
        result["guard_status"] = "ndcg_drop_too_small"
        return result

    # EM improved despite retrieval drop -> full absorption (capped)
    if d_em > 0 and d_ndcg < 0:
        result["guard_status"] = "em_improved_despite_retrieval_drop"
        result["absorption"] = 1.0
        return result

    # Retrieval improved but EM dropped -> anomaly
    if d_em < 0 and d_ndcg > 0:
        result["guard_status"] = "anomaly_signs_differ"
        return result

    result["absorption"] = 1.0 - abs(d_em) / abs(d_ndcg)
    return result


def bootstrap_absorption_ci(
    em12_scores,
    em10_scores,
    ndcg_l12: float,
    ndcg_l10: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap 95% CI for absorption ratio.

    Resamples per-query EM scores, recomputes absorption n_boot times.

    Returns dict with keys:
      absorption_mean, ci95_low, ci95_high, n_valid, guard_warnings
    """
    rng = np.random.default_rng(seed)
    em12_scores = np.asarray(em12_scores, dtype=float)
    em10_scores = np.asarray(em10_scores, dtype=float)

    abs_samples = []
    statuses = []
    for _ in range(n_boot):
        idx12 = rng.integers(0, len(em12_scores), len(em12_scores))
        idx10 = rng.integers(0, len(em10_scores), len(em10_scores))
        result = compute_absorption(
            em12_scores[idx12].mean(),
            em10_scores[idx10].mean(),
            ndcg_l12,
            ndcg_l10,
        )
        if not np.isnan(result["absorption"]):
            abs_samples.append(result["absorption"])
        statuses.append(result["guard_status"])

    valid = len(abs_samples)
    if valid < n_boot * 0.9:
        return {
            "absorption_mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n_valid": valid,
            "guard_warnings": {
                s: statuses.count(s) for s in set(statuses) if s != "ok"
            },
        }

    return {
        "absorption_mean": float(np.mean(abs_samples)),
        "ci95_low": float(np.percentile(abs_samples, 2.5)),
        "ci95_high": float(np.percentile(abs_samples, 97.5)),
        "n_valid": valid,
        "guard_warnings": {},
    }
