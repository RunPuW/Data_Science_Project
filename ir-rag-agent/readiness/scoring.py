"""
Readiness scoring.

R = sum_{i in P} w_i * m_i / sum_{i in P} w_i, where P is the observed
metric subset for the current run. Missing metrics are skipped and weights
are renormalized.
"""
from dataclasses import dataclass

import yaml

from readiness.metrics_collector import RunMetrics


@dataclass
class ReadinessScore:
    scenario: str
    score: float
    components: dict
    weights_used: dict
    missing_metrics: list


def _norm_cost(cost_usd: float, budget_usd: float) -> float:
    if cost_usd <= 0:
        return 1.0
    return max(0.0, 1.0 - cost_usd / max(budget_usd, 1e-9))


def _norm_latency(p95_ms: float, budget_ms: float) -> float:
    if p95_ms <= 0:
        return 1.0
    return max(0.0, 1.0 - p95_ms / max(budget_ms, 1e-9))


def load_scenarios(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def score_run(metrics: RunMetrics, scenario: str, config: dict) -> ReadinessScore:
    cfg = config[scenario]
    weights = cfg["weights"]
    budget_usd = cfg["budget_usd"]
    budget_ms = cfg["latency_budget_ms"]

    raw = {
        "workflow_success": metrics.workflow_success,
        "policy_compliance": metrics.policy_compliance,
        "groundedness": metrics.groundedness,
        "retrieval_hit_k": metrics.retrieval_hit_k,
        "cost": _norm_cost(metrics.cost_per_task, budget_usd),
        "latency": _norm_latency(metrics.p95_latency_ms, budget_ms),
    }

    present = {key: value for key, value in raw.items() if value is not None}
    missing = [key for key, value in raw.items() if value is None]
    used_weights = {key: weights[key] for key in present}
    weight_sum = sum(used_weights.values())
    if weight_sum <= 0:
        return ReadinessScore(scenario, 0.0, present, used_weights, missing)

    used_weights = {key: value / weight_sum for key, value in used_weights.items()}
    score = sum(used_weights[key] * present[key] for key in present)

    return ReadinessScore(
        scenario=scenario,
        score=round(score, 4),
        components={key: round(value, 4) for key, value in present.items()},
        weights_used={key: round(value, 4) for key, value in used_weights.items()},
        missing_metrics=missing,
    )
