"""
CI gate decisions for readiness runs.
"""
from dataclasses import dataclass

import yaml

from readiness.metrics_collector import RunMetrics
from readiness.scoring import ReadinessScore


@dataclass
class GateDecision:
    decision: str
    scenario: str
    readiness_score: float
    hard_gates: dict
    soft_gates: dict
    reasons: list


def load_thresholds(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_gates(
    metrics: RunMetrics,
    score: ReadinessScore,
    thresholds: dict,
) -> GateDecision:
    reasons = []
    hard_gates = {}
    soft_gates = {}

    hard_cfg = thresholds.get("hard_gates", {})
    if "policy_compliance_min" in hard_cfg:
        ok = metrics.policy_compliance >= hard_cfg["policy_compliance_min"]
        hard_gates["policy_compliance"] = ok
        if not ok:
            reasons.append(
                f"HARD: policy_compliance {metrics.policy_compliance:.4f} "
                f"< {hard_cfg['policy_compliance_min']}"
            )

    if "workflow_success_min" in hard_cfg:
        ok = metrics.workflow_success >= hard_cfg["workflow_success_min"]
        hard_gates["workflow_success"] = ok
        if not ok:
            reasons.append(
                f"HARD: workflow_success {metrics.workflow_success:.4f} "
                f"< {hard_cfg['workflow_success_min']}"
            )

    if "workflow_success_em_min" in hard_cfg:
        ok = metrics.workflow_success_em >= hard_cfg["workflow_success_em_min"]
        hard_gates["workflow_success_em"] = ok
        if not ok:
            reasons.append(
                f"HARD: workflow_success_em {metrics.workflow_success_em:.4f} "
                f"< {hard_cfg['workflow_success_em_min']}"
            )

    soft_cfg = thresholds.get("soft_gates", {})
    if "groundedness_min" in soft_cfg and metrics.groundedness is not None:
        ok = metrics.groundedness >= soft_cfg["groundedness_min"]
        soft_gates["groundedness"] = ok
        if not ok:
            reasons.append(
                f"SOFT: groundedness {metrics.groundedness:.4f} "
                f"< {soft_cfg['groundedness_min']}"
            )

    if "retrieval_hit_k_min" in soft_cfg:
        ok = metrics.retrieval_hit_k >= soft_cfg["retrieval_hit_k_min"]
        soft_gates["retrieval_hit_k"] = ok
        if not ok:
            reasons.append(
                f"SOFT: retrieval_hit_k {metrics.retrieval_hit_k:.4f} "
                f"< {soft_cfg['retrieval_hit_k_min']}"
            )

    if not all(hard_gates.values()):
        decision = "ROLLBACK"
    elif score.score >= thresholds["promote"]:
        decision = "PROMOTE"
    elif score.score >= thresholds["hold"]:
        decision = "HOLD"
        reasons.append(
            f"Score {score.score:.4f} in HOLD band "
            f"[{thresholds['hold']}, {thresholds['promote']})"
        )
    else:
        decision = "ROLLBACK"
        reasons.append(f"Score {score.score:.4f} below hold threshold {thresholds['hold']}")

    return GateDecision(
        decision=decision,
        scenario=score.scenario,
        readiness_score=score.score,
        hard_gates=hard_gates,
        soft_gates=soft_gates,
        reasons=reasons,
    )
