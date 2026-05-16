"""
Aggregate the six readiness dimensions from per-query records.

Dimensions:
  workflow_success, policy_compliance, groundedness, retrieval_hit@k,
  cost_per_task, p95_latency.
"""
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class RunMetrics:
    n_queries: int = 0
    workflow_success: float = 0.0
    workflow_success_em: float = 0.0
    policy_compliance: float = 0.0
    groundedness: Optional[float] = None
    retrieval_hit_k: float = 0.0
    cost_per_task: float = 0.0
    p95_latency_ms: float = 0.0
    p95_latency_warm_ms: float = 0.0
    p50_latency_ms: float = 0.0
    mean_n_relevant: float = 0.0
    mean_rewrite_count: float = 0.0
    n_policy_violations: int = 0
    violation_types: dict = field(default_factory=dict)


def _normalize_text(text: str) -> str:
    return " ".join((text or "").lower().strip().rstrip(".").split())


def _normalize_nq(text: str) -> str:
    """SQuAD/NQ Open standard normalization (Rajpurkar et al. 2016)."""
    text = (text or "").lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def _exact_match_nq(pred: str, gold: str) -> float:
    if not gold:
        return 0.0
    return 1.0 if _normalize_nq(pred) == _normalize_nq(gold) else 0.0


def _token_f1_nq(pred: str, gold: str) -> float:
    """Token-level F1 over normalized strings. Standard NQ Open metric."""
    if not gold:
        return 0.0
    pred_tokens = _normalize_nq(pred).split()
    gold_tokens = _normalize_nq(gold).split()
    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    overlap = sum((pred_counter & gold_counter).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _success_match(answer: str, ground_truth: str) -> float:
    """Returns token F1 in [0,1] using NQ Open normalization."""
    if not ground_truth or not answer:
        return 0.0
    return _token_f1_nq(answer, ground_truth)


def collect_from_run(per_query_records: list, spans: Optional[list] = None) -> RunMetrics:
    if not per_query_records:
        return RunMetrics()

    n_records = len(per_query_records)
    f1_scores = []
    em_scores = []
    for record in per_query_records:
        answer = record["answer"]
        # Support both old (single) and new (multiple) ground truth formats
        gts = record.get("ground_truths", [])
        if not gts:
            gt = record.get("ground_truth", "")
            gts = [gt] if gt else []
        if not gts:
            f1_scores.append(0.0)
            em_scores.append(0.0)
            continue
        # Max over all acceptable answers (standard NQ Open eval)
        f1_scores.append(max(_token_f1_nq(answer, gt) for gt in gts))
        em_scores.append(max(_exact_match_nq(answer, gt) for gt in gts))
    success = sum(f1_scores) / n_records
    em = sum(em_scores) / n_records

    policy_pass = (
        sum(int(record["policy_passed"]) for record in per_query_records) / n_records
    )
    policy_violations = sum(
        int(record["policy_n_violations"]) for record in per_query_records
    )

    violation_types = {}
    for record in per_query_records:
        for violation in record.get("violations", []):
            violation_types[violation] = violation_types.get(violation, 0) + 1

    hit_at_k = (
        sum(1 if record["n_relevant"] > 0 else 0 for record in per_query_records)
        / n_records
    )
    cost = sum(float(record["cost_usd"]) for record in per_query_records) / n_records
    latencies = np.array([float(record["total_ms"]) for record in per_query_records])

    # Warm latency: discard first 10 queries (TRT engine cache warmup)
    warm_records = per_query_records[10:] if n_records > 10 else per_query_records
    warm_latencies = np.array([float(r["total_ms"]) for r in warm_records])
    warm_p95 = float(np.percentile(warm_latencies, 95)) if len(warm_latencies) > 0 else 0.0

    return RunMetrics(
        n_queries=n_records,
        workflow_success=round(success, 4),
        workflow_success_em=round(em, 4),
        policy_compliance=round(policy_pass, 4),
        groundedness=None,
        retrieval_hit_k=round(hit_at_k, 4),
        cost_per_task=round(cost, 6),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 1),
        p95_latency_warm_ms=round(warm_p95, 1),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 1),
        mean_n_relevant=round(
            sum(record["n_relevant"] for record in per_query_records) / n_records, 2
        ),
        mean_rewrite_count=round(
            sum(record["rewrite_count"] for record in per_query_records) / n_records, 2
        ),
        n_policy_violations=policy_violations,
        violation_types=violation_types,
    )


def attach_groundedness(metrics: RunMetrics, faithfulness: float) -> RunMetrics:
    metrics.groundedness = round(float(faithfulness), 4)
    return metrics
