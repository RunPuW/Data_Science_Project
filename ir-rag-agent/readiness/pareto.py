"""
Pareto frontier utilities for latency vs readiness.
"""
from dataclasses import dataclass


@dataclass
class ParetoPoint:
    label: str
    p95_latency_ms: float
    readiness_score: float
    is_pareto: bool


def compute_pareto(points: list) -> list[ParetoPoint]:
    out = []
    for point in points:
        is_pareto = True
        for other in points:
            if other is point:
                continue
            if (
                other["p95_latency_ms"] <= point["p95_latency_ms"]
                and other["readiness_score"] >= point["readiness_score"]
                and (
                    other["p95_latency_ms"] < point["p95_latency_ms"]
                    or other["readiness_score"] > point["readiness_score"]
                )
            ):
                is_pareto = False
                break
        out.append(
            ParetoPoint(
                label=point["label"],
                p95_latency_ms=point["p95_latency_ms"],
                readiness_score=point["readiness_score"],
                is_pareto=is_pareto,
            )
        )
    return out


def print_pareto(points: list[ParetoPoint], scenario: str) -> None:
    print(f"\nPareto frontier ({scenario}, latency vs readiness):")
    print(f"{'label':<25} {'p95_ms':>10} {'readiness':>10}  {'pareto':>7}")
    print("-" * 60)
    for point in sorted(points, key=lambda item: item.p95_latency_ms):
        marker = "*" if point.is_pareto else " "
        print(
            f"{point.label:<25} {point.p95_latency_ms:>10.1f} "
            f"{point.readiness_score:>10.4f}    {marker:>3}"
        )
