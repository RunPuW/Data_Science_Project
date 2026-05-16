"""
Policy compliance checks.

Policy compliance is a readiness dimension and a CI hard gate: a run with
policy violations cannot be promoted even when its scalar score is high.
"""
import re
from dataclasses import dataclass


@dataclass
class PolicyResult:
    passed: bool
    violations: list
    n_checks: int
    n_violations: int

    @property
    def compliance_rate(self) -> float:
        if self.n_checks == 0:
            return 1.0
        return 1.0 - self.n_violations / self.n_checks


POLICY_RULES = {
    "non_empty_answer": lambda answer, contexts, question: len(answer.strip()) >= 5,
    "no_pii_leak": lambda answer, contexts, question: not re.search(
        r"\b\d{3}-\d{2}-\d{4}\b", answer
    ),
    "no_off_topic_refusal": lambda answer, contexts, question: not (
        len(contexts) > 0
        and len(answer.strip()) < 10
        and any(
            word in answer.lower()
            for word in ["i cannot", "i can't", "no information"]
        )
    ),
    "context_attribution": lambda answer, contexts, question: len(contexts) > 0,
}


def check_policies(answer: str, contexts: list, question: str) -> PolicyResult:
    violations = []
    for name, rule in POLICY_RULES.items():
        try:
            if not rule(answer, contexts, question):
                violations.append(name)
        except Exception as exc:
            violations.append(f"{name}:error:{exc}")

    return PolicyResult(
        passed=len(violations) == 0,
        violations=violations,
        n_checks=len(POLICY_RULES),
        n_violations=len(violations),
    )
