"""Pure scoring functions: one agent response against one gold case."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from rag.agent.schemas import AgentResponse, ResponseStatus, VerificationStatus
from rag.evaluation.dataset import EvalCase

GROUNDED = {VerificationStatus.PASSED, VerificationStatus.PARTIAL}


@dataclass
class CaseResult:
    id: str
    category: str
    passed: bool
    status_ok: bool
    versions_ok: bool
    citations_in_scope: bool
    facts_found: int
    facts_total: int
    forbidden_found: list[str]
    status: str
    verification: str
    versions: list[str]
    latency_s: float
    missing_facts: list[str] = field(default_factory=list)
    error: str | None = None
    answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def claim_text(response: AgentResponse) -> str:
    """What the agent itself asserts: decision + actions (or the message when not answering).

    Quoted sources are excluded, so a fact only counts if the agent actually states it.
    """
    if response.decision is None:
        return response.answer
    return "\n".join([response.decision.text, *(a.text for a in response.actions)])


def score(
    case: EvalCase,
    response: AgentResponse,
    expected_version_ids: list[str],
    latency_s: float,
) -> CaseResult:
    text = claim_text(response)
    status_ok = response.status in case.expected_status

    used = sorted(v.version_id for v in response.policy_versions if v.version_id)
    versions_ok = used == sorted(expected_version_ids)
    if versions_ok and case.expect_exact is not None:
        versions_ok = all(v.exact == case.expect_exact for v in response.policy_versions)

    allowed = tuple(f"{v}:" for v in expected_version_ids)
    citations_in_scope = all(c.chunk_id.startswith(allowed) for c in response.citations)

    missing = [f for f in case.facts if not re.search(f, text, re.IGNORECASE)]
    forbidden = [f for f in case.forbidden if re.search(f, text, re.IGNORECASE)]

    answered = response.status is ResponseStatus.ANSWERED
    passed = (
        status_ok
        and versions_ok
        and citations_in_scope
        and not missing
        and not forbidden
        and (
            not answered
            or response.verification.status in GROUNDED
            or response.verification.status is VerificationStatus.CITATIONS_ONLY
        )
    )
    return CaseResult(
        id=case.id,
        category=case.category,
        passed=passed,
        status_ok=status_ok,
        versions_ok=versions_ok,
        citations_in_scope=citations_in_scope,
        facts_found=len(case.facts) - len(missing),
        facts_total=len(case.facts),
        forbidden_found=forbidden,
        status=response.status.value,
        verification=response.verification.status.value,
        versions=used,
        latency_s=round(latency_s, 1),
        missing_facts=missing,
        answer=text,
    )


def failed(case: EvalCase, error: str, latency_s: float) -> CaseResult:
    return CaseResult(
        id=case.id,
        category=case.category,
        passed=False,
        status_ok=False,
        versions_ok=False,
        citations_in_scope=False,
        facts_found=0,
        facts_total=len(case.facts),
        forbidden_found=[],
        status="error",
        verification="skipped",
        versions=[],
        latency_s=round(latency_s, 1),
        missing_facts=case.facts,
        error=error,
    )


def _pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else 100.0


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    completed = [r for r in results if r.error is None]
    answered = [r for r in completed if r.status == ResponseStatus.ANSWERED.value]
    latencies = sorted(r.latency_s for r in completed)
    by_cat: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    return {
        "cases": len(results),
        "errors": len(results) - len(completed),
        "pass_rate": _pct(sum(r.passed for r in results), len(results)),
        "status_accuracy": _pct(sum(r.status_ok for r in completed), len(completed)),
        "version_accuracy": _pct(sum(r.versions_ok for r in completed), len(completed)),
        "citations_in_scope": _pct(sum(r.citations_in_scope for r in completed), len(completed)),
        "fact_recall": _pct(
            sum(r.facts_found for r in completed), sum(r.facts_total for r in completed)
        ),
        "forbidden_claims": sum(len(r.forbidden_found) for r in completed),
        "verified_answers": _pct(
            sum(r.verification in {"passed", "partial"} for r in answered), len(answered)
        ),
        "latency_p50_s": latencies[len(latencies) // 2] if latencies else None,
        "latency_max_s": latencies[-1] if latencies else None,
        "by_category": {
            cat: f"{sum(r.passed for r in rs)}/{len(rs)}" for cat, rs in sorted(by_cat.items())
        },
    }
