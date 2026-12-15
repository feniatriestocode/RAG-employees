"""Run the agent over the gold set and write JSON + Markdown reports."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from rag.agent.schemas import AgentResponse
from rag.evaluation.dataset import EvalCase, EvalSet
from rag.evaluation.scoring import CaseResult, failed, score, summarize
from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError

logger = logging.getLogger(__name__)


class Asker(Protocol):
    def ask(self, question: str, session_id: str | None = None) -> AgentResponse: ...


def run_case(
    agent: Asker,
    case: EvalCase,
    expected_version_ids: list[str],
    *,
    retries: int = 2,
    retry_wait_s: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> CaseResult:
    """Ask the case's history then its question in a fresh session, and score the last answer.

    An LLM outage is retried (the free tier is often overloaded); it is not the agent's fault,
    so the case is reported as an error rather than as a wrong answer.
    """
    for attempt in range(retries + 1):
        session = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
        started = time.perf_counter()
        try:
            for message in case.history:
                agent.ask(message, session)
            started = time.perf_counter()  # latency of the scored turn only
            response = agent.ask(case.question, session)
            return score(case, response, expected_version_ids, time.perf_counter() - started)
        except LLMUnavailableError as exc:
            # A used-up daily quota will not recover in a few seconds, so don't wait for it.
            if attempt == retries or isinstance(exc, LLMQuotaExceededError):
                return failed(case, f"LLM unavailable: {exc}", time.perf_counter() - started)
            logger.warning("case %s: LLM unavailable, retrying in %.0fs", case.id, retry_wait_s)
            sleep(retry_wait_s)
    raise AssertionError("unreachable")


def run(
    agent: Asker,
    eval_set: EvalSet,
    *,
    only: set[str] | None = None,
    pause_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    on_result: Callable[[CaseResult], None] | None = None,
) -> tuple[list[CaseResult], dict[str, Any]]:
    results: list[CaseResult] = []
    cases = [c for c in eval_set.cases if only is None or c.id in only or c.category in only]
    for i, case in enumerate(cases):
        if i and pause_s:
            sleep(pause_s)  # stay under free-tier requests-per-minute limits
        expected = [eval_set.version_id(v) for v in case.expected_versions]
        result = run_case(agent, case, expected, sleep=sleep)
        results.append(result)
        if on_result:
            on_result(result)
    return results, summarize(results)


def write_reports(
    results: list[CaseResult], summary: dict[str, Any], out_dir: Path, meta: dict[str, Any]
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"eval-{stamp}.json"
    md_path = out_dir / f"eval-{stamp}.md"
    json_path.write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "results": [r.to_dict() for r in results]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(results, summary, meta), encoding="utf-8")
    return json_path, md_path


def render_markdown(
    results: list[CaseResult], summary: dict[str, Any], meta: dict[str, Any]
) -> str:
    lines = [
        "# Evaluation report",
        "",
        " · ".join(f"**{k}:** {v}" for k, v in meta.items()),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases passed | {summary['pass_rate']}% of {summary['cases']} |",
        f"| Correct outcome (answer / abstain / clarify) | {summary['status_accuracy']}% |",
        f"| Correct policy version(s) | {summary['version_accuracy']}% |",
        f"| Citations from the right version only | {summary['citations_in_scope']}% |",
        f"| Expected facts stated | {summary['fact_recall']}% |",
        f"| Forbidden claims | {summary['forbidden_claims']} |",
        f"| Answers that passed verification | {summary['verified_answers']}% |",
        f"| Latency p50 / max | {summary['latency_p50_s']} s / {summary['latency_max_s']} s |",
        f"| LLM outages (not scored as wrong) | {summary['errors']} |",
        "",
        "By category: " + ", ".join(f"{k} {v}" for k, v in summary["by_category"].items()),
        "",
        "| Case | Result | Status | Versions | Facts | Verification | Latency | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        notes = []
        if r.error:
            notes.append(r.error[:80])
        if not r.versions_ok and not r.error:
            notes.append("wrong version")
        if not r.citations_in_scope and not r.error:
            notes.append("citation outside scope")
        if r.missing_facts and not r.error:
            notes.append("missing: " + ", ".join(f"`{f}`" for f in r.missing_facts))
        if r.forbidden_found:
            notes.append("forbidden: " + ", ".join(f"`{f}`" for f in r.forbidden_found))
        versions = ", ".join(v.rsplit("-", 1)[-1] for v in r.versions) or "none"
        lines.append(
            f"| {r.id} | {'pass' if r.passed else 'FAIL'} | {r.status} | {versions} | "
            f"{r.facts_found}/{r.facts_total} | {r.verification} | {r.latency_s} s | "
            f"{'; '.join(notes).replace('|', '/')} |"
        )
    return "\n".join(lines) + "\n"
