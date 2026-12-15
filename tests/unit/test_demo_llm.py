"""Demo mode: the offline LLM stand-in still goes through the real agent and its checks."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from rag.agent.schemas import ResponseStatus, VerificationStatus
from rag.api.app import next_quota_reset
from rag.generation.demo import DemoLLM
from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError, is_daily_quota_error
from tests.unit.test_agent import make_agent


def test_demo_answer_passes_the_real_verification():
    agent, _ = make_agent(DemoLLM())
    response = agent.ask("Based on the 2020 policy, how many days do refunds have?", "s1")
    assert response.status is ResponseStatus.ANSWERED
    assert response.verification.status is VerificationStatus.PASSED
    assert response.citations and all(c.quote for c in response.citations)


def test_demo_can_simulate_llm_failures():
    agent, _ = make_agent(DemoLLM())
    with pytest.raises(LLMQuotaExceededError):
        agent.ask("refunds [demo:quota]", "s2")
    with pytest.raises(LLMUnavailableError):
        agent.ask("refunds [demo:overloaded]", "s3")


@pytest.mark.parametrize(
    ("message", "daily"),
    [
        ("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier", True),
        ("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerMinutePerProjectPerModel", False),
        ("503 UNAVAILABLE The model is overloaded", False),
    ],
)
def test_only_per_day_limits_count_as_quota(message, daily):
    assert is_daily_quota_error(RuntimeError(message)) is daily


def test_quota_resets_at_midnight_pacific():
    # 23:00 UTC on 15 Dec is 15:00 in California: the reset is midnight there, 08:00 UTC.
    reset = next_quota_reset(datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert reset == datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
