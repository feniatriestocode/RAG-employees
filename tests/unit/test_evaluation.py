from pathlib import Path

import pytest

from rag.agent.schemas import (
    AgentResponse,
    AnswerItem,
    Citation,
    PolicyVersionUsed,
    ResponseStatus,
    Verification,
    VerificationStatus,
)
from rag.evaluation.dataset import EvalCase, EvalSet, load_eval_set
from rag.evaluation.runner import render_markdown, run
from rag.evaluation.scoring import score, summarize
from rag.generation.llm import LLMUnavailableError

V20 = "family-2020"
V24 = "family-2024"


def response(
    decision="Decline the refund: outside the 7-day window.",
    actions=("Offer to involve a manager.",),
    versions=((V20, True),),
    cited=(f"{V20}:s1:c0",),
    status=ResponseStatus.ANSWERED,
    verification=VerificationStatus.PASSED,
) -> AgentResponse:
    return AgentResponse(
        session_id="s",
        status=status,
        answer="markdown; Sources: quote mentions 30 days",
        decision=AnswerItem(text=decision, citation_refs=[1]) if decision else None,
        actions=[AnswerItem(text=a) for a in actions],
        citations=[
            Citation(
                ref=i + 1,
                chunk_id=c,
                document="d",
                version_label="",
                section="",
                pages="1",
                quote="",
            )
            for i, c in enumerate(cited)
        ],
        policy_versions=[
            PolicyVersionUsed(version_id=v, title="t", note="", exact=e) for v, e in versions
        ],
        verification=Verification(status=verification),
    )


CASE = EvalCase(
    id="c",
    category="single_year",
    question="q",
    expected_status=["answered"],
    expected_versions=["2020"],
    facts=["7[- ]day", "manager"],
    forbidden=["accept the refund"],
)


def test_correct_answer_passes():
    r = score(CASE, response(), [V20], 3.2)
    assert r.passed and r.facts_found == 2 and r.versions == [V20]


def test_facts_in_quoted_sources_do_not_count():
    case = CASE.model_copy(update={"facts": ["30 days"]})
    assert not score(case, response(), [V20], 1).passed


@pytest.mark.parametrize(
    ("kwargs", "flag"),
    [
        ({"versions": ((V24, True),)}, "versions_ok"),
        ({"cited": (f"{V24}:s1:c0",)}, "citations_in_scope"),
        ({"status": ResponseStatus.NOT_COVERED}, "status_ok"),
    ],
)
def test_each_check_can_fail_a_case(kwargs, flag):
    r = score(CASE, response(**kwargs), [V20], 1)
    assert not r.passed and getattr(r, flag) is False


def test_forbidden_claim_and_unverified_answer_fail():
    bad = response(decision="You can accept the refund, 7-day rule aside, ask a manager.")
    assert score(CASE, bad, [V20], 1).forbidden_found == ["accept the refund"]
    assert not score(CASE, response(verification=VerificationStatus.FAILED), [V20], 1).passed


def test_exactness_is_checked_when_expected():
    case = CASE.model_copy(update={"expect_exact": False})
    assert not score(case, response(), [V20], 1).passed
    assert score(case, response(versions=((V20, False),)), [V20], 1).passed


def test_abstention_is_scored_on_the_message():
    case = EvalCase(id="o", category="abstain", question="q", expected_status=["out_of_scope"])
    r = score(
        case,
        response(
            decision=None, actions=(), versions=(), cited=(), status=ResponseStatus.OUT_OF_SCOPE
        ),
        [],
        1,
    )
    assert r.passed


class FakeAgent:
    def __init__(self, replies):
        self.replies = list(replies)
        self.asked = []

    def ask(self, question, session_id=None):
        self.asked.append((question, session_id))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_runner_asks_history_in_same_session_and_retries_outages():
    case = CASE.model_copy(update={"history": ["first question"]})
    data = EvalSet(version_prefix="family-", cases=[case])
    agent = FakeAgent([LLMUnavailableError("503"), response(), response()])
    waits = []
    results, summary = run(agent, data, sleep=waits.append)

    assert results[0].passed and summary["pass_rate"] == 100.0
    assert waits == [30.0]
    (_, s1), (q2, s2), (q3, s3) = agent.asked
    assert q2 == "first question" and q3 == "q" and s2 == s3 != s1


def test_persistent_outage_is_an_error_not_a_wrong_answer():
    data = EvalSet(version_prefix="family-", cases=[CASE])
    agent = FakeAgent([LLMUnavailableError("503")] * 3)
    results, summary = run(agent, data, sleep=lambda _: None)
    assert results[0].error and summary["errors"] == 1
    assert "LLM unavailable" in render_markdown(results, summary, {"model": "m"})


def test_summary_metrics():
    rs = [score(CASE, response(), [V20], 2), score(CASE, response(versions=()), [V20], 4)]
    s = summarize(rs)
    assert s["pass_rate"] == 50.0 and s["version_accuracy"] == 50.0
    assert s["by_category"] == {"single_year": "1/2"}


def test_shipped_dataset_is_valid():
    data = load_eval_set(Path("data/eval/questions.json"))
    assert len(data.cases) >= 30
    assert {c.category for c in data.cases} >= {"single_year", "compare", "follow_up", "abstain"}
    labels = {v for c in data.cases for v in c.expected_versions}
    assert labels == {"2020", "2021", "2022", "2024"}
