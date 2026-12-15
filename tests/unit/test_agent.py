"""End-to-end agent graph tests with a scripted LLM, fake retrieval and in-memory memory."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from rag.agent.graph import build_graph, route_after_tools, route_verification
from rag.agent.nodes import AgentNodes
from rag.agent.schemas import ResponseStatus, VerificationStatus
from rag.agent.service import PolicyAgent
from rag.config import Settings
from rag.generation.llm import LLMUnavailableError
from rag.generation.schemas import (
    AnswerPoint,
    DraftAnswer,
    Judgement,
    PointCheck,
    QueryAnalysis,
)
from rag.models import Chunk, RetrievedChunk
from tests.conftest import version

V2020 = version("2020", date(2020, 1, 1), date(2024, 1, 1))
V2024 = version("2024", date(2024, 1, 1), None)
RULE_2020 = "Refunds are permitted exclusively within a 7-day window from the date of purchase."
ESCALATE_2020 = "The employee must politely explain the policy and offer to involve a manager."
CHUNKS = {
    V2020.version_id: [
        Chunk(
            f"{V2020.version_id}:s1:c0", V2020.version_id, 1, "Refund Policy", 0, 1, 1, RULE_2020
        ),
        Chunk(
            f"{V2020.version_id}:s1:c1",
            V2020.version_id,
            1,
            "Refund Policy",
            1,
            1,
            1,
            ESCALATE_2020,
        ),
    ],
    V2024.version_id: [
        Chunk(
            f"{V2024.version_id}:s1:c0",
            V2024.version_id,
            1,
            "Refund Policy",
            0,
            1,
            1,
            "The refund window has been set at 30 days from the date of purchase.",
        ),
    ],
}


class FakeRepo:
    def list_versions(self, family_id=None, *, indexed_only=True):
        return [V2020, V2024]

    def get_section_chunks(self, version_id, section_number):
        return [c for c in CHUNKS.get(version_id, []) if c.section_number == section_number]

    def get_version(self, version_id):
        return {V2020.version_id: V2020, V2024.version_id: V2024}.get(version_id)


class FakeRetriever:
    def __init__(self):
        self.searched: list[list[str]] = []

    def search(self, query, version_ids, top_k=None):
        self.searched.append(list(version_ids))
        titles = {V2020.version_id: V2020.title, V2024.version_id: V2024.title}
        return [RetrievedChunk(c, titles[v], 1.0) for v in version_ids for c in CHUNKS[v][:1]]


class ScriptedLLM:
    """Returns queued responses per schema; `with_tools` pops scripted AI messages."""

    def __init__(self):
        self.queues: dict[Any, deque] = defaultdict(deque)
        self.calls: list[str] = []

    def add(self, key, *items):
        self.queues[key].extend(items)
        return self

    def structured(self, schema, messages):
        self.calls.append(schema.__name__)
        item = self.queues[schema].popleft()
        if isinstance(item, Exception):
            raise item
        return item

    def with_tools(self, tools, messages):
        self.calls.append("tools")
        return self.queues["tools"].popleft()


def analysis(**kw) -> QueryAnalysis:
    base = dict(
        intent="policy_question",
        standalone_question="Can I refund after 10 days without a receipt under the 2020 policy?",
        scope_kind="year",
        years=[2020],
        search_queries=["refund window"],
    )
    return QueryAnalysis(**{**base, **kw})


def finish(ids=("E1",), sufficient=True) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {
                "name": "finish_research",
                "id": "c1",
                "args": {"relevant_chunk_ids": list(ids), "sufficient": sufficient, "reason": "ok"},
            }
        ],
    )


GOOD = DraftAnswer(
    answer_type="answer",
    decision=AnswerPoint(
        text="Decline the refund.",
        chunk_ids=["E1"],
        quote="permitted exclusively within a 7-day window",
    ),
    actions=[
        AnswerPoint(
            text="Offer to involve a manager.", chunk_ids=["E2"], quote="offer to involve a manager"
        )
    ],
)
BAD_QUOTE = GOOD.model_copy(
    update={
        "decision": AnswerPoint(
            text="Decline.", chunk_ids=["E1"], quote="refunds are allowed for fourteen days"
        )
    }
)
ALL_SUPPORTED = Judgement(
    checks=[PointCheck(index=0, supported=True), PointCheck(index=1, supported=True)]
)


def make_agent(llm, audit=None, **settings) -> tuple[PolicyAgent, FakeRetriever]:
    s = Settings(_env_file=None, memory_backend="memory", **settings)
    retriever = FakeRetriever()
    nodes = AgentNodes(llm, retriever, FakeRepo(), s, today=lambda: date(2026, 12, 14))  # type: ignore[arg-type]
    graph = build_graph(nodes, s, InMemorySaver())
    return PolicyAgent(graph, audit=audit, llm_model="test-model"), retriever


def test_answers_with_citations_from_the_requested_year():
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, retriever = make_agent(llm)

    r = agent.ask("Based on the 2020 policy, can I refund after 10 days?", "s1")

    assert r.status is ResponseStatus.ANSWERED
    assert r.verification.status is VerificationStatus.PASSED
    assert r.decision.text == "Decline the refund." and r.decision.citation_refs == [1]
    assert [c.document for c in r.citations] == [V2020.title, V2020.title]
    assert r.citations[1].quote == "offer to involve a manager"
    assert [v.version_id for v in r.policy_versions] == [V2020.version_id]
    assert all(ids == [V2020.version_id] for ids in retriever.searched)
    assert "**Action:**" in r.answer and "Sources" in r.answer
    assert llm.calls == ["QueryAnalysis", "tools", "DraftAnswer", "Judgement"]


def test_quote_is_attached_to_the_chunk_that_contains_it():
    both = GOOD.model_copy(
        update={
            "actions": [
                AnswerPoint(
                    text="Offer a manager.",
                    chunk_ids=["E1", "E2"],
                    quote="offer to involve a manager",
                )
            ]
        }
    )
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish(["E1", "E2"]))
        .add(DraftAnswer, both)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    by_text = {c.chunk_id.rsplit(":", 1)[-1]: c.quote for c in r.citations}
    assert by_text["c1"] == "offer to involve a manager"
    assert by_text["c0"] == "permitted exclusively within a 7-day window"


def test_section_is_expanded_so_escalation_rule_reaches_the_answer():
    # Research selected only E1, but E2 (same section) must be available to the answer step.
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish(["E1"]))
        .add(DraftAnswer, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm)
    assert agent.ask("q", "s").status is ResponseStatus.ANSWERED


def test_research_can_call_search_tool_before_finishing():
    search = AIMessage(
        "",
        tool_calls=[{"name": "search_policy", "id": "t1", "args": {"query": "manager escalation"}}],
    )
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", search, finish())
        .add(DraftAnswer, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, retriever = make_agent(llm)
    assert agent.ask("q", "s").status is ResponseStatus.ANSWERED
    assert len(retriever.searched) == 2  # planned query + tool call


def test_out_of_scope_and_clarify_skip_retrieval():
    llm = ScriptedLLM().add(
        QueryAnalysis,
        analysis(intent="out_of_scope"),
        analysis(intent="clarify", clarification_question="Which store?"),
    )
    agent, retriever = make_agent(llm)
    assert agent.ask("hi", "s").status is ResponseStatus.OUT_OF_SCOPE
    r = agent.ask("what about it", "s")
    assert r.status is ResponseStatus.CLARIFICATION_NEEDED and r.answer == "Which store?"
    assert retriever.searched == []


def test_year_before_first_edition_is_not_guessed():
    llm = ScriptedLLM().add(QueryAnalysis, analysis(years=[2015]))
    agent, retriever = make_agent(llm)
    r = agent.ask("2015 refund policy?", "s")
    assert r.status is ResponseStatus.NO_MATCHING_VERSION
    assert "2020, 2024" in r.answer
    assert retriever.searched == []


def test_year_without_edition_uses_version_in_effect_and_says_so():
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis(years=[2022]))
        .add("tools", finish())
        .add(DraftAnswer, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("2022?", "s")
    assert r.policy_versions[0].version_id == V2020.version_id
    assert not r.policy_versions[0].exact
    assert "no 2022 edition" in r.answer


def test_insufficient_evidence_abstains():
    llm = ScriptedLLM().add(QueryAnalysis, analysis()).add("tools", finish([], False))
    agent, _ = make_agent(llm)
    r = agent.ask("Can I refund a gift card?", "s")
    assert r.status is ResponseStatus.NOT_COVERED
    assert "manager" in r.answer


def test_failed_quote_check_triggers_one_retry():
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, BAD_QUOTE, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    assert r.status is ResponseStatus.ANSWERED
    assert llm.calls.count("DraftAnswer") == 2


def test_answer_that_never_verifies_is_not_returned():
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, BAD_QUOTE, BAD_QUOTE)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    assert r.status is ResponseStatus.UNVERIFIED
    assert r.verification.status is VerificationStatus.FAILED
    assert r.decision is None


def test_unsupported_action_is_dropped_on_last_attempt():
    judged = Judgement(
        checks=[
            PointCheck(index=0, supported=True),
            PointCheck(index=1, supported=False, issue="invented"),
        ]
    )
    two_actions = GOOD.model_copy(update={"actions": [*GOOD.actions, *GOOD.actions]})
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, two_actions, two_actions)
        .add(Judgement, judged, judged)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    assert r.verification.status is VerificationStatus.PARTIAL
    assert len(r.actions) == 1


def test_action_failing_quote_check_is_dropped_and_rest_still_judged():
    # The model keeps adding a point whose "quote" is not in the evidence (e.g. a version note).
    bad_action = GOOD.model_copy(
        update={
            "actions": [
                AnswerPoint(
                    text="There is no 2023 edition.",
                    chunk_ids=["E1"],
                    quote="There is no 2023 edition; the 2022 version was in effect",
                )
            ]
        }
    )
    decision_ok = Judgement(checks=[PointCheck(index=0, supported=True)])
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, bad_action, bad_action)
        .add(Judgement, decision_ok)
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    assert r.status is ResponseStatus.ANSWERED
    assert r.verification.status is VerificationStatus.PARTIAL
    assert r.actions == [] and r.decision.text == "Decline the refund."
    assert "2023" in r.verification.issues[0]
    assert llm.calls.count("Judgement") == 1  # the trimmed answer was still fact-checked


def test_judge_outage_degrades_to_citation_checks():
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis())
        .add("tools", finish())
        .add(DraftAnswer, GOOD)
        .add(Judgement, LLMUnavailableError("503"))
    )
    agent, _ = make_agent(llm)
    r = agent.ask("q", "s")
    assert r.status is ResponseStatus.ANSWERED
    assert r.verification.status is VerificationStatus.CITATIONS_ONLY


def test_llm_outage_in_core_step_raises():
    llm = ScriptedLLM().add(QueryAnalysis, LLMUnavailableError("503"))
    agent, _ = make_agent(llm)
    with pytest.raises(LLMUnavailableError):
        agent.ask("q", "s")


def test_session_memory_keeps_history_and_scope():
    follow_up = analysis(
        scope_kind="same_as_before",
        years=[],
        standalone_question="Can I offer store credit under 2020 policy?",
    )
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis(), follow_up)
        .add("tools", finish(), finish())
        .add(DraftAnswer, GOOD, GOOD)
        .add(Judgement, ALL_SUPPORTED, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm)

    agent.ask("2020 refund after 10 days?", "session-a")
    r = agent.ask("And store credit?", "session-a")

    assert r.policy_versions[0].version_id == V2020.version_id  # scope remembered
    history = agent.history("session-a")
    assert [t["role"] for t in history] == ["user", "assistant"] * 2
    assert history[2]["content"] == "And store credit?"
    assert agent.history("other-session") == []


class RecordingAudit:
    def __init__(self):
        self.records = []

    def record(self, r):
        self.records.append(r)


def test_every_answer_and_failure_is_audited():
    audit = RecordingAudit()
    llm = (
        ScriptedLLM()
        .add(QueryAnalysis, analysis(), LLMUnavailableError("503"))
        .add("tools", finish())
        .add(DraftAnswer, GOOD)
        .add(Judgement, ALL_SUPPORTED)
    )
    agent, _ = make_agent(llm, audit=audit)
    agent.ask("2020 refund?", "s", request_id="req-1")
    with pytest.raises(LLMUnavailableError):
        agent.ask("again?", "s")

    ok, failed = audit.records
    assert (ok.request_id, ok.status, ok.verification_status) == ("req-1", "answered", "passed")
    assert ok.version_ids == [V2020.version_id]
    assert ok.cited_chunk_ids == [f"{V2020.version_id}:s1:c0", f"{V2020.version_id}:s1:c1"]
    assert ok.llm_model == "test-model" and ok.prompt_version and ok.answer
    assert failed.status == "error" and "LLMUnavailableError" in failed.error


def test_input_validation():
    agent, _ = make_agent(ScriptedLLM())
    with pytest.raises(ValueError):
        agent.ask("   ")
    with pytest.raises(ValueError):
        agent.ask("x" * 5000)


def test_routing_limits():
    assert route_after_tools({"research_steps": 3}, 3) == "done"
    assert route_after_tools({"research_steps": 1}, 3) == "research"
    assert route_after_tools({"research_steps": 1, "research_finished": True}, 3) == "done"
    assert route_verification({"verification": {"status": "failed"}, "attempts": 1}, 2) == "retry"
    assert route_verification({"verification": {"status": "failed"}, "attempts": 2}, 2) == "done"
