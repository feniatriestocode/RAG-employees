"""An offline stand-in for the LLM, for demos and UI work without an API key or quota.

`DemoLLM` implements the same `LLM` protocol as `GeminiLLM`, with simple rules instead of
a model. Everything else is real: version resolution, hybrid retrieval, reranking,
citation checks, session memory and the audit log. Its answers are the best matching
policy sentences, quoted verbatim, so they pass the same verification as a real answer.
They are extracts, not reasoning: use it to exercise the system, never to judge quality.

Error states can be triggered on purpose, to see how a client handles them: a question
containing `[demo:overloaded]` behaves like an overloaded model, and `[demo:quota]` like
a used-up daily quota.

Switch it on with `LLM_PROVIDER=demo`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError
from rag.generation.schemas import AnswerPoint, DraftAnswer, Judgement, QueryAnalysis

T = TypeVar("T", bound=BaseModel)

OVERLOADED_MARKER = "[demo:overloaded]"
QUOTA_MARKER = "[demo:quota]"

_YEAR = re.compile(r"\b(19[89]\d|20\d\d)\b")
# One evidence block: "[E1] title | section | pages", then its text up to a blank line.
_EVIDENCE = re.compile(r"^\[(E\d+)\] [^\n]*\n(.*?)(?=\n\n|\Z)", re.M | re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z]{3,}")
_FOLLOW_UP = re.compile(r"^(and|what about|how about|also)\b", re.I)
_CURRENT = re.compile(r"\b(current|currently|now|today|latest)\b", re.I)


class DemoLLM:
    """Rule-based `LLM` used when `LLM_PROVIDER=demo`."""

    model_name = "demo"

    def structured(self, schema: type[T], messages: Sequence[BaseMessage]) -> T:
        question = _human(messages)
        _maybe_fail(question)
        if schema is QueryAnalysis:
            return schema.model_validate(_analyse(question).model_dump())
        if schema is DraftAnswer:
            return schema.model_validate(_draft(question, _system(messages)).model_dump())
        if schema is Judgement:
            return schema.model_validate({"checks": []})
        raise LLMUnavailableError(f"demo mode cannot produce {schema.__name__}")

    def with_tools(self, tools: Sequence[Any], messages: Sequence[BaseMessage]) -> AIMessage:
        # No tool calls: research ends, and every evidence item found so far is used.
        return AIMessage(content="Using the evidence retrieved for the question.")


def _maybe_fail(question: str) -> None:
    if QUOTA_MARKER in question:
        raise LLMQuotaExceededError("demo: simulated daily quota (GenerateRequestsPerDay)")
    if OVERLOADED_MARKER in question:
        raise LLMUnavailableError("demo: simulated 503, the model is overloaded")


def _analyse(question: str) -> QueryAnalysis:
    clean = question.replace(OVERLOADED_MARKER, "").replace(QUOTA_MARKER, "").strip()
    years = sorted({int(y) for y in _YEAR.findall(clean)})
    if len(years) >= 2:
        kind = "compare"
    elif years:
        kind = "year"
    elif _CURRENT.search(clean):
        kind = "current"
    elif _FOLLOW_UP.search(clean):
        kind = "same_as_before"
    else:
        kind = "current"
    return QueryAnalysis(
        intent="policy_question",
        standalone_question=clean,
        scope_kind=kind,  # type: ignore[arg-type]
        years=years,
        search_queries=[clean],
    )


def _draft(question: str, system: str) -> DraftAnswer:
    evidence = [(alias, " ".join(text.split())) for alias, text in _EVIDENCE.findall(system)]
    terms = set(_WORD.findall(question.lower()))
    ranked: list[tuple[int, int, str, str]] = []
    for order, (alias, text) in enumerate(evidence):
        for sentence in _SENTENCE.split(text):
            sentence = sentence.strip()
            if len(sentence.split()) < 4:
                continue
            overlap = len(terms & set(_WORD.findall(sentence.lower())))
            ranked.append((-overlap, order, alias, sentence))
    ranked.sort()
    picked: list[AnswerPoint] = []
    seen: set[str] = set()
    for _, _, alias, sentence in ranked:
        if sentence in seen:
            continue
        seen.add(sentence)
        picked.append(AnswerPoint(text=sentence, chunk_ids=[alias], quote=sentence))
        if len(picked) == 3:
            break
    if not picked:
        return DraftAnswer(
            answer_type="not_covered",
            decision=AnswerPoint(
                text="The policy does not cover this question.", chunk_ids=[], quote=""
            ),
            actions=[],
        )
    return DraftAnswer(answer_type="answer", decision=picked[0], actions=picked[1:])


def _human(messages: Sequence[BaseMessage]) -> str:
    return next((str(m.content) for m in messages if isinstance(m, HumanMessage)), "")


def _system(messages: Sequence[BaseMessage]) -> str:
    return next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
