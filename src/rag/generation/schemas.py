"""Structured outputs the LLM must produce. Pydantic validates every response."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """How the agent understood the user's message."""

    intent: Literal["policy_question", "out_of_scope", "clarify"] = Field(
        description=(
            "policy_question: anything answerable from internal policy documents. "
            "out_of_scope: greetings, chit-chat or topics no internal policy would cover. "
            "clarify: a policy question too ambiguous to search for."
        )
    )
    standalone_question: str = Field(
        description="The question rewritten to be understandable without the conversation."
    )
    scope_kind: Literal["current", "year", "date", "version", "compare", "same_as_before"] = Field(
        description=(
            "Which policy version the user asks about. current: no time reference or 'now'. "
            "year: a specific year. date: a specific day. version: an explicit version label. "
            "compare: two or more years/versions to compare. "
            "same_as_before: a follow-up that keeps the previously discussed version."
        )
    )
    years: list[int] = Field(
        default_factory=list, description="Years mentioned (for 'year' or 'compare')."
    )
    on_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD for 'date'.")
    version_label: str | None = Field(default=None, description="Label for 'version'.")
    include_current: bool = Field(
        default=False, description="For 'compare': also compare with the current version."
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="1-3 short search queries covering the distinct facts needed to answer.",
    )
    clarification_question: str | None = Field(
        default=None, description="For 'clarify': the question to ask the user."
    )


class ResearchDone(BaseModel):
    """Call when the evidence gathered is enough to answer, or when it clearly is not."""

    relevant_chunk_ids: list[str] = Field(
        description="IDs of the evidence chunks needed to answer, most important first."
    )
    sufficient: bool = Field(
        description="True only if the relevant chunks fully answer the question."
    )
    reason: str = Field(description="One sentence: why the evidence is or is not sufficient.")


class AnswerPoint(BaseModel):
    text: str = Field(description="One statement, in plain language for a store employee.")
    chunk_ids: list[str] = Field(description="Evidence chunk IDs that support this statement.")
    quote: str = Field(
        description="An exact, verbatim excerpt (5-40 words) from one cited chunk that "
        "supports the statement. Copy it character for character."
    )


class DraftAnswer(BaseModel):
    answer_type: Literal["answer", "not_covered"] = Field(
        description="not_covered if the evidence does not answer the question."
    )
    decision: AnswerPoint = Field(
        description="The direct answer first: what the employee should do or what applies."
    )
    actions: list[AnswerPoint] = Field(
        default_factory=list,
        description="Concrete rules or steps the employee should follow, each with evidence.",
    )


class PointCheck(BaseModel):
    index: int = Field(description="0 = decision, 1.. = actions in order.")
    supported: bool
    issue: str | None = Field(default=None, description="What is unsupported or wrong.")


class Judgement(BaseModel):
    checks: list[PointCheck]
