"""Graph state.

Everything is plain JSON-serialisable data (or LangChain messages) so that the Postgres
checkpointer can persist it. `history` and `last_scope` survive across turns (session
memory); every other key is reset at the start of each turn.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class EvidenceItem(TypedDict):
    alias: str  # short id shown to the LLM, e.g. "E3"
    chunk_id: str
    version_id: str
    version_title: str
    version_label: str
    section_number: int | None
    section_title: str
    page_start: int
    page_end: int
    text: str
    score: float


class VersionInScope(TypedDict):
    family_id: str
    version_id: str | None
    title: str | None
    version_label: str | None
    note: str
    exact: bool
    role: Literal["primary", "compare"]


class ScopeRecord(TypedDict):
    kind: str
    years: list[int]
    on_date: str | None
    version_label: str | None
    include_current: bool


def keep_recent_turns(limit: int) -> Any:
    """Reducer: append new turns, keep only the most recent `limit`."""

    def reducer(existing: list[Turn] | None, new: list[Turn] | None) -> list[Turn]:
        return [*(existing or []), *(new or [])][-limit:]

    return reducer


class AgentState(TypedDict, total=False):
    # ---- persistent (session memory) ----
    history: Annotated[list[Turn], keep_recent_turns(40)]
    last_scope: ScopeRecord | None
    # ---- per turn ----
    session_id: str
    question: str
    analysis: dict[str, Any] | None
    versions: list[VersionInScope]
    evidence: dict[str, EvidenceItem]  # alias -> item
    research_messages: list[BaseMessage]
    research_steps: int
    selected: list[str]  # aliases chosen by the research step
    research_finished: bool  # finish_research was called
    research_sufficient: bool
    research_reason: str
    draft: dict[str, Any] | None
    attempts: int
    feedback: str | None
    verification: dict[str, Any] | None
    response: dict[str, Any] | None
