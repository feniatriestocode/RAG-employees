"""The agent's public response, returned by the API and rendered by the UI."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class ResponseStatus(StrEnum):
    ANSWERED = "answered"
    NOT_COVERED = "not_covered"  # the policy does not answer the question
    CLARIFICATION_NEEDED = "clarification_needed"
    OUT_OF_SCOPE = "out_of_scope"
    NO_MATCHING_VERSION = "no_matching_version"  # e.g. a year before the first edition
    UNVERIFIED = "unverified"  # an answer was drafted but failed verification


class VerificationStatus(StrEnum):
    PASSED = "passed"
    PARTIAL = "partial"  # unsupported points were removed
    CITATIONS_ONLY = "citations_only"  # code checks passed; LLM fact check was unavailable
    FAILED = "failed"
    SKIPPED = "skipped"  # no answer was generated (e.g. clarification)


class Citation(BaseModel):
    ref: int = Field(description="1-based reference number used in the answer text.")
    chunk_id: str
    document: str
    version_label: str
    section: str
    pages: str
    quote: str


class AnswerItem(BaseModel):
    text: str
    citation_refs: list[int] = Field(default_factory=list)


class PolicyVersionUsed(BaseModel):
    version_id: str | None
    title: str | None
    note: str
    exact: bool


class Verification(BaseModel):
    status: VerificationStatus
    issues: list[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    session_id: str
    status: ResponseStatus
    answer: str = Field(description="Markdown answer, ready to display.")
    decision: AnswerItem | None = None
    actions: list[AnswerItem] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    policy_versions: list[PolicyVersionUsed] = Field(default_factory=list)
    verification: Verification = Field(
        default_factory=lambda: Verification(status=VerificationStatus.SKIPPED)
    )
    standalone_question: str | None = None
