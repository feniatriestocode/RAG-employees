"""Request/response models of the REST API. Chat responses reuse the agent's model."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from rag.agent.schemas import AgentResponse

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=2000,
        examples=[
            "A customer wants a refund 10 days after purchase without a receipt. "
            "Based on the 2020 policy, what should I do?"
        ],
    )
    session_id: str | None = Field(
        default=None,
        pattern=SESSION_ID_PATTERN,
        description="Reuse it to continue a conversation; omit it to start a new one.",
    )


ChatResponse = AgentResponse


class TurnOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SessionHistory(BaseModel):
    session_id: str
    turns: list[TurnOut]


class PolicyVersionOut(BaseModel):
    version_id: str
    family_id: str
    title: str
    version_label: str
    year: int
    effective_from: date
    effective_to: date | None
    page_count: int


class DocumentIngestOut(BaseModel):
    filename: str
    status: Literal["indexed", "skipped_duplicate", "restored", "failed"]
    version_id: str | None = None
    chunks: int = 0
    error: str | None = None


class DocumentWithdrawOut(BaseModel):
    version_id: str
    title: str
    status: Literal["withdrawn"] = "withdrawn"


class ErrorBody(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


class HealthOut(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: dict[str, str] = Field(default_factory=dict)
