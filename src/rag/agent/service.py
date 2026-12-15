"""PolicyAgent: the entry point used by the CLI and the API.

Validates input, runs the graph for one turn of a session, and writes an audit record for
every outcome, including failures.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Protocol

from langgraph.graph.state import CompiledStateGraph

from rag.agent.schemas import AgentResponse
from rag.agent.state import Turn
from rag.generation.prompts import PROMPT_VERSION
from rag.vectorstore.audit import AuditRecord

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


class InvalidQuestionError(ValueError):
    """The question was rejected before reaching the agent (safe to show the user)."""


class AuditSink(Protocol):
    def record(self, r: AuditRecord) -> None: ...


class PolicyAgent:
    def __init__(
        self,
        graph: CompiledStateGraph[Any],
        *,
        audit: AuditSink | None = None,
        llm_model: str = "unknown",
    ) -> None:
        self._graph = graph
        self._audit = audit
        self._llm_model = llm_model

    def ask(
        self, question: str, session_id: str | None = None, *, request_id: str | None = None
    ) -> AgentResponse:
        question = question.strip()
        if not question:
            raise InvalidQuestionError("question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise InvalidQuestionError(f"question is longer than {MAX_QUESTION_CHARS} characters")
        session_id = session_id or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            state = self._graph.invoke(
                {"question": question, "session_id": session_id},
                config={"configurable": {"thread_id": session_id}, "recursion_limit": 40},
            )
            response = AgentResponse.model_validate(state["response"])
        except Exception as exc:
            self._write(
                AuditRecord(
                    request_id=request_id,
                    session_id=session_id,
                    question=question,
                    status="error",
                    verification_status="skipped",
                    llm_model=self._llm_model,
                    prompt_version=PROMPT_VERSION,
                    latency_ms=_ms_since(started),
                    error=f"{type(exc).__name__}: {exc}"[:2000],
                )
            )
            raise

        latency_ms = _ms_since(started)
        logger.info(
            "answered session=%s status=%s verification=%s in %d ms",
            session_id,
            response.status.value,
            response.verification.status.value,
            latency_ms,
        )
        self._write(
            AuditRecord(
                request_id=request_id,
                session_id=session_id,
                question=question,
                standalone_question=response.standalone_question,
                status=response.status.value,
                verification_status=response.verification.status.value,
                verification_issues=response.verification.issues,
                version_ids=[v.version_id for v in response.policy_versions if v.version_id],
                cited_chunk_ids=[c.chunk_id for c in response.citations],
                answer=response.answer,
                llm_model=self._llm_model,
                prompt_version=PROMPT_VERSION,
                latency_ms=latency_ms,
            )
        )
        return response

    def history(self, session_id: str) -> list[Turn]:
        snapshot = self._graph.get_state({"configurable": {"thread_id": session_id}})
        return list((snapshot.values or {}).get("history", []))

    def _write(self, record: AuditRecord) -> None:
        if self._audit is not None:
            self._audit.record(record)


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
