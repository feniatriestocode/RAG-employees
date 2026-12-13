"""PolicyAgent: the entry point used by the CLI and the API."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from rag.agent.schemas import AgentResponse
from rag.agent.state import Turn

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


class PolicyAgent:
    def __init__(self, graph: CompiledStateGraph[Any]) -> None:
        self._graph = graph

    def ask(self, question: str, session_id: str | None = None) -> AgentResponse:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question is longer than {MAX_QUESTION_CHARS} characters")
        session_id = session_id or uuid.uuid4().hex
        started = time.perf_counter()
        state = self._graph.invoke(
            {"question": question, "session_id": session_id},
            config={"configurable": {"thread_id": session_id}, "recursion_limit": 40},
        )
        response = AgentResponse.model_validate(state["response"])
        logger.info(
            "answered session=%s status=%s verification=%s in %.1fs",
            session_id,
            response.status.value,
            response.verification.status.value,
            time.perf_counter() - started,
        )
        return response

    def history(self, session_id: str) -> list[Turn]:
        snapshot = self._graph.get_state({"configurable": {"thread_id": session_id}})
        return list((snapshot.values or {}).get("history", []))
