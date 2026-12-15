"""Append-only audit log of agent answers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuditRecord:
    session_id: str
    question: str
    status: str
    verification_status: str
    llm_model: str
    prompt_version: str
    latency_ms: int
    answer: str = ""
    request_id: str | None = None
    standalone_question: str | None = None
    verification_issues: list[str] = field(default_factory=list)
    version_ids: list[str] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)
    error: str | None = None


class AuditRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def record(self, r: AuditRecord) -> None:
        """Write one record. A failing audit write is logged, never shown to the user."""
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO audit_event (
                        request_id, session_id, question, standalone_question, status,
                        verification_status, verification_issues, version_ids,
                        cited_chunk_ids, answer, llm_model, prompt_version, latency_ms, error)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        r.request_id,
                        r.session_id,
                        r.question,
                        r.standalone_question,
                        r.status,
                        r.verification_status,
                        Jsonb(r.verification_issues),
                        r.version_ids,
                        r.cited_chunk_ids,
                        r.answer,
                        r.llm_model,
                        r.prompt_version,
                        r.latency_ms,
                        r.error,
                    ),
                )
        except Exception:
            logger.exception("failed to write audit record (session %s)", r.session_id)

    def for_session(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            return (
                conn.cursor(row_factory=dict_row)
                .execute(
                    "SELECT created_at, request_id, question, status, verification_status, "
                    "version_ids, cited_chunk_ids, llm_model, prompt_version, latency_ms, error "
                    "FROM audit_event WHERE session_id = %s ORDER BY created_at DESC LIMIT %s",
                    (session_id, limit),
                )
                .fetchall()
            )
