"""Session memory: a LangGraph checkpointer keyed by session_id (the graph's thread_id)."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from rag.config import Settings

logger = logging.getLogger(__name__)


def create_checkpointer(
    settings: Settings,
) -> tuple[BaseCheckpointSaver[Any], ConnectionPool | None]:
    """Return (checkpointer, pool-to-close). Postgres in normal use; in-memory for tests."""
    if settings.memory_backend == "memory":
        return InMemorySaver(), None

    from langgraph.checkpoint.postgres import PostgresSaver

    # PostgresSaver needs autocommit connections that return dict rows.
    pool = ConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=settings.db_pool_max_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
        name="checkpointer",
    )
    saver = PostgresSaver(pool)  # type: ignore[arg-type]
    saver.setup()  # idempotent: creates checkpoint tables / runs its migrations
    logger.info("session memory: postgres checkpointer ready")
    return saver, pool
