"""Database connection pool and schema management."""

from __future__ import annotations

import logging
from importlib import resources

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg_pool import ConnectionPool

from rag.config import Settings

logger = logging.getLogger(__name__)


def _configure(conn: Connection) -> None:
    register_vector(conn)


def create_pool(settings: Settings, *, open_wait: bool = True) -> ConnectionPool:
    """Create a connection pool. Every connection has the pgvector type registered."""
    ensure_extension(settings.database_url)
    pool = ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        configure=_configure,
        open=True,
        name="rag",
    )
    if open_wait:
        pool.wait(timeout=10)
    return pool


def ensure_extension(database_url: str) -> None:
    """The vector type must exist before connections can register it."""
    with Connection.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")


def init_schema(pool: ConnectionPool, embedding_dim: int) -> None:
    """Create tables and indexes if they do not exist (idempotent)."""
    ddl = resources.files("rag.vectorstore").joinpath("schema.sql").read_text(encoding="utf-8")
    ddl = ddl.replace("{embedding_dim}", str(int(embedding_dim)))
    with pool.connection() as conn:
        conn.execute(ddl.encode())  # trusted, packaged DDL
        _check_dimension(conn, embedding_dim)
    logger.info("schema ready (embedding_dim=%d)", embedding_dim)


def _check_dimension(conn: Connection, embedding_dim: int) -> None:
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = 'chunk'::regclass AND attname = 'embedding'"
    ).fetchone()
    if row and row[0] != embedding_dim:
        raise RuntimeError(
            f"database stores {row[0]}-d embeddings but EMBEDDING_DIM={embedding_dim}; "
            "re-index into a fresh database or change the model back"
        )
