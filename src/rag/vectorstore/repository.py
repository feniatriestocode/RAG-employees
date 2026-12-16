"""Data access for policy documents, versions and chunks.

All SQL lives here. Callers work with domain objects from :mod:`rag.models`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from rag.embeddings.encoder import Vector
from rag.models import Chunk, DocumentMetadata, DocumentVersion, VersionStatus

logger = logging.getLogger(__name__)

_VERSION_COLUMNS = """
    v.version_id, v.family_id, f.name AS family_name, v.title, v.version_label, v.year,
    v.effective_from, v.effective_to, v.status, v.source_uri, v.sha256, v.page_count
"""
_CHUNK_COLUMNS = """
    c.chunk_id, c.version_id, c.section_number, c.section_title, c.ordinal,
    c.page_start, c.page_end, c.text
"""


class PolicyRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    # ------------------------------------------------------------------ versions

    def find_version_by_sha256(self, sha256: str) -> DocumentVersion | None:
        with self._pool.connection() as conn:
            row = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_VERSION_COLUMNS} FROM document_version v "
                    "JOIN policy_family f USING (family_id) WHERE v.sha256 = %s",
                    (sha256,),
                )
                .fetchone()
            )
        return _to_version(row) if row else None

    def get_version(self, version_id: str) -> DocumentVersion | None:
        with self._pool.connection() as conn:
            row = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_VERSION_COLUMNS} FROM document_version v "
                    "JOIN policy_family f USING (family_id) WHERE v.version_id = %s",
                    (version_id,),
                )
                .fetchone()
            )
        return _to_version(row) if row else None

    def list_versions(
        self, family_id: str | None = None, *, indexed_only: bool = True
    ) -> list[DocumentVersion]:
        clauses, params = [], []
        if family_id:
            clauses.append("v.family_id = %s")
            params.append(family_id)
        if indexed_only:
            clauses.append("v.status = 'indexed'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_VERSION_COLUMNS} FROM document_version v "
                    f"JOIN policy_family f USING (family_id) {where} "
                    "ORDER BY v.family_id, v.effective_from",
                    params,
                )
                .fetchall()
            )
        return [_to_version(r) for r in rows]

    def save_indexed_version(
        self,
        meta: DocumentMetadata,
        *,
        source_uri: str,
        sha256: str,
        page_count: int,
        parser_version: str,
        embedding_model: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Vector],
    ) -> None:
        """Atomically store a fully processed version and make it retrievable.

        In one transaction: upsert family and version, replace its chunks, recompute the
        family's validity windows, and set status to 'indexed'. Readers never observe a
        half-written version.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO policy_family (family_id, name, organization) VALUES (%s, %s, %s) "
                "ON CONFLICT (family_id) DO UPDATE SET "
                "organization = COALESCE(EXCLUDED.organization, policy_family.organization)",
                (meta.family_id, meta.family_name, meta.organization),
            )
            conn.execute(
                """
                INSERT INTO document_version (
                    version_id, family_id, title, version_label, year, effective_from,
                    status, source_uri, sha256, page_count, parser_version, embedding_model)
                VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s, %s, %s, %s, %s)
                ON CONFLICT (version_id) DO UPDATE SET
                    title = EXCLUDED.title, year = EXCLUDED.year,
                    effective_from = EXCLUDED.effective_from, status = 'pending',
                    source_uri = EXCLUDED.source_uri, sha256 = EXCLUDED.sha256,
                    page_count = EXCLUDED.page_count, parser_version = EXCLUDED.parser_version,
                    embedding_model = EXCLUDED.embedding_model, error = NULL, ingested_at = now(),
                    withdrawn_at = NULL
                """,
                (
                    meta.version_id,
                    meta.family_id,
                    meta.title,
                    meta.version_label,
                    meta.year,
                    meta.effective_from,
                    source_uri,
                    sha256,
                    page_count,
                    parser_version,
                    embedding_model,
                ),
            )
            conn.execute("DELETE FROM chunk WHERE version_id = %s", (meta.version_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunk (chunk_id, version_id, section_number, section_title,
                                       ordinal, page_start, page_end, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.version_id,
                            c.section_number,
                            c.section_title,
                            c.ordinal,
                            c.page_start,
                            c.page_end,
                            c.text,
                            e,
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )
            conn.execute(
                "UPDATE document_version SET status = 'indexed' WHERE version_id = %s",
                (meta.version_id,),
            )
            _recompute_validity(conn, meta.family_id)

    def withdraw_version(self, version_id: str) -> DocumentVersion | None:
        """Take an indexed version out of service, in one transaction.

        Its chunks stay (old answers in the audit log still point at them) but it is never
        retrieved again, and the family's validity windows close the gap it leaves.
        Returns None if there is no indexed version with that id.
        """
        return self._set_status(version_id, VersionStatus.INDEXED, VersionStatus.WITHDRAWN)

    def reinstate_version(self, version_id: str) -> DocumentVersion | None:
        """Put a withdrawn version back in service (its chunks were kept)."""
        return self._set_status(version_id, VersionStatus.WITHDRAWN, VersionStatus.INDEXED)

    def _set_status(
        self, version_id: str, current: VersionStatus, new: VersionStatus
    ) -> DocumentVersion | None:
        with self._pool.connection() as conn, conn.transaction():
            row = conn.execute(
                "UPDATE document_version SET status = %s, withdrawn_at = "
                "CASE WHEN %s::text = 'withdrawn' THEN now() END "
                "WHERE version_id = %s AND status = %s RETURNING family_id",
                (new.value, new.value, version_id, current.value),
            ).fetchone()
            if row is None:
                return None
            _recompute_validity(conn, row[0])
        logger.info("version %s: %s -> %s", version_id, current.value, new.value)
        return self.get_version(version_id)

    def purge_version(self, version_id: str) -> DocumentVersion | None:
        """Delete a version and its chunks and embeddings for good. Returns what was deleted."""
        version = self.get_version(version_id)
        if version is None:
            return None
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM document_version WHERE version_id = %s", (version_id,))
            _recompute_validity(conn, version.family_id)
        logger.warning("version %s purged", version_id)
        return version

    # ------------------------------------------------------------------ chunks

    def vector_search(
        self, embedding: Vector, version_ids: Sequence[str], limit: int, ef_search: int = 100
    ) -> list[Chunk]:
        """Nearest chunks by cosine distance, restricted to the given versions."""
        with self._pool.connection() as conn, conn.transaction():
            # Filtered HNSW: keep scanning until enough rows pass the version filter.
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}".encode())
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_CHUNK_COLUMNS} FROM chunk c "
                    "WHERE c.version_id = ANY(%s) ORDER BY c.embedding <=> %s LIMIT %s",
                    (list(version_ids), embedding, limit),
                )
                .fetchall()
            )
        return [_to_chunk(r) for r in rows]

    def keyword_search(self, query: str, version_ids: Sequence[str], limit: int) -> list[Chunk]:
        """Full-text search (OR of the query's lexemes, ranked by cover density)."""
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"""
                WITH q AS (
                    SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')
                           ::tsquery AS query
                )
                SELECT {_CHUNK_COLUMNS} FROM chunk c, q
                WHERE q.query IS NOT NULL AND c.version_id = ANY(%s) AND c.tsv @@ q.query
                ORDER BY ts_rank_cd(c.tsv, q.query) DESC, c.chunk_id
                LIMIT %s
                """,
                    (query, list(version_ids), limit),
                )
                .fetchall()
            )
        return [_to_chunk(r) for r in rows]

    def get_section_chunks(self, version_id: str, section_number: int) -> list[Chunk]:
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_CHUNK_COLUMNS} FROM chunk c "
                    "WHERE c.version_id = %s AND c.section_number = %s ORDER BY c.ordinal",
                    (version_id, section_number),
                )
                .fetchall()
            )
        return [_to_chunk(r) for r in rows]

    def list_sections(self, version_id: str) -> list[tuple[int | None, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT section_number, section_title FROM chunk "
                "WHERE version_id = %s ORDER BY section_number",
                (version_id,),
            ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"SELECT {_CHUNK_COLUMNS} FROM chunk c WHERE c.chunk_id = ANY(%s)",
                    (list(chunk_ids),),
                )
                .fetchall()
            )
        by_id = {r["chunk_id"]: _to_chunk(r) for r in rows}
        return [by_id[i] for i in chunk_ids if i in by_id]


def _recompute_validity(conn: Connection, family_id: str) -> None:
    """Each indexed version is valid until the next one (by effective_from) starts."""
    conn.execute(
        """
        UPDATE document_version v SET effective_to = n.next_from
        FROM (
            SELECT version_id,
                   LEAD(effective_from) OVER (ORDER BY effective_from) AS next_from
            FROM document_version
            WHERE family_id = %s AND status = 'indexed'
        ) n
        WHERE v.version_id = n.version_id
          AND v.effective_to IS DISTINCT FROM n.next_from
        """,
        (family_id,),
    )


def _to_version(row: dict[str, Any]) -> DocumentVersion:
    return DocumentVersion(
        version_id=row["version_id"],
        family_id=row["family_id"],
        family_name=row["family_name"],
        title=row["title"],
        version_label=row["version_label"],
        year=row["year"],
        effective_from=row["effective_from"],
        effective_to=row["effective_to"],
        status=VersionStatus(row["status"]),
        source_uri=row["source_uri"],
        sha256=row["sha256"],
        page_count=row["page_count"],
    )


def _to_chunk(row: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        version_id=row["version_id"],
        section_number=row["section_number"],
        section_title=row["section_title"],
        ordinal=row["ordinal"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        text=row["text"],
    )
