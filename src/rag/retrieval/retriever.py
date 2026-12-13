"""Hybrid retrieval: vector + full-text search, fused with RRF, then cross-encoder reranked.

Both searches are restricted to the resolved policy versions, so evidence from another
year can never reach the answer.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from rag.config import Settings
from rag.embeddings.encoder import Embedder
from rag.models import Chunk, RetrievedChunk
from rag.retrieval.reranker import Reranker
from rag.vectorstore.repository import PolicyRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FusedCandidate:
    chunk: Chunk
    rrf_score: float
    vector_rank: int | None
    keyword_rank: int | None


def rrf_fuse(
    vector_hits: Sequence[Chunk], keyword_hits: Sequence[Chunk], k: int = 60
) -> list[FusedCandidate]:
    """Reciprocal rank fusion: score = sum(1 / (k + rank)). Ranks are 1-based."""
    chunks: dict[str, Chunk] = {}
    vranks: dict[str, int] = {}
    kranks: dict[str, int] = {}
    for rank, c in enumerate(vector_hits, start=1):
        chunks.setdefault(c.chunk_id, c)
        vranks.setdefault(c.chunk_id, rank)
    for rank, c in enumerate(keyword_hits, start=1):
        chunks.setdefault(c.chunk_id, c)
        kranks.setdefault(c.chunk_id, rank)

    def score(cid: str) -> float:
        s = 0.0
        if cid in vranks:
            s += 1.0 / (k + vranks[cid])
        if cid in kranks:
            s += 1.0 / (k + kranks[cid])
        return s

    fused = [
        FusedCandidate(chunks[cid], score(cid), vranks.get(cid), kranks.get(cid)) for cid in chunks
    ]
    fused.sort(key=lambda f: (-f.rrf_score, f.chunk.chunk_id))
    return fused


class HybridRetriever:
    def __init__(
        self,
        repo: PolicyRepository,
        embedder: Embedder,
        settings: Settings,
        reranker: Reranker | None = None,
    ) -> None:
        self._repo = repo
        self._embedder = embedder
        self._reranker = reranker
        self._s = settings
        self._titles: dict[str, str] = {}

    def search(
        self, query: str, version_ids: Sequence[str], top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not version_ids:
            return []
        top_k = top_k or self._s.retrieval_top_k
        n = self._s.retrieval_candidates

        vector_hits = self._repo.vector_search(
            self._embedder.embed_query(query), version_ids, n, ef_search=self._s.hnsw_ef_search
        )
        keyword_hits = self._repo.keyword_search(query, version_ids, n)
        fused = rrf_fuse(vector_hits, keyword_hits, k=self._s.rrf_k)
        logger.debug(
            "retrieval: %d vector, %d keyword, %d fused",
            len(vector_hits),
            len(keyword_hits),
            len(fused),
        )

        if self._reranker is not None and fused:
            scores = self._reranker.score(
                query, [f"{f.chunk.section_title}. {f.chunk.text}" for f in fused]
            )
            ranked = sorted(zip(fused, scores, strict=True), key=lambda p: -p[1])
            return [self._result(f, score=s, rerank=s) for f, s in ranked[:top_k]]
        return [self._result(f, score=f.rrf_score, rerank=None) for f in fused[:top_k]]

    def _result(self, f: FusedCandidate, *, score: float, rerank: float | None) -> RetrievedChunk:
        return RetrievedChunk(
            chunk=f.chunk,
            version_title=self._title(f.chunk.version_id),
            score=score,
            vector_rank=f.vector_rank,
            keyword_rank=f.keyword_rank,
            rerank_score=rerank,
        )

    def _title(self, version_id: str) -> str:
        if version_id not in self._titles:
            v = self._repo.get_version(version_id)
            self._titles[version_id] = v.title if v else version_id
        return self._titles[version_id]
