from collections.abc import Sequence

import numpy as np

from rag.config import Settings
from rag.models import Chunk
from rag.retrieval.retriever import HybridRetriever, rrf_fuse


def _chunk(cid: str, text: str = "text") -> Chunk:
    return Chunk(cid, "v2020", 1, "Refund Policy", 0, 1, 1, text)


A, B, C = _chunk("a"), _chunk("b"), _chunk("c")


def test_rrf_rewards_agreement():
    fused = rrf_fuse([A, B], [B, C], k=60)
    assert [f.chunk.chunk_id for f in fused] == ["b", "a", "c"]
    b = fused[0]
    assert (b.vector_rank, b.keyword_rank) == (2, 1)
    assert b.rrf_score == 1 / 62 + 1 / 61


class FakeRepo:
    def __init__(self, vector: list[Chunk], keyword: list[Chunk]) -> None:
        self.vector, self.keyword = vector, keyword
        self.seen_versions: list[Sequence[str]] = []

    def vector_search(self, embedding, version_ids, limit, ef_search=100):
        self.seen_versions.append(version_ids)
        return self.vector[:limit]

    def keyword_search(self, query, version_ids, limit):
        self.seen_versions.append(version_ids)
        return self.keyword[:limit]

    def get_version(self, version_id):
        return None


class FakeEmbedder:
    model_name, dimension = "fake", 3

    def embed_query(self, text):
        return np.zeros(3, dtype=np.float32)


class KeywordReranker:
    """Scores passages by whether they contain the word 'receipt'."""

    def score(self, query, passages):
        return [1.0 if "receipt" in p else 0.0 for p in passages]


def _retriever(repo, reranker=None):
    return HybridRetriever(repo, FakeEmbedder(), Settings(_env_file=None), reranker)  # type: ignore[arg-type]


def test_search_is_restricted_to_given_versions():
    repo = FakeRepo([A], [A])
    _retriever(repo).search("refund", ["v2020"])
    assert repo.seen_versions == [["v2020"], ["v2020"]]


def test_no_versions_means_no_results():
    assert _retriever(FakeRepo([A], [A])).search("refund", []) == []


def test_reranker_reorders_candidates():
    receipt = _chunk("r", "a paper receipt is required")
    hits = _retriever(FakeRepo([A, B, receipt], [A, B]), KeywordReranker()).search(
        "receipt?", ["v2020"], top_k=2
    )
    assert hits[0].chunk.chunk_id == "r"
    assert hits[0].rerank_score == 1.0
    assert len(hits) == 2


def test_without_reranker_uses_rrf_order():
    hits = _retriever(FakeRepo([A, B], [B])).search("q", ["v2020"], top_k=3)
    assert [h.chunk.chunk_id for h in hits] == ["b", "a"]
    assert hits[0].citation == "v2020, §1 Refund Policy, p. 1"
