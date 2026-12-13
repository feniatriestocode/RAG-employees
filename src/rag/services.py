"""Composition root: builds the object graph from settings.

The CLI, the API and tests get their dependencies from here instead of constructing them
ad hoc, so wiring (and model loading) happens in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from psycopg_pool import ConnectionPool

from rag.config import Settings, get_settings
from rag.embeddings.encoder import Embedder, FastEmbedEmbedder
from rag.ingestion.pipeline import IngestionService
from rag.retrieval.reranker import FastEmbedReranker, Reranker
from rag.retrieval.retriever import HybridRetriever
from rag.vectorstore.db import create_pool, init_schema
from rag.vectorstore.repository import PolicyRepository


@dataclass
class Services:
    settings: Settings

    @cached_property
    def pool(self) -> ConnectionPool:
        pool = create_pool(self.settings)
        init_schema(pool, self.settings.embedding_dim)
        return pool

    @cached_property
    def repository(self) -> PolicyRepository:
        return PolicyRepository(self.pool)

    @cached_property
    def embedder(self) -> Embedder:
        s = self.settings
        return FastEmbedEmbedder(
            s.embedding_model, s.embedding_dim, s.embedding_batch_size, str(s.model_cache_dir)
        )

    @cached_property
    def reranker(self) -> Reranker | None:
        s = self.settings
        if not s.reranker_enabled:
            return None
        return FastEmbedReranker(s.reranker_model, str(s.model_cache_dir))

    @cached_property
    def retriever(self) -> HybridRetriever:
        return HybridRetriever(self.repository, self.embedder, self.settings, self.reranker)

    @cached_property
    def ingestion(self) -> IngestionService:
        return IngestionService(self.repository, self.embedder, self.settings)

    def close(self) -> None:
        if "pool" in self.__dict__:
            self.pool.close()


def build_services(settings: Settings | None = None) -> Services:
    return Services(settings or get_settings())
