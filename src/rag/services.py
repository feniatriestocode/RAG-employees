"""Composition root: builds the object graph from settings.

The CLI, the API and tests get their dependencies from here instead of constructing them
ad hoc, so wiring (and model loading) happens in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from psycopg_pool import ConnectionPool

from rag.agent.graph import build_graph
from rag.agent.memory import create_checkpointer
from rag.agent.nodes import AgentNodes
from rag.agent.service import PolicyAgent
from rag.config import Settings, get_settings
from rag.embeddings.encoder import Embedder, FastEmbedEmbedder
from rag.generation.demo import DemoLLM
from rag.generation.llm import LLM, GeminiLLM
from rag.ingestion.pipeline import IngestionService
from rag.retrieval.reranker import FastEmbedReranker, Reranker
from rag.retrieval.retriever import HybridRetriever
from rag.vectorstore.audit import AuditRepository
from rag.vectorstore.db import create_pool, init_schema
from rag.vectorstore.repository import PolicyRepository


@dataclass
class Services:
    settings: Settings
    _extra_pools: list[ConnectionPool] = field(default_factory=list)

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

    @cached_property
    def llm(self) -> LLM:
        if self.settings.llm_provider == "demo":
            return DemoLLM()
        return GeminiLLM(self.settings)

    @property
    def llm_model_name(self) -> str:
        """What the audit log records as the model."""
        return "demo" if self.settings.llm_provider == "demo" else self.settings.llm_model

    @cached_property
    def checkpointer(self) -> BaseCheckpointSaver[Any]:
        saver, pool = create_checkpointer(self.settings)
        if pool is not None:
            self._extra_pools.append(pool)
        return saver

    @cached_property
    def agent(self) -> PolicyAgent:
        nodes = AgentNodes(self.llm, self.retriever, self.repository, self.settings)
        graph = build_graph(nodes, self.settings, self.checkpointer)
        return PolicyAgent(graph, audit=self.audit, llm_model=self.llm_model_name)

    @cached_property
    def audit(self) -> AuditRepository:
        return AuditRepository(self.pool)

    def ping_database(self) -> None:
        """Raise if the database is unreachable (used by the readiness probe)."""
        with self.pool.connection() as conn:
            conn.execute("SELECT 1")

    def close(self) -> None:
        for pool in self._extra_pools:
            pool.close()
        if "pool" in self.__dict__:
            self.pool.close()


def build_services(settings: Settings | None = None) -> Services:
    return Services(settings or get_settings())
