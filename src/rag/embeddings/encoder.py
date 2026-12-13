"""Embedding models.

`Embedder` is the interface the rest of the code depends on; `FastEmbedEmbedder` is the
local implementation (ONNX runtime, CPU, no API key). Swapping in a hosted embedding API
means adding another implementation, not changing callers.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

Vector = NDArray[np.float32]


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class FastEmbedEmbedder:
    """Local embeddings via fastembed. Models are downloaded once and cached."""

    def __init__(
        self, model_name: str, dimension: int, batch_size: int = 32, cache_dir: str | None = None
    ) -> None:
        from fastembed import TextEmbedding  # heavy import, keep it lazy

        logger.info("loading embedding model %s", model_name)
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.model_name = model_name
        self.dimension = dimension
        self._batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        vectors = [
            np.asarray(v, dtype=np.float32)
            for v in self._model.passage_embed(list(texts), batch_size=self._batch_size)
        ]
        self._check(vectors)
        return vectors

    def embed_query(self, text: str) -> Vector:
        vector = np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)
        self._check([vector])
        return vector

    def _check(self, vectors: list[Vector]) -> None:
        if vectors and vectors[0].shape[0] != self.dimension:
            raise ValueError(
                f"model {self.model_name} returns {vectors[0].shape[0]}-d vectors, "
                f"but EMBEDDING_DIM={self.dimension}"
            )
