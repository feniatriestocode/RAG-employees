"""Application settings, loaded from environment variables and `.env`.

All tunables live here so that behaviour can be changed per environment without code changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Field names map to upper-case env vars (e.g. DATABASE_URL)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Infrastructure ---
    database_url: str = Field(
        default="postgresql://rag:rag@localhost:5433/rag",
        description="libpq connection string for Postgres with pgvector.",
    )
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10
    log_level: str = "INFO"
    log_json: bool = False

    # --- Embeddings (local, via fastembed / ONNX) ---
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    embedding_batch_size: int = 32
    model_cache_dir: Path = Field(
        default=Path.home() / ".cache" / "rag-employees" / "models",
        description="Where local ONNX models are downloaded (fastembed defaults to /tmp).",
    )

    # --- Chunking ---
    chunk_target_words: int = Field(default=160, ge=40)
    chunk_max_words: int = Field(default=240, ge=60)
    chunk_overlap_sentences: int = Field(default=1, ge=0)

    # --- Retrieval ---
    retrieval_candidates: int = Field(default=20, ge=1, description="Per-retriever candidates.")
    retrieval_top_k: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal-rank-fusion constant.")
    reranker_enabled: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    hnsw_ef_search: int = 100

    # --- LLM (Gemini via AI Studio) ---
    llm_provider: str = Field(
        default="gemini",
        pattern="^(gemini|demo)$",
        description="'demo' = offline rule-based stand-in (no key, no quota), for demos and UI.",
    )
    google_api_key: SecretStr | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.1-flash-lite", "gemini-3.5-flash"],
        description="Tried in order when the primary model errors (e.g. 503 overload).",
    )
    llm_timeout_s: float = 25.0
    llm_cooldown_s: float = Field(default=60.0, description="Skip a failed model this long.")
    llm_max_retries: int = Field(
        default=0, ge=0, description="Retries per model; fallback models handle overloads."
    )

    # --- Agent ---
    agent_max_research_steps: int = Field(default=3, ge=1, description="Tool-calling rounds.")
    agent_max_answer_attempts: int = Field(default=2, ge=1, description="Generate+verify tries.")
    agent_judge_enabled: bool = True
    agent_max_expanded_sections: int = Field(
        default=3, ge=0, description="Selected chunks are expanded to their full sections."
    )

    # --- API ---
    api_key: SecretStr | None = Field(
        default=None, description="If set, every /v1 request must send header X-API-Key."
    )
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = Field(default=50, ge=1)
    warm_up_models: bool = Field(default=True, description="Load models at API start-up.")

    # --- Session memory ---
    memory_backend: str = Field(default="postgres", pattern="^(postgres|memory)$")
    memory_prompt_turns: int = Field(default=6, ge=0, description="Turns shown to the LLM.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
