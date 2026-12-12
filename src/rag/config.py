"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# Model selection (checked against the live OpenRouter catalog, 2026-12-12):
# - LLM: anthropic/claude-haiku-5.5 ($0.10/$0.50 per 1M) — best intelligence/healthcare
#   scores in the cheap tier, strong grounded-refusal behaviour for medical QA, and
#   ~4x cheaper per typical query than the previous gemini-3.5-flash-lite default.
# - Embedding: openai/text-embedding-3-small (1536-dim native) — chosen over
#   qwen3-embedding-8b after measuring OpenRouter throughput on this corpus:
#   ~164 texts/s (8 workers, batch 64) vs ~8 texts/s for qwen3-embedding-8b,
#   whose provider throttles to ~300 tok/s regardless of parallelism. The
#   :batch slug is async Batch API only (404 on the sync embeddings endpoint).
#   baai/bge-m3 (1024-dim) is the quality-first alternative at ~29 texts/s.
OPENROUTER_DEFAULT_LLM_MODEL = "anthropic/claude-haiku-5.5"
OPENROUTER_DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
# Local Qdrant server started with `docker compose up -d` (see docker-compose.yml);
# dashboard at http://localhost:6333/dashboard.
QDRANT_DEFAULT_URL = "http://localhost:6333"


class Settings(BaseSettings):
    """Centralized settings for the RAG PDF Chatbot (OpenRouter only)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- OpenRouter (sole LLM + embedding provider) ---
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = OPENROUTER_DEFAULT_BASE_URL
    openrouter_llm_model: str = OPENROUTER_DEFAULT_LLM_MODEL
    openrouter_embedding_model: str = OPENROUTER_DEFAULT_EMBEDDING_MODEL
    # Optional Matryoshka truncation for embedding vectors (client-side prefix cut +
    # renormalize; only for MRL models such as qwen3-embedding-*). None = keep the
    # model's native dimension. Set via EMBEDDING_DIMENSIONS, e.g. 1024 for Qwen3-8B.
    embedding_dimensions: int | None = Field(default=None, ge=32, le=4096)
    # Optional OpenRouter app-attribution headers (HTTP-Referer / X-OpenRouter-Title).
    openrouter_app_title: str = "rag-chatbot"
    openrouter_http_referer: str | None = None

    # --- Qdrant vector database (local by default) ---
    # Local server via Docker Compose (`docker compose up -d`): http://localhost:6333.
    # No API key needed unless the server itself is started with auth enabled.
    qdrant_url: str | None = QDRANT_DEFAULT_URL
    qdrant_api_key: SecretStr | None = None
    # Embedded on-disk Qdrant for tests/dev offline without a server.
    # When set, it takes precedence over qdrant_url.
    qdrant_path: Path | None = None

    # --- RAG ---
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=150, ge=0, le=5000)
    # "semantic": break at the weakest sentence-to-sentence transitions
    # (embeddings) with chunk_size as the hard cap; "recursive": fixed-size
    # character splitting with chunk_overlap.
    chunking_strategy: Literal["semantic", "recursive"] = "semantic"
    # Break at roughly this percentile of within-document sentence similarities
    # (lower = longer chunks). Semantic mode only.
    semantic_break_percentile: float = Field(default=10.0, ge=0.0, le=50.0)
    semantic_min_chunk_chars: int = Field(default=200, ge=0, le=5000)
    top_k: int = Field(default=5, ge=1, le=50)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    semantic_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.35, ge=0.0, le=1.0)
    use_mmr: bool = True
    use_rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    max_history_turns: int = Field(default=5, ge=1, le=50)
    max_history_tokens: int = Field(default=2000, ge=200, le=32000)
    embedding_batch_size: int = Field(default=64, ge=1, le=1024)
    embedding_workers: int = Field(default=8, ge=1, le=32)  # luồng embedding song song (chunking + upsert)
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    request_timeout: int = Field(default=60, ge=5, le=600)
    max_retries: int = Field(default=3, ge=0, le=10)

    # --- Paths ---
    pdf_dir: Path = Path("data")
    # Local auxiliary state only (ingestion manifest + BM25 cache); vectors live in Qdrant.
    state_dir: Path = Path("data/state")
    conversations_file: Path = Path("data/conversations.json")
    log_level: str = "INFO"

    # --- FastAPI backend / frontend serving ---
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    frontend_dir: Path = Path("frontend")

    @field_validator(
        "openrouter_api_key",
        "openrouter_http_referer",
        "qdrant_api_key",
        "qdrant_url",
        "qdrant_path",
        "embedding_dimensions",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than CHUNK_SIZE ({self.chunk_size})."
            )
        if self.retrieval_mode == "hybrid" and (self.semantic_weight + self.keyword_weight) <= 0:
            raise ValueError("SEMANTIC_WEIGHT + KEYWORD_WEIGHT must be > 0 in hybrid mode.")
        return self

    def validate_openrouter_credentials(self) -> None:
        """Ensure the OpenRouter API key exists."""
        if not self.openrouter_api_key:
            raise ValueError(
                "Thiếu OPENROUTER_API_KEY trong file .env. "
                "Hãy tạo API key tại openrouter.ai (Settings > Keys) rồi điền vào .env."
            )

    @property
    def openrouter_key(self) -> str | None:
        """Return the plain OpenRouter API key string, if configured."""
        return (
            self.openrouter_api_key.get_secret_value() if self.openrouter_api_key else None
        )

    @property
    def qdrant_key(self) -> str | None:
        """Return the plain Qdrant API key string, if configured."""
        return self.qdrant_api_key.get_secret_value() if self.qdrant_api_key else None

    @property
    def qdrant_is_embedded(self) -> bool:
        """True when Qdrant runs embedded from ``qdrant_path`` (no server)."""
        return self.qdrant_path is not None

    @property
    def qdrant_is_server(self) -> bool:
        """True when Qdrant runs as a server reachable at ``effective_qdrant_url``."""
        return not self.qdrant_is_embedded

    @property
    def effective_qdrant_url(self) -> str:
        """Qdrant server URL, falling back to the local default when unset/empty."""
        return self.qdrant_url or QDRANT_DEFAULT_URL

    @property
    def qdrant_location(self) -> str:
        """Human-readable Qdrant location: embedded path or server URL."""
        if self.qdrant_path is not None:
            return f"path:{self.qdrant_path}"
        return self.effective_qdrant_url

    @property
    def active_llm_model(self) -> str:
        """Return the active OpenRouter LLM model slug."""
        return self.openrouter_llm_model

    @property
    def active_embedding_model(self) -> str:
        """Return the active OpenRouter embedding model slug."""
        return self.openrouter_embedding_model

