"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROVIDER_DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "openai": ("gpt-4o-mini", "text-embedding-3-small"),
    "anthropic": ("claude-3-5-haiku-latest", "text-embedding-3-small"),
    "google": ("gemini-3.5-flash-lite", "models/gemini-embedding-001"),
}

_OPENAI_DEFAULT_LLM = PROVIDER_DEFAULT_MODELS["openai"][0]
_OPENAI_DEFAULT_EMB = PROVIDER_DEFAULT_MODELS["openai"][1]


class Settings(BaseSettings):
    """Centralized settings for the RAG PDF Chatbot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Mode ---
    mode: Literal["api", "local"] = "api"

    # --- API mode ---
    api_provider: Literal["openai", "anthropic", "google"] = "openai"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    api_llm_model: str = _OPENAI_DEFAULT_LLM
    api_embedding_model: str = _OPENAI_DEFAULT_EMB

    # --- Local mode ---
    local_backend: Literal["ollama", "huggingface"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    local_llm_model: str = "qwen2.5:7b"
    local_embedding_model: str = "bge-m3"

    # --- RAG ---
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=150, ge=0, le=5000)
    top_k: int = Field(default=5, ge=1, le=50)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    semantic_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.35, ge=0.0, le=1.0)
    use_mmr: bool = True
    use_rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    repeat_penalty: float = Field(default=1.12, ge=1.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    max_history_turns: int = Field(default=5, ge=1, le=50)
    max_history_tokens: int = Field(default=2000, ge=200, le=32000)
    embedding_batch_size: int = Field(default=64, ge=1, le=1024)
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    request_timeout: int = Field(default=60, ge=5, le=600)
    max_retries: int = Field(default=3, ge=0, le=10)

    # --- Paths ---
    pdf_dir: Path = Path("PDF-20261205T141443Z-1-001/PDF")
    vectorstore_dir: Path = Path("data/vectorstore")
    conversations_file: Path = Path("data/conversations.json")
    log_level: str = "INFO"

    @field_validator(
        "openai_api_key", "anthropic_api_key", "google_api_key", "gemini_api_key", mode="before"
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> "Settings":
        # Allow GEMINI_API_KEY as an alias for GOOGLE_API_KEY.
        if self.google_api_key is None and self.gemini_api_key is not None:
            self.google_api_key = self.gemini_api_key

        # Auto-select provider-appropriate defaults if user switched API_PROVIDER without changing model names.
        if self.api_provider != "openai":
            default_llm, default_emb = PROVIDER_DEFAULT_MODELS[self.api_provider]
            if self.api_llm_model == _OPENAI_DEFAULT_LLM:
                self.api_llm_model = default_llm
            if self.api_embedding_model == _OPENAI_DEFAULT_EMB:
                self.api_embedding_model = default_emb

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than CHUNK_SIZE ({self.chunk_size})."
            )
        if self.retrieval_mode == "hybrid" and (self.semantic_weight + self.keyword_weight) <= 0:
            raise ValueError("SEMANTIC_WEIGHT + KEYWORD_WEIGHT must be > 0 in hybrid mode.")
        return self

    def validate_provider_credentials(self) -> None:
        """Ensure required API credentials exist when MODE=api."""
        if self.mode != "api":
            return

        if self.api_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "MODE=api với API_PROVIDER=openai yêu cầu OPENAI_API_KEY trong file .env."
            )
        if self.api_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError(
                "MODE=api với API_PROVIDER=anthropic yêu cầu ANTHROPIC_API_KEY trong file .env."
            )
        if self.api_provider == "google" and not self.google_api_key:
            raise ValueError(
                "MODE=api với API_PROVIDER=google (Gemini) yêu cầu GOOGLE_API_KEY (hoặc GEMINI_API_KEY) "
                "trong file .env. Bạn có thể tạo API key miễn phí tại https://aistudio.google.com/apikey"
            )

    def get_secret(self, provider: str) -> str | None:
        """Return plain API key string for the requested provider."""
        mapping = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "google": self.google_api_key,
        }
        secret = mapping.get(provider)
        return secret.get_secret_value() if secret else None

    @property
    def active_llm_model(self) -> str:
        """Return the active LLM model name according to current mode."""
        return self.api_llm_model if self.mode == "api" else self.local_llm_model

    @property
    def active_embedding_model(self) -> str:
        """Return the active embedding model name according to current mode."""
        return self.api_embedding_model if self.mode == "api" else self.local_embedding_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached default Settings instance."""
    return Settings()
