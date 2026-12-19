"""Application configuration loaded from environment variables / ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_LLM_MODEL = "anthropic/claude-haiku-5.5"

# The knowledge graph in ``data/kg_storage`` was built by the Build-knowledge-graph
# project with this embedding model. Queries MUST use the same model, dimension
# and input types, otherwise query vectors do not live in the stored vector space.
KG_DEFAULT_EMBEDDING_MODEL = "perplexity/pplx-embed-v2-context-0.6b"
KG_DEFAULT_EMBEDDING_DIM = 1024

QueryMode = Literal["mix", "local", "global", "hybrid", "naive"]
QUERY_MODES: tuple[str, ...] = ("mix", "local", "global", "hybrid", "naive")


class Settings(BaseSettings):
    """Centralized settings for the knowledge-graph RAG chatbot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- OpenRouter (answer LLM, keyword LLM and query embeddings) ---
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = OPENROUTER_DEFAULT_BASE_URL
    openrouter_llm_model: str = OPENROUTER_DEFAULT_LLM_MODEL
    openrouter_app_title: str = "rag-chatbot"
    openrouter_http_referer: str | None = None

    # --- Knowledge graph (LightRAG storage built by Build-knowledge-graph) ---
    kg_working_dir: Path = Path("data/kg_storage")
    kg_workspace: str = ""
    kg_embedding_model: str = KG_DEFAULT_EMBEDDING_MODEL
    kg_embedding_dim: int = Field(default=KG_DEFAULT_EMBEDDING_DIM, ge=32, le=8192)
    kg_embedding_max_tokens: int = Field(default=8192, ge=256, le=32768)
    kg_query_input_type: str = "query"
    kg_document_input_type: str = "document"
    # LLM used by LightRAG to extract query keywords (None = the answer LLM).
    kg_keyword_llm_model: str | None = None
    kg_query_mode: QueryMode = "mix"
    kg_top_k: int = Field(default=40, ge=1, le=200)
    kg_chunk_top_k: int = Field(default=10, ge=1, le=50)
    kg_max_entity_tokens: int = Field(default=6000, ge=0, le=100_000)
    kg_max_relation_tokens: int = Field(default=8000, ge=0, le=100_000)
    kg_max_total_tokens: int = Field(default=30000, ge=1000, le=200_000)
    kg_cosine_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    # Max entities/relations shown under each answer in the UI.
    kg_display_entities: int = Field(default=10, ge=0, le=100)
    kg_display_relations: int = Field(default=10, ge=0, le=100)
    # Seconds allowed for loading the graph into memory at startup.
    kg_startup_timeout: int = Field(default=600, ge=30, le=3600)

    # --- Answer generation & memory ---
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=8192, ge=64, le=8192)
    max_history_turns: int = Field(default=5, ge=1, le=50)
    max_history_tokens: int = Field(default=2000, ge=200, le=32000)
    request_timeout: int = Field(default=60, ge=5, le=600)
    max_retries: int = Field(default=3, ge=0, le=10)

    # --- Paths ---
    # Source Markdown documents (used to render citation previews).
    docs_dir: Path = Field(
        default=Path("data"), validation_alias=AliasChoices("docs_dir", "pdf_dir")
    )
    conversations_file: Path = Path("data/conversations.json")
    log_level: str = "INFO"

    # --- FastAPI backend / frontend serving ---
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    # Extra browser origins allowed to call the API (JSON list). Empty = same-origin
    # only, which is all the bundled frontend needs.
    api_cors_origins: list[str] = Field(default_factory=list)
    frontend_dir: Path = Path("frontend")

    @field_validator(
        "openrouter_api_key",
        "openrouter_http_referer",
        "kg_keyword_llm_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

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
        if self.openrouter_api_key is None:
            return None
        return self.openrouter_api_key.get_secret_value()

    @property
    def keyword_llm_model(self) -> str:
        """Model LightRAG uses for query keyword extraction."""
        return self.kg_keyword_llm_model or self.openrouter_llm_model
