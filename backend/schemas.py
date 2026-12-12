"""Request/response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatConfigIn(BaseModel):
    """Runtime overrides sent by the frontend sidebar controls."""

    openrouter_api_key: str | None = None
    openrouter_llm_model: str | None = Field(default=None, min_length=1)
    openrouter_embedding_model: str | None = Field(default=None, min_length=1)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_rerank: bool | None = None
    source_filter: str | None = None


class ChatRequestIn(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: str | None = None
    config: ChatConfigIn | None = None


class CitationOut(BaseModel):
    source: str
    rel_path: str
    page: int
    snippet: str
    chunk_id: str = ""


class ChatResponseOut(BaseModel):
    conversation_id: str
    answer: str
    citations: list[CitationOut] = []
    standalone_question: str = ""
    turn_count: int = 0
    max_turns: int = 5


class CreateConversationIn(BaseModel):
    title: str | None = None


class RenameConversationIn(BaseModel):
    title: str = Field(min_length=1)


class ConversationSummaryOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]] = []
    turn_count: int = 0
    max_turns: int = 5


class ConfigOut(BaseModel):
    """Public (secret-free) configuration for the frontend."""

    provider: str
    base_url: str
    llm_model: str
    embedding_model: str
    retrieval_mode: str
    top_k: int
    use_rerank: bool = False
    rerank_model: str = ""
    has_api_key: bool
    max_history_turns: int
    max_upload_mb: int
    pdf_dir: str


class StatusOut(BaseModel):
    collection_id: str
    qdrant_location: str = ""
    qdrant_mode: str = ""
    exists: bool
    bm25_ready: bool
    file_count: int
    page_count: int
    chunk_count: int
    files: list[str] = []
    embedding_model: str


class DocumentPreviewOut(BaseModel):
    """One cited page rendered for the citation preview popup."""

    source: str
    rel_path: str
    page: int
    format: str
    html: str
    highlighted: bool


class IngestRequestIn(BaseModel):
    reset: bool = False
    config: ChatConfigIn | None = None


class IngestionStatsOut(BaseModel):
    collection_id: str
    total_files: int
    indexed_files: int
    skipped_files: int
    removed_files: int
    failed_files: list[str] = []
    total_pages: int
    scanned_pages: int
    total_chunks: int
    elapsed_seconds: float
