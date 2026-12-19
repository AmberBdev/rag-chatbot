"""Request/response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from rag.config import QueryMode

EngineState = Literal["loading", "ready", "error", "missing"]


class ChatConfigIn(BaseModel):
    """Runtime overrides sent by the frontend sidebar controls."""

    openrouter_api_key: str | None = None
    openrouter_llm_model: str | None = Field(default=None, min_length=1)
    retrieval_mode: QueryMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)


class ChatRequestIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    config: ChatConfigIn | None = None


class CitationOut(BaseModel):
    source: str
    rel_path: str
    page: int | None = None
    end_page: int | None = None
    snippet: str
    chunk_id: str = ""


class EntityOut(BaseModel):
    name: str
    type: str = ""
    description: str = ""


class RelationOut(BaseModel):
    source: str
    target: str
    description: str = ""
    keywords: str = ""


class ChatResponseOut(BaseModel):
    conversation_id: str
    answer: str
    citations: list[CitationOut] = []
    entities: list[EntityOut] = []
    relations: list[RelationOut] = []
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
    keyword_llm_model: str
    kg_embedding_model: str
    retrieval_mode: str
    retrieval_modes: list[str]
    top_k: int
    has_api_key: bool
    max_history_turns: int


class StatusOut(BaseModel):
    """Knowledge-graph state and size."""

    state: EngineState
    detail: str = ""
    kg_working_dir: str
    doc_count: int = 0
    chunk_count: int = 0
    entity_count: int = 0
    relation_count: int = 0
    files: list[str] = []


class DocumentPreviewOut(BaseModel):
    """Cited page(s) rendered for the citation preview popup."""

    source: str
    rel_path: str
    page: int
    end_page: int | None = None
    format: str
    html: str
    highlighted: bool


class GraphNodeOut(BaseModel):
    """One entity in the graph viewer."""

    id: str
    type: str
    description: str = ""
    files: list[str] = []
    degree: int = 0


class GraphEdgeOut(BaseModel):
    """One relation in the graph viewer."""

    id: str
    source: str
    target: str
    description: str = ""
    keywords: str = ""
    weight: float = 1.0
    files: list[str] = []


class GraphOut(BaseModel):
    """Subgraph around one entity (or the most connected entities for ``*``)."""

    label: str
    nodes: list[GraphNodeOut]
    edges: list[GraphEdgeOut]
    is_truncated: bool = False
