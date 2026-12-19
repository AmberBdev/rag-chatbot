"""Turn LightRAG ``aquery_data`` results into chatbot context objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Protocol

from rag.config import QueryMode


class KGQueryBackend(Protocol):
    """What the retriever needs from :class:`rag.kg.engine.KGEngine` (fakeable in tests)."""

    chunk_pages: dict[str, dict[str, int]]

    def query_data(
        self, query: str, *, mode: str | None = None, chunk_top_k: int | None = None
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class KGEntity:
    """One graph entity used as context."""

    name: str
    type: str = ""
    description: str = ""
    file_path: str = ""


@dataclass(frozen=True)
class KGRelation:
    """One graph relation (edge) used as context."""

    source: str
    target: str
    description: str = ""
    keywords: str = ""
    weight: float = 1.0
    file_path: str = ""


@dataclass(frozen=True)
class KGChunk:
    """One source text chunk (verbatim Markdown) with page numbers."""

    chunk_id: str
    content: str
    file_path: str
    page: int | None = None
    end_page: int | None = None

    @property
    def source(self) -> str:
        """Display file name of the chunk's document."""
        return PurePosixPath(self.file_path).name or self.file_path or "unknown"


@dataclass
class KGContext:
    """Everything retrieved for one question."""

    entities: list[KGEntity] = field(default_factory=list)
    relations: list[KGRelation] = field(default_factory=list)
    chunks: list[KGChunk] = field(default_factory=list)
    keywords: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when nothing usable was retrieved (no source chunks)."""
        return not self.chunks


def _split_file_paths(value: Any) -> str:
    """LightRAG joins multiple source files with ``<SEP>``; keep the first for display."""
    text = str(value or "")
    return text.split("<SEP>", 1)[0].strip()


def parse_query_result(
    result: dict[str, Any],
    chunk_pages: dict[str, dict[str, int]] | None = None,
) -> KGContext:
    """Convert a LightRAG ``aquery_data`` response into a :class:`KGContext`."""
    if not isinstance(result, dict) or result.get("status") != "success":
        return KGContext()
    data = result.get("data") or {}
    pages = chunk_pages or {}

    entities = [
        KGEntity(
            name=str(item.get("entity_name", "")),
            type=str(item.get("entity_type", "") or ""),
            description=str(item.get("description", "") or ""),
            file_path=_split_file_paths(item.get("file_path")),
        )
        for item in data.get("entities") or []
        if item.get("entity_name")
    ]
    relations = [
        KGRelation(
            source=str(item.get("src_id", "")),
            target=str(item.get("tgt_id", "")),
            description=str(item.get("description", "") or ""),
            keywords=str(item.get("keywords", "") or ""),
            weight=float(item.get("weight", 1.0) or 1.0),
            file_path=_split_file_paths(item.get("file_path")),
        )
        for item in data.get("relationships") or []
        if item.get("src_id") and item.get("tgt_id")
    ]
    chunks: list[KGChunk] = []
    for item in data.get("chunks") or []:
        content = str(item.get("content", "") or "")
        if not content.strip():
            continue
        chunk_id = str(item.get("chunk_id", "") or "")
        page_info = pages.get(chunk_id, {})
        chunks.append(
            KGChunk(
                chunk_id=chunk_id,
                content=content,
                file_path=str(item.get("file_path", "") or ""),
                page=page_info.get("start_page"),
                end_page=page_info.get("end_page"),
            )
        )
    keywords_raw = (result.get("metadata") or {}).get("keywords") or {}
    keywords = {
        "high_level": [str(k) for k in keywords_raw.get("high_level") or []],
        "low_level": [str(k) for k in keywords_raw.get("low_level") or []],
    }
    return KGContext(entities=entities, relations=relations, chunks=chunks, keywords=keywords)


class KGRetriever:
    """Retrieve graph + chunk context for a (standalone) question."""

    def __init__(
        self,
        backend: KGQueryBackend,
        *,
        mode: QueryMode = "mix",
        chunk_top_k: int = 10,
    ) -> None:
        self.backend = backend
        self.mode = mode
        self.chunk_top_k = chunk_top_k

    def retrieve(self, query: str) -> KGContext:
        result = self.backend.query_data(query, mode=self.mode, chunk_top_k=self.chunk_top_k)
        return parse_query_result(result, self.backend.chunk_pages)
