"""Data objects describing what the knowledge graph returned for one question."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath

# LightRAG joins multiple values (descriptions, source files) with this marker.
GRAPH_FIELD_SEP = "<SEP>"


def clean_graph_text(text: str) -> str:
    """Join LightRAG multi-value fields with ``; `` and collapse whitespace."""
    return " ".join(text.replace(GRAPH_FIELD_SEP, "; ").split())


def shorten_graph_text(text: str, limit: int) -> str:
    """:func:`clean_graph_text`, cut to at most ``limit`` characters with an ellipsis."""
    compact = clean_graph_text(text)
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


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
