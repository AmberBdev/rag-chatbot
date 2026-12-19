"""Citation extraction and formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.kg.retriever import KGChunk

_PAGE_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+(?:Trang|Page)\s+\d+\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    """Single deduplicated document source reference."""

    source: str
    rel_path: str
    page: int | None
    snippet: str
    chunk_id: str = ""
    end_page: int | None = None

    @property
    def page_label(self) -> str:
        """Human-readable page range, e.g. ``trang 12`` or ``trang 12–13``."""
        return format_page_label(self.page, self.end_page)


def format_page_label(page: int | None, end_page: int | None = None) -> str:
    """Return ``trang N``, ``trang N–M`` or an empty string when unknown."""
    if page is None:
        return ""
    if end_page is not None and end_page != page:
        return f"trang {page}–{end_page}"
    return f"trang {page}"


def make_snippet(text: str, max_chars: int = 200) -> str:
    """Compact one-line excerpt without page-heading lines."""
    lines = [line for line in text.splitlines() if not _PAGE_HEADING_LINE_RE.match(line)]
    compact = " ".join(" ".join(lines).split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def extract_citations(chunks: list[KGChunk], max_snippet_chars: int = 200) -> list[Citation]:
    """Deduplicate retrieved chunks into ordered citations by (file, page range)."""
    seen: set[tuple[str, int | None, int | None]] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        key = (chunk.file_path, chunk.page, chunk.end_page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                source=chunk.source,
                rel_path=chunk.file_path,
                page=chunk.page,
                end_page=chunk.end_page,
                snippet=make_snippet(chunk.content, max_chars=max_snippet_chars),
                chunk_id=chunk.chunk_id,
            )
        )
    return citations


def format_citations_text(citations: list[Citation]) -> str:
    """Render citations as plain text for CLI output."""
    if not citations:
        return ""
    lines = ["Nguồn trích dẫn:"]
    for citation in citations:
        label = f" – {citation.page_label}" if citation.page_label else ""
        lines.append(f"  - [{citation.source}{label}]: {citation.snippet}")
    return "\n".join(lines)
