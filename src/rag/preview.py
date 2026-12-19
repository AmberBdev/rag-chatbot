"""Citation preview: render the cited page(s) of a source Markdown file as HTML
with the cited chunk highlighted.

Knowledge-graph chunks are verbatim substrings of the source Markdown, so the
exact chunk text (looked up by ``chunk_id``) usually matches in full; the
citation snippet is only a fallback.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag.kg.pages import split_pages
from rag.markdown import place_highlight, render_markdown

SUPPORTED_SUFFIXES = frozenset({".md"})
# Highlight search: full needle first, then shorter word prefixes (snippets are truncated).
_PREFIX_WORD_COUNTS = (60, 30, 12)

ChunkLookup = Callable[[str], str | None]


def find_highlight_span(text: str, needle: str) -> tuple[int, int] | None:
    """Find ``needle`` in ``text`` ignoring whitespace differences."""
    words = needle.split()
    if not words:
        return None
    for count in dict.fromkeys([len(words), *_PREFIX_WORD_COUNTS]):
        if count > len(words):
            continue
        pattern = r"\s+".join(re.escape(word) for word in words[:count])
        match = re.search(pattern, text)
        if match:
            return match.span()
    return None


def resolve_document(docs_dir: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` inside ``docs_dir``; reject traversal and unsupported files."""
    base = docs_dir.resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Đường dẫn tài liệu không hợp lệ.")
    if target.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Định dạng tài liệu chưa hỗ trợ xem trước: {target.suffix}")
    if not target.is_file():
        raise FileNotFoundError(f"Không tìm thấy tài liệu: {rel_path}")
    return target


def _page_window(
    segments: list[tuple[int, str]], page: int, end_page: int | None
) -> tuple[int, int, str] | None:
    """Join the raw text of pages ``page..end_page`` (in document order)."""
    last = end_page if end_page is not None and end_page >= page else page
    selected = [(num, text) for num, text in segments if page <= num <= last]
    if not selected:
        return None
    return selected[0][0], selected[-1][0], "".join(text for _, text in selected)


def build_preview(
    docs_dir: Path,
    rel_path: str,
    page: int | None = None,
    *,
    end_page: int | None = None,
    chunk_id: str | None = None,
    snippet: str | None = None,
    chunk_lookup: ChunkLookup | None = None,
) -> dict[str, Any]:
    """Build highlighted preview HTML for the cited page range of one document.

    Raises ``ValueError`` for invalid paths/types and ``FileNotFoundError`` when
    the document does not exist.
    """
    target = resolve_document(docs_dir, rel_path)
    raw = target.read_text(encoding="utf-8", errors="replace")
    segments = split_pages(raw)

    cited_text = chunk_lookup(chunk_id) if chunk_lookup and chunk_id else None
    if not cited_text and snippet and snippet.strip():
        cited_text = snippet.strip().rstrip("…").strip()

    start_page = page if page is not None else segments[0][0]
    window = _page_window(segments, start_page, end_page)
    candidates: list[tuple[int, int, str]] = [window] if window else []
    # Fallback: any single page that contains the cited text.
    candidates += [(num, num, text) for num, text in segments if not window or num != window[0]]

    shown = candidates[0] if candidates else (start_page, start_page, "")
    span: tuple[int, int] | None = None
    if cited_text:
        for candidate in candidates:
            span = find_highlight_span(candidate[2], cited_text)
            if span:
                shown = candidate
                break

    first, last, text = shown
    marked = place_highlight(text, *span) if span else text
    return {
        "source": target.name,
        "rel_path": str(target.relative_to(docs_dir.resolve())),
        "page": first,
        "end_page": last if last != first else None,
        "format": "md",
        "html": render_markdown(marked),
        "highlighted": span is not None,
    }
