"""Page numbers for knowledge-graph chunks.

The corpus is OCR Markdown where each source page starts with a level-2 heading
``## Trang <n>`` (Vietnamese documents) or ``## Page <n>`` (English documents).
LightRAG chunks carry no page metadata, but every chunk is a verbatim substring
of its parent document, so its character offset tells which page heading
precedes it. Other ``##`` headings (often OCR noise in the middle of a page)
never start a new page.

The result is cached in ``chunk_pages.json`` next to the LightRAG storage and
rebuilt automatically when ``kv_store_text_chunks.json`` changes.
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("rag.kg.pages")

PAGE_HEADING_RE = re.compile(
    r"^##[ \t]+(?:Trang|Page)[ \t]+(\d+)[ \t]*$", re.IGNORECASE | re.MULTILINE
)

CHUNK_PAGES_FILE = "chunk_pages.json"
TEXT_CHUNKS_FILE = "kv_store_text_chunks.json"
FULL_DOCS_FILE = "kv_store_full_docs.json"
_CACHE_VERSION = 1
# A chunk starts at most this far before the previous one ends (chunk overlap).
_OVERLAP_SEARCH_WINDOW = 4000


@dataclass(frozen=True)
class PageIndex:
    """Sorted page-heading offsets of one document."""

    offsets: list[int]
    pages: list[int]

    @classmethod
    def from_text(cls, text: str) -> PageIndex:
        offsets: list[int] = []
        pages: list[int] = []
        for match in PAGE_HEADING_RE.finditer(text):
            offsets.append(match.start())
            pages.append(int(match.group(1)))
        return cls(offsets, pages)

    def page_at(self, position: int) -> int | None:
        """Page containing character ``position`` (text before the first heading -> first page)."""
        if not self.pages:
            return None
        idx = bisect.bisect_right(self.offsets, position) - 1
        return self.pages[max(idx, 0)]


def split_pages(text: str) -> list[tuple[int, str]]:
    """Split a Markdown document into ``(page_number, raw_text)`` segments.

    Text before the first page heading (title, table of contents) is merged into
    the first page. Documents without page headings are returned as one page 1.
    """
    matches = list(PAGE_HEADING_RE.finditer(text))
    if not matches:
        return [(1, text)]
    segments: list[tuple[int, str]] = []
    for idx, match in enumerate(matches):
        start = 0 if idx == 0 else match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        segments.append((int(match.group(1)), text[start:end]))
    return segments


def compute_chunk_pages(
    full_docs: dict[str, dict[str, Any]],
    text_chunks: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, int]], int]:
    """Map every chunk id to ``{"start_page", "end_page"}``.

    Returns ``(mapping, unresolved_count)``. Chunks whose document has no page
    headings or whose text cannot be located are left out of the mapping.
    """
    indexes: dict[str, PageIndex] = {}
    cursors: dict[str, int] = {}
    mapping: dict[str, dict[str, int]] = {}
    unresolved = 0

    def _order(item: tuple[str, dict[str, Any]]) -> tuple[str, int]:
        chunk = item[1]
        return str(chunk.get("full_doc_id", "")), int(chunk.get("chunk_order_index", 0) or 0)

    for chunk_id, chunk in sorted(text_chunks.items(), key=_order):
        doc_id = str(chunk.get("full_doc_id", ""))
        content = str(chunk.get("content", ""))
        doc_text = str((full_docs.get(doc_id) or {}).get("content", ""))
        if not content or not doc_text:
            unresolved += 1
            continue
        if doc_id not in indexes:
            indexes[doc_id] = PageIndex.from_text(doc_text)
        index = indexes[doc_id]
        if not index.pages:
            unresolved += 1
            continue

        # Chunks are visited in document order: search near the previous chunk
        # first so repeated passages resolve to the right occurrence.
        hint = max(0, cursors.get(doc_id, 0) - _OVERLAP_SEARCH_WINDOW)
        start = doc_text.find(content, hint)
        if start < 0:
            start = doc_text.find(content)
        if start < 0:
            unresolved += 1
            continue
        cursors[doc_id] = start + len(content)
        start_page = index.page_at(start)
        end_page = index.page_at(start + len(content) - 1)
        if start_page is None or end_page is None:
            unresolved += 1
            continue
        mapping[chunk_id] = {"start_page": start_page, "end_page": end_page}
    return mapping, unresolved


def _source_signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def build_chunk_pages(working_dir: Path) -> dict[str, dict[str, int]]:
    """Compute the chunk -> page mapping from the storage files and cache it."""
    chunks_path = working_dir / TEXT_CHUNKS_FILE
    docs_path = working_dir / FULL_DOCS_FILE
    full_docs = json.loads(docs_path.read_text(encoding="utf-8"))
    text_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    mapping, unresolved = compute_chunk_pages(full_docs, text_chunks)
    payload = {
        "version": _CACHE_VERSION,
        "source": _source_signature(chunks_path),
        "chunks": mapping,
    }
    target = working_dir / CHUNK_PAGES_FILE
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    logger.info(
        "Đã tính số trang cho %d/%d chunk (%d không xác định được) -> %s",
        len(mapping),
        len(text_chunks),
        unresolved,
        target,
    )
    return mapping


def load_chunk_pages(working_dir: Path, *, rebuild: bool = False) -> dict[str, dict[str, int]]:
    """Return the cached chunk -> page mapping, rebuilding it when stale."""
    chunks_path = working_dir / TEXT_CHUNKS_FILE
    if not chunks_path.exists():
        return {}
    target = working_dir / CHUNK_PAGES_FILE
    if not rebuild and target.exists():
        try:
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached.get("version") == _CACHE_VERSION and cached.get(
                "source"
            ) == _source_signature(chunks_path):
                return dict(cached.get("chunks") or {})
        except (OSError, ValueError) as exc:
            logger.warning("Không đọc được %s (%s); sẽ tính lại.", target, exc)
    return build_chunk_pages(working_dir)
