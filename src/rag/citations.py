"""Citation extraction and context formatting helpers."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class Citation:
    """Single deduplicated document source reference."""

    source: str
    rel_path: str
    page: int
    snippet: str


def _make_snippet(text: str, max_chars: int = 200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def extract_citations(docs: list[Document], max_snippet_chars: int = 200) -> list[Citation]:
    """Deduplicate retrieved documents into ordered Citations by (rel_path, page)."""
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        rel_path = str(doc.metadata.get("rel_path", source))
        page = int(doc.metadata.get("page", 1))
        key = (rel_path, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                source=source,
                rel_path=rel_path,
                page=page,
                snippet=_make_snippet(doc.page_content, max_chars=max_snippet_chars),
            )
        )
    return citations


def format_context(docs: list[Document]) -> str:
    """Format retrieved chunks with [source, trang X] labels for the LLM prompt."""
    if not docs:
        return "(Không tìm thấy đoạn tài liệu nào phù hợp.)"
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{idx}] [{source}, trang {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def format_citations_markdown(citations: list[Citation]) -> str:
    """Render citations as a clean Markdown bullet list."""
    if not citations:
        return ""
    lines = ["**Nguồn trích dẫn:**"]
    for c in citations:
        lines.append(f"- `[{c.source} – trang {c.page}]` — _{c.snippet}_")
    return "\n".join(lines)


def format_citations_text(citations: list[Citation]) -> str:
    """Render citations as plain text for CLI output."""
    if not citations:
        return ""
    lines = ["Nguồn trích dẫn:"]
    for c in citations:
        lines.append(f"  - [{c.source} – trang {c.page}]: {c.snippet}")
    return "\n".join(lines)
