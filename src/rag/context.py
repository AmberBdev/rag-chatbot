"""Format knowledge-graph retrieval results as the LLM prompt context."""

from __future__ import annotations

from rag.citations import format_page_label
from rag.kg.retriever import KGContext

_SEP = "<SEP>"
_EMPTY_CONTEXT = "(Không tìm thấy đoạn tài liệu nào phù hợp.)"


def _clean(text: str) -> str:
    """Collapse LightRAG multi-value separators and whitespace."""
    return " ".join(text.replace(_SEP, "; ").split())


def format_context(ctx: KGContext) -> str:
    """Render entities, relations and numbered source chunks for the QA prompt.

    Source chunks are numbered ``[n]`` and labelled with file and page so the
    model can ground statements; entities and relations are graph summaries
    that connect facts across documents.
    """
    if ctx.is_empty:
        return _EMPTY_CONTEXT

    sections: list[str] = []
    if ctx.entities:
        lines = []
        for entity in ctx.entities:
            kind = f" ({entity.type})" if entity.type else ""
            lines.append(f"- {entity.name}{kind}: {_clean(entity.description)}")
        sections.append("### Thực thể liên quan (đồ thị tri thức)\n" + "\n".join(lines))

    if ctx.relations:
        lines = []
        for relation in ctx.relations:
            keywords = f" [{_clean(relation.keywords)}]" if relation.keywords else ""
            lines.append(
                f"- {relation.source} → {relation.target}: {_clean(relation.description)}{keywords}"
            )
        sections.append("### Quan hệ giữa các thực thể\n" + "\n".join(lines))

    blocks = []
    for idx, chunk in enumerate(ctx.chunks, start=1):
        page = format_page_label(chunk.page, chunk.end_page)
        label = f"{chunk.source}, {page}" if page else chunk.source
        blocks.append(f"[{idx}] [{label}]\n{chunk.content.strip()}")
    sections.append("### Đoạn tài liệu gốc\n" + "\n\n---\n\n".join(blocks))
    return "\n\n".join(sections)
