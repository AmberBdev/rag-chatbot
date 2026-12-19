"""LightRAG result parsing, context formatting and citations."""

from __future__ import annotations

from conftest import FakeKGBackend, sample_query_result

from rag.citations import extract_citations, format_citations_text, make_snippet
from rag.context import format_context
from rag.kg.models import KGChunk, KGContext
from rag.kg.retriever import KGRetriever, parse_query_result


def test_parse_query_result_maps_entities_relations_chunks_and_pages() -> None:
    backend = FakeKGBackend()
    ctx = parse_query_result(sample_query_result(), backend.chunk_pages)

    assert [e.name for e in ctx.entities] == ["Vancomycin", "MRSA"]
    assert ctx.entities[0].file_path == "Dược thư.md"  # first of <SEP>-joined paths
    assert ctx.relations[0].source == "Vancomycin"
    assert ctx.relations[0].weight == 2.0
    # Blank chunk dropped; pages come from the chunk_pages mapping.
    assert [c.chunk_id for c in ctx.chunks] == ["chunk-1", "chunk-2"]
    assert (ctx.chunks[1].page, ctx.chunks[1].end_page) == (12, 13)
    assert ctx.keywords["low_level"] == ["vancomycin"]
    assert not ctx.is_empty


def test_parse_failure_or_garbage_is_empty() -> None:
    assert parse_query_result({"status": "failure", "message": "x", "data": {}}).is_empty
    assert parse_query_result({}).is_empty
    assert parse_query_result("nope").is_empty  # type: ignore[arg-type]


def test_retriever_forwards_mode_and_top_k() -> None:
    backend = FakeKGBackend()
    retriever = KGRetriever(backend, mode="local", chunk_top_k=7)
    ctx = retriever.retrieve("vancomycin?")
    assert backend.calls == [("vancomycin?", "local", 7)]
    assert len(ctx.chunks) == 2


def test_format_context_has_three_sections_with_page_labels() -> None:
    ctx = parse_query_result(sample_query_result(), FakeKGBackend().chunk_pages)
    text = format_context(ctx)
    assert "### Thực thể liên quan" in text
    assert "- Vancomycin (drug): Kháng sinh glycopeptid.; Dùng cho MRSA." in text
    assert "- Vancomycin → MRSA: Vancomycin điều trị nhiễm MRSA. [điều trị]" in text
    assert "[1] [Dược thư.md, trang 12]" in text
    assert "[2] [Dược thư.md, trang 12–13]" in text
    assert format_context(KGContext()).startswith("(Không tìm thấy")


def test_citations_dedupe_and_strip_page_headings() -> None:
    chunks = [
        KGChunk("a", "## Trang 3\n\nNội dung A", "x.md", 3, 3),
        KGChunk("b", "Nội dung B", "x.md", 3, 3),
        KGChunk("c", "Nội dung C", "y.md", None, None),
    ]
    citations = extract_citations(chunks)
    assert [(c.rel_path, c.page) for c in citations] == [("x.md", 3), ("y.md", None)]
    assert citations[0].snippet == "Nội dung A"
    assert citations[0].page_label == "trang 3"
    assert citations[1].page_label == ""
    text = format_citations_text(citations)
    assert "[x.md – trang 3]" in text and "[y.md]" in text
    assert make_snippet("a " * 300, max_chars=20).endswith("…")
