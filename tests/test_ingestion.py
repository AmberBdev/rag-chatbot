"""Tests for Phase 2 (Ingestion) and Phase 3 (Hybrid Retrieval)."""

from __future__ import annotations

import time
from pathlib import Path

import pymupdf
import pytest
from langchain_core.embeddings import FakeEmbeddings

from rag.config import Settings
from rag.ingestion import (
    clean_page_text,
    discover_documents,
    ingest_documents,
    ingest_pdfs,
    load_markdown_documents,
    load_pdf_documents,
)
from rag.qdrant_store import (
    VectorStoreNotReadyError,
    get_store_stats,
    open_qdrant_store,
)
from rag.retriever import build_retriever, tokenize_for_bm25


def _make_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()


def test_clean_page_text_vietnamese_nfc_and_hyphen_rejoin() -> None:
    # NFD decomposed Vietnamese + hyphenated break + control chars
    raw = "He\u0323 tho\u0302\u0301ng bao\u0309 ma\u0323\u0302t\x00\n\nQuantum-\nSecurity   2026\nline two."
    cleaned = clean_page_text(raw)
    assert "\x00" not in cleaned
    assert "QuantumSecurity 2026 line two." in cleaned
    # NFC normalized
    import unicodedata

    assert unicodedata.is_normalized("NFC", cleaned)


def test_tokenize_for_bm25_vietnamese_accent_recall() -> None:
    tokens = tokenize_for_bm25("Bảo mật lượng tử QKD-2026")
    assert "bảo" in tokens
    assert "bao" in tokens
    assert "lượng" in tokens
    assert "luong" in tokens
    assert "qkd" in tokens
    assert "2026" in tokens


def test_ingestion_incremental_idempotent_and_corrupt_handling(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    vs_dir = tmp_path / "vs"

    _make_pdf(
        pdf_dir / "topic_a" / "doc1.pdf",
        [
            "Header Repeat\nPage 1 discusses Kyber lattice cryptography and code KYB-404.\nFooter Repeat",
            "Header Repeat\nPage 2 discusses Shor algorithm and quantum decryption risk.\nFooter Repeat",
            "Header Repeat\nPage 3 discusses Harvest Now Decrypt Later threat model.\nFooter Repeat",
        ],
    )
    _make_pdf(
        pdf_dir / "topic_b" / "doc2.pdf",
        [
            "Web Application Firewall (WAF) parsing discrepancies allow WAFFLED bypass.",
            "AdvSQLi uses reinforcement learning to generate adversarial SQL injection payloads.",
        ],
    )
    _make_pdf(
        pdf_dir / "topic_c" / "doc3.pdf",
        [
            "Cyber deception uses honeypots and network tarpits to slow down Internet worms.",
        ],
    )
    # Corrupted PDF should be skipped cleanly without crashing.
    corrupt_path = pdf_dir / "topic_c" / "corrupt.pdf"
    corrupt_path.write_bytes(b"not-a-valid-pdf-header")

    settings = Settings(
        _env_file=None,
        pdf_dir=pdf_dir,
        state_dir=vs_dir / "state",
        qdrant_path=vs_dir / "qdrant",
        chunk_size=400,
        chunk_overlap=50,
    )
    fake_emb = FakeEmbeddings(size=32)

    # First run: indexes 3 valid PDFs, skips 1 corrupt PDF.
    stats1 = ingest_pdfs(settings, embeddings=fake_emb)
    assert stats1.total_files == 4
    assert stats1.indexed_files == 3
    assert stats1.skipped_files == 0
    assert len(stats1.failed_files) == 1
    assert stats1.total_pages == 6
    assert stats1.total_chunks >= 6

    # Verify repeated headers/footers were stripped from doc1.pdf.
    docs, _, _ = load_pdf_documents(pdf_dir / "topic_a" / "doc1.pdf", pdf_dir)
    assert len(docs) == 3
    assert all("Header Repeat" not in d.page_content for d in docs)
    assert all("Footer Repeat" not in d.page_content for d in docs)
    assert docs[0].metadata["source"] == "doc1.pdf"
    assert docs[0].metadata["page"] == 1
    assert docs[0].metadata["topic"] == "topic_a"

    # Second run: idempotent (0 newly indexed, 3 skipped).
    stats2 = ingest_pdfs(settings, embeddings=fake_emb)
    assert stats2.indexed_files == 0
    assert stats2.skipped_files == 3

    # Delete doc3.pdf -> vectors removed on next ingest.
    (pdf_dir / "topic_c" / "doc3.pdf").unlink()
    stats3 = ingest_pdfs(settings, embeddings=fake_emb)
    assert stats3.removed_files == 1
    store_stats = get_store_stats(settings)
    assert store_stats["file_count"] == 2


def test_hybrid_retriever_exact_keyword_and_filter_and_speed(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    vs_dir = tmp_path / "vs"

    _make_pdf(
        pdf_dir / "waf" / "waffled.pdf",
        [
            "WAFFLED exploits HTTP parsing discrepancies in Web Application Firewalls. Code: WAF-9001.",
        ],
    )
    _make_pdf(
        pdf_dir / "quantum" / "kyber.pdf",
        [
            "CRYSTALS-Kyber is a post-quantum lattice-based key encapsulation mechanism. Code: PQC-777.",
        ],
    )

    settings = Settings(
        _env_file=None,
        pdf_dir=pdf_dir,
        state_dir=vs_dir / "state",
        qdrant_path=vs_dir / "qdrant",
        top_k=3,
        min_relevance_score=0.0,
    )
    fake_emb = FakeEmbeddings(size=32)
    ingest_pdfs(settings, embeddings=fake_emb)

    # Keyword mode finds exact code WAF-9001.
    kw_retriever = build_retriever(settings, embeddings=fake_emb, retrieval_mode="keyword")
    t0 = time.perf_counter()
    kw_docs = kw_retriever.invoke("WAF-9001 parsing discrepancies")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert len(kw_docs) >= 1
    assert kw_docs[0].metadata["source"] == "waffled.pdf"
    assert kw_docs[0].metadata["page"] == 1

    # Hybrid mode finds exact code PQC-777 and stays under 1s.
    hybrid_retriever = build_retriever(settings, embeddings=fake_emb, retrieval_mode="hybrid")
    t0 = time.perf_counter()
    hybrid_docs = hybrid_retriever.invoke("PQC-777 CRYSTALS-Kyber")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert any(d.metadata["source"] == "kyber.pdf" for d in hybrid_docs)

    # Source filter restricts results to waf topic.
    filtered = build_retriever(
        settings, embeddings=fake_emb, retrieval_mode="hybrid", source_filter="waf"
    )
    filtered_docs = filtered.invoke("Kyber WAF")
    assert all(d.metadata["topic"] == "waf" for d in filtered_docs)


def test_markdown_ingestion_pages_headings_and_idempotency(tmp_path: Path) -> None:
    doc_dir = tmp_path / "docs"
    vs_dir = tmp_path / "vs_md"
    doc_dir.mkdir(parents=True)
    (doc_dir / "khangsinh.md").write_text(
        "# Hướng dẫn kháng sinh\n"
        "## Trang 1\n"
        "Trang đầu nói về cơ chế kháng sinh và mã KS-101.\n"
        "## Trang 2\n"
        "Trang hai nói về viêm phổi cộng đồng và mã KS-202.\n",
        encoding="utf-8",
    )
    (doc_dir / "khong_co_trang.md").write_text(
        "# Tài liệu không đánh số trang\n"
        "## Phần chẩn đoán\n"
        "Đoạn chẩn đoán nhiễm trùng đường tiểu mã KS-303.\n",
        encoding="utf-8",
    )

    # Loader: page comes from "## Trang <n>", otherwise sequential.
    docs, _, _ = load_markdown_documents(doc_dir / "khangsinh.md", doc_dir)
    pages = {d.metadata["page"] for d in docs}
    assert 1 in pages and 2 in pages
    page2 = next(d for d in docs if d.metadata["page"] == 2)
    assert page2.metadata["source"] == "khangsinh.md"
    assert page2.metadata["format"] == "md"
    assert "KS-202" in page2.page_content

    assert {p.suffix for p in discover_documents(doc_dir)} == {".md"}

    settings = Settings(
        _env_file=None,
        pdf_dir=doc_dir,
        state_dir=vs_dir / "state",
        qdrant_path=vs_dir / "qdrant",
        chunk_size=400,
        chunk_overlap=50,
    )
    fake_emb = FakeEmbeddings(size=32)

    stats1 = ingest_documents(settings, embeddings=fake_emb)
    assert stats1.total_files == 2
    assert stats1.indexed_files == 2
    assert len(stats1.failed_files) == 0

    # Second run is idempotent via the SHA-256 manifest.
    stats2 = ingest_documents(settings, embeddings=fake_emb)
    assert stats2.indexed_files == 0
    assert stats2.skipped_files == 2

    # Hybrid retrieval finds the exact code on the right markdown page.
    retriever = build_retriever(settings, embeddings=fake_emb, retrieval_mode="keyword")
    found = retriever.invoke("KS-202 viêm phổi")
    assert found
    assert found[0].metadata["source"] == "khangsinh.md"
    assert found[0].metadata["page"] == 2


def test_open_qdrant_store_must_exist_raises_helpful_error(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        state_dir=tmp_path / "empty_state",
        qdrant_path=tmp_path / "empty_qdrant",
    )
    with pytest.raises(VectorStoreNotReadyError, match="ingest"):
        open_qdrant_store(settings, embeddings=FakeEmbeddings(size=16), must_exist=True)
