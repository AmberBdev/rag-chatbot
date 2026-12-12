"""Tests for semantic chunking (topic-shift breaks, caps, strategy dispatch)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.chunking import semantic_split_documents, split_into_sentences
from rag.config import Settings
from rag.ingestion import split_documents


class TopicEmbeddings(Embeddings):
    """Deterministic stub: cat sentences vs stock sentences are orthogonal."""

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        if "cat" in lowered or "mèo" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        if "stock" in lowered or "chứng khoán" in lowered or "bond" in lowered:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.7, 0.7, 0.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _doc(text: str) -> Document:
    return Document(
        page_content=text,
        metadata={"source": "a.md", "rel_path": "a.md", "topic": "root", "page": 3},
    )


def test_split_into_sentences() -> None:
    text = "Câu một ở đây. Câu hai ở đây!\n\nĐoạn mới hoàn toàn?"
    assert split_into_sentences(text) == [
        "Câu một ở đây.",
        "Câu hai ở đây!",
        "Đoạn mới hoàn toàn?",
    ]


def test_semantic_breaks_on_topic_shift() -> None:
    text = (
        "Cats sleep all day. Cats love warm sunny places. Cats chase small mice at night. "
        "Stocks fell sharply today. Bonds rose after the auction. Investors watched the stock market."
    )
    chunks = semantic_split_documents(
        [_doc(text)], TopicEmbeddings(), max_chunk_chars=1000,
        break_percentile=10.0, min_chunk_chars=0,
    )
    assert len(chunks) == 2
    assert "Cats chase" in chunks[0].page_content and "Stocks" not in chunks[0].page_content
    assert "Stocks fell" in chunks[1].page_content and "Cats" not in chunks[1].page_content
    assert all(c.metadata["page"] == 3 for c in chunks)


def test_semantic_respects_max_chunk_chars() -> None:
    text = " ".join(f"Sentence number {i} with some words here." for i in range(40))
    chunks = semantic_split_documents(
        [_doc(text)], TopicEmbeddings(), max_chunk_chars=120,
        break_percentile=10.0, min_chunk_chars=0,
    )
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 120 for c in chunks)


def test_semantic_chunking_requires_embeddings() -> None:
    with pytest.raises(ValueError, match="requires embeddings"):
        split_documents([_doc("One sentence. Two sentences.")], chunking_strategy="semantic")


def test_recursive_split_still_works_without_embeddings() -> None:
    chunks = split_documents([_doc("Alpha beta gamma. " * 20)], chunk_size=50, chunk_overlap=5)
    assert chunks
    assert chunks[0].metadata["chunk_id"] == "a.md#p3_c0"


def test_settings_default_chunking_is_semantic() -> None:
    settings = Settings(_env_file=None)
    assert settings.chunking_strategy == "semantic"
    assert settings.semantic_break_percentile == 10.0


def test_semantic_split_documents_assigns_chunk_ids_via_split_documents() -> None:
    chunks = split_documents(
        [_doc("Cats sleep. Cats rest. Stocks trade. Bonds hold.")],
        embeddings=TopicEmbeddings(),
        chunking_strategy="semantic",
        semantic_min_chunk_chars=0,
    )
    assert [c.metadata["chunk_id"] for c in chunks] == [f"a.md#p3_c{i}" for i in range(len(chunks))]
    assert len(chunks) >= 2
