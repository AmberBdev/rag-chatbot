"""Semantic chunking: split documents at sentence boundaries by embedding similarity.

Sentences are embedded with the configured embeddings model, cosine
similarity is computed between consecutive sentences, and a new chunk starts
at the weakest transitions (the lowest ``break_percentile`` of similarities
within the document), when the hard ``max_chunk_chars`` cap would be exceeded,
or via a character hard-split for a single over-long sentence. Chunks shorter
than ``min_chunk_chars`` are merged into the following chunk. Splitting never
crosses a Document boundary, so page metadata (used for citations) is exact.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("rag.chunking")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
# Embedding window: sentences from consecutive documents are embedded together
# in ``batch_size`` requests, then released — bounded memory on large files.
_WINDOW_SENTENCES = 2048


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation or paragraph breaks."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Percentile with linear interpolation (``percentile`` in [0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _hard_split(text: str, max_chunk_chars: int) -> list[str]:
    """Split an over-long text/sentence by characters at the hard cap."""
    if len(text) <= max_chunk_chars:
        return [text]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_chars,
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    return [part for part in splitter.split_text(text) if part.strip()]


def _group_sentences(
    sentences: list[str],
    vectors: list[Sequence[float]],
    *,
    max_chunk_chars: int,
    break_percentile: float,
    min_chunk_chars: int,
) -> list[str]:
    """Group one document's sentences into semantic chunks."""
    if not sentences:
        return []
    if len(sentences) == 1:
        return _hard_split(sentences[0], max_chunk_chars)

    similarities = [
        _cosine_similarity(vectors[i], vectors[i + 1]) for i in range(len(sentences) - 1)
    ]
    threshold = _percentile(similarities, break_percentile)

    groups: list[list[str]] = [[sentences[0]]]
    current_len = len(sentences[0])
    for idx, sentence in enumerate(sentences[1:], start=1):
        would_exceed = current_len + 1 + len(sentence) > max_chunk_chars
        is_weak_link = similarities[idx - 1] <= threshold
        if would_exceed or is_weak_link:
            groups.append([sentence])
            current_len = len(sentence)
        else:
            groups[-1].append(sentence)
            current_len += 1 + len(sentence)

    chunks: list[str] = []
    for group in groups:
        chunks.extend(_hard_split(" ".join(group), max_chunk_chars))

    if min_chunk_chars > 0 and len(chunks) > 1:
        merged: list[str] = []
        for chunk in chunks:
            if merged and len(merged[-1]) < min_chunk_chars:
                merged[-1] = f"{merged[-1]} {chunk}"
            else:
                merged.append(chunk)
        if len(merged) > 1 and len(merged[-1]) < min_chunk_chars:
            merged[-2] = f"{merged[-2]} {merged[-1]}"
            merged.pop()
        chunks = merged
    return chunks


def semantic_split_documents(
    docs: list[Document],
    embeddings: Embeddings,
    *,
    max_chunk_chars: int = 1000,
    break_percentile: float = 10.0,
    min_chunk_chars: int = 200,
    batch_size: int = 64,
    workers: int = 4,
) -> list[Document]:
    """Split Documents into semantic chunks (metadata copied, no chunk_id yet).

    Sentences are embedded in batches across consecutive documents (bounded
    window) so large files do not hold all vectors in memory at once.
    """
    chunks: list[Document] = []
    window: list[tuple[Document, list[str]]] = []
    window_count = 0

    def _flush() -> None:
        if not window:
            return
        flat = [sentence for _, sentences in window for sentence in sentences]
        batches = [flat[start : start + batch_size] for start in range(0, len(flat), batch_size)]
        vectors: list[Sequence[float]] = []
        if workers > 1 and len(batches) > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for batch_vectors in executor.map(embeddings.embed_documents, batches):
                    vectors.extend(batch_vectors)
        else:
            for batch in batches:
                vectors.extend(embeddings.embed_documents(batch))
        if len(vectors) != len(flat):
            raise ValueError(
                f"Embeddings returned {len(vectors)} vectors for {len(flat)} sentences."
            )
        offset = 0
        for doc, sentences in window:
            doc_vectors = vectors[offset : offset + len(sentences)]
            offset += len(sentences)
            for text in _group_sentences(
                sentences,
                doc_vectors,
                max_chunk_chars=max_chunk_chars,
                break_percentile=break_percentile,
                min_chunk_chars=min_chunk_chars,
            ):
                chunks.append(Document(page_content=text, metadata=dict(doc.metadata)))
        window.clear()

    for doc in docs:
        sentences = split_into_sentences(doc.page_content)
        if not sentences:
            continue
        window.append((doc, sentences))
        window_count += len(sentences)
        if window_count >= _WINDOW_SENTENCES:
            _flush()
            window_count = 0
    _flush()
    logger.debug("Semantic chunking: %d documents -> %d chunks", len(docs), len(chunks))
    return chunks
