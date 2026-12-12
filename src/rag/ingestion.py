"""Ingestion pipeline: recursive PDF/Markdown load -> clean -> semantic/recursive split -> batch embed -> Qdrant + BM25."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tenacity import retry, stop_after_attempt, wait_exponential

from rag.chunking import semantic_split_documents
from rag.config import Settings
from rag.providers import embedding_id, get_embeddings
from rag.qdrant_store import (
    get_bm25_path,
    load_manifest,
    open_qdrant_store,
    reset_collection,
    save_manifest,
)
from rag.utils import normalize_nfc, sha256_file

logger = logging.getLogger("rag.ingestion")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\xad\ufffd]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")

# Markdown corpus produced by the OCR pipeline: pages are marked with
# level-2 "## Trang <n>" headings, sections use deeper headings (### ...).
_MD_PAGE_HEADING_RE = re.compile(r"^##\s+Trang\s+(\d+)\s*$", re.IGNORECASE)
_MD_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_MD_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
SUPPORTED_SUFFIXES = frozenset({".pdf", ".md"})


@dataclass
class IngestionStats:
    """Summary metrics returned after running the ingestion pipeline."""

    collection_id: str
    total_files: int = 0
    indexed_files: int = 0
    skipped_files: int = 0
    removed_files: int = 0
    failed_files: list[str] = field(default_factory=list)
    total_pages: int = 0
    scanned_pages: int = 0
    total_chunks: int = 0
    elapsed_seconds: float = 0.0


def clean_page_text(text: str) -> str:
    """Clean extracted PDF page text while preserving Vietnamese diacritics and paragraphs."""
    if not text:
        return ""

    text = normalize_nfc(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    # Rejoin words split across lines with hyphens.
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    # Merge mid-sentence line breaks while keeping blank-line paragraph breaks.
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned_paragraphs: list[str] = []
    for para in paragraphs:
        lines = [line.strip() for line in para.split("\n") if line.strip()]
        if not lines:
            continue
        merged = " ".join(lines)
        merged = _MULTI_SPACE_RE.sub(" ", merged).strip()
        if merged:
            cleaned_paragraphs.append(merged)

    result = "\n\n".join(cleaned_paragraphs)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result)
    return result.strip()


def _strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    """Remove identical header/footer lines repeated across >= 60% of pages."""
    if len(pages) < 3:
        return pages

    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for page in pages:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        split_pages.append(lines)
        if lines:
            first_lines[lines[0]] += 1
            last_lines[lines[-1]] += 1

    threshold = max(3, int(len(pages) * 0.6))
    repeated_headers = {
        line for line, count in first_lines.items() if count >= threshold and len(line) <= 120
    }
    repeated_footers = {
        line for line, count in last_lines.items() if count >= threshold and len(line) <= 120
    }

    if not repeated_headers and not repeated_footers:
        return pages

    cleaned: list[str] = []
    for lines in split_pages:
        if lines and lines[0] in repeated_headers:
            lines = lines[1:]
        if lines and lines[-1] in repeated_footers:
            lines = lines[:-1]
        cleaned.append("\n".join(lines))
    return cleaned


def load_pdf_documents(
    pdf_path: Path,
    base_dir: Path,
    *,
    min_chars_per_page: int = 20,
) -> tuple[list[Document], int, int]:
    """Load a single PDF into per-page Documents.

    Returns:
        (documents, page_count, scanned_page_count)
    """
    rel_path = str(pdf_path.relative_to(base_dir)) if pdf_path.is_relative_to(base_dir) else pdf_path.name
    topic = pdf_path.relative_to(base_dir).parts[0] if (
        pdf_path.is_relative_to(base_dir) and len(pdf_path.relative_to(base_dir).parts) > 1
    ) else "root"

    raw_pages: list[str] = []
    scanned_pages = 0

    with pymupdf.open(pdf_path) as doc:
        if doc.is_encrypted:
            raise ValueError(f"PDF có mật khẩu bảo vệ: {rel_path}")

        page_count = len(doc)
        for idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            if len(text.strip()) < min_chars_per_page:
                scanned_pages += 1
                logger.warning(
                    "Trang %d/%d của '%s' gần như không có text (có thể là trang scan/ảnh).",
                    idx + 1,
                    page_count,
                    rel_path,
                )
            raw_pages.append(text)

    stripped_pages = _strip_repeated_headers_footers(raw_pages)
    documents: list[Document] = []
    for page_num, page_text in enumerate(stripped_pages, start=1):
        cleaned = clean_page_text(page_text)
        if not cleaned:
            continue
        documents.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source": pdf_path.name,
                    "rel_path": rel_path,
                    "topic": topic,
                    "page": page_num,
                    "format": "pdf",
                    "heading": "",
                },
            )
        )

    return documents, len(raw_pages), scanned_pages


def load_markdown_documents(
    md_path: Path,
    base_dir: Path,
) -> tuple[list[Document], int, int]:
    """Load a Markdown file (OCR output) into per-page Documents.

    Segmentation follows level-2 headings: a ``## Trang <n>`` heading sets the
    ``page`` metadata used for citations (matching the source PDF page); any other
    ``##`` section gets a sequential page number. Deeper headings stay in the body
    as retrieval context. Returns ``(documents, segment_count, 0)``.
    """
    rel_path = str(md_path.relative_to(base_dir)) if md_path.is_relative_to(base_dir) else md_path.name
    topic = md_path.relative_to(base_dir).parts[0] if (
        md_path.is_relative_to(base_dir) and len(md_path.relative_to(base_dir).parts) > 1
    ) else "root"

    text = normalize_nfc(md_path.read_text(encoding="utf-8", errors="replace"))

    # Split into segments at level-2 headings, keeping the heading with its body.
    raw_segments: list[tuple[str, list[str]]] = []  # (heading_text, body_lines)
    heading = ""
    lines: list[str] = []
    for line in text.splitlines():
        if _MD_H2_RE.match(line):
            raw_segments.append((heading, lines))
            heading = _MD_H2_RE.match(line).group(1)  # type: ignore[union-attr]
            lines = []
        else:
            lines.append(line)
    raw_segments.append((heading, lines))

    documents: list[Document] = []
    seq_page = 0
    for seg_heading, seg_lines in raw_segments:
        page_match = _MD_PAGE_HEADING_RE.match(f"## {seg_heading}")
        if page_match:
            page_num = int(page_match.group(1))
            heading_label = seg_heading
        else:
            seq_page += 1
            page_num = seq_page
            heading_label = seg_heading
        body = "\n".join(seg_lines).strip()
        # Preamble (before the first ##) is usually just the "# Title" line + TOC;
        # keep it only when it carries real content beyond the title line.
        cleaned = clean_page_text(body)
        if not cleaned:
            continue
        if heading_label and not page_match and cleaned != heading_label:
            cleaned = f"{heading_label}\n{cleaned}"
        documents.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source": md_path.name,
                    "rel_path": rel_path,
                    "topic": topic,
                    "page": page_num,
                    "format": "md",
                    "heading": heading_label,
                },
            )
        )

    return documents, len(raw_segments), 0


def _assign_chunk_ids(chunks: list[Document]) -> list[Document]:
    """Assign deterministic ``{rel_path}#p{page}_c{idx}`` ids in document order."""
    per_page_counter: Counter[tuple[str, int]] = Counter()
    for chunk in chunks:
        rel_path = str(chunk.metadata.get("rel_path", chunk.metadata.get("source", "unknown")))
        page = int(chunk.metadata.get("page", 1))
        idx = per_page_counter[(rel_path, page)]
        per_page_counter[(rel_path, page)] += 1
        chunk.metadata["chunk_id"] = f"{rel_path}#p{page}_c{idx}"
    return chunks


def split_documents(
    docs: list[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embeddings: Embeddings | None = None,
    chunking_strategy: str = "recursive",
    semantic_break_percentile: float = 10.0,
    semantic_min_chunk_chars: int = 200,
    embedding_batch_size: int = 64,
    embedding_workers: int = 4,
) -> list[Document]:
    """Split page Documents into chunks with deterministic chunk_id metadata.

    ``chunking_strategy="semantic"`` (default in Settings) groups sentences by
    embedding similarity and requires ``embeddings``; ``chunk_size`` is then the
    hard cap. ``"recursive"`` keeps the fixed-size character splitter.
    """
    if chunking_strategy == "semantic":
        if embeddings is None:
            raise ValueError(
                "Semantic chunking requires embeddings; pass embeddings= (ingest does)."
            )
        chunks = semantic_split_documents(
            docs,
            embeddings,
            max_chunk_chars=chunk_size,
            break_percentile=semantic_break_percentile,
            min_chunk_chars=semantic_min_chunk_chars,
            batch_size=embedding_batch_size,
            workers=embedding_workers,
        )
    elif chunking_strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )
        chunks = splitter.split_documents(docs)
    else:
        raise ValueError(f"Unknown chunking_strategy: {chunking_strategy!r}")
    return _assign_chunk_ids(chunks)

def discover_documents(doc_dir: Path) -> list[Path]:
    """Recursively find all supported document files (PDF + Markdown) under doc_dir."""
    if not doc_dir.exists():
        return []
    return sorted(
        p for p in doc_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    )


def discover_pdfs(pdf_dir: Path) -> list[Path]:
    """Recursively find all PDF files under pdf_dir (kept for compatibility)."""
    if not pdf_dir.exists():
        return []
    return sorted(
        p for p in pdf_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf" and not p.name.startswith(".")
    )


def save_bm25_documents(
    docs: list[Document],
    settings: Settings,
    collection_id: str | None = None,
) -> Path:
    """Persist chunk documents as JSON atomically for safe, fast BM25 retrieval startup."""
    path = get_bm25_path(settings, collection_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def load_bm25_documents(
    settings: Settings,
    collection_id: str | None = None,
) -> list[Document]:
    """Load persisted chunk documents for BM25 retrieval."""
    path = get_bm25_path(settings, collection_id)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return [
                Document(
                    page_content=str(item.get("page_content", "")),
                    metadata=dict(item.get("metadata") or {}),
                )
                for item in raw
                if isinstance(item, dict) and item.get("page_content")
            ]
        except Exception as exc:
            logger.warning("Không đọc được BM25 JSON %s (%s); sẽ đồng bộ lại.", path, exc)
            return []
    return []


def ingest_documents(
    settings: Settings,
    *,
    pdf_dir: Path | None = None,
    embeddings: Embeddings | None = None,
    reset: bool = False,
    collection_id: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IngestionStats:
    """Run incremental document (PDF + Markdown) ingestion into Qdrant and sync BM25."""
    t0 = time.perf_counter()
    cid = collection_id or embedding_id(settings)
    source_dir = Path(pdf_dir) if pdf_dir is not None else Path(settings.pdf_dir)

    if reset:
        reset_collection(settings, cid)

    stats = IngestionStats(collection_id=cid)
    pdf_files = discover_documents(source_dir)
    stats.total_files = len(pdf_files)

    if not pdf_files:
        logger.warning("Không tìm thấy file PDF/Markdown nào trong thư mục: %s", source_dir)
        stats.elapsed_seconds = time.perf_counter() - t0
        return stats

    emb = embeddings if embeddings is not None else get_embeddings(settings)
    store = open_qdrant_store(settings, embeddings=emb, collection_id=cid, must_exist=False)
    manifest = load_manifest(settings, cid)

    current_rel_paths: set[str] = set()
    store_modified = reset

    @retry(
        stop=stop_after_attempt(max(1, settings.max_retries + 1)),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _add_batch(batch_docs: list[Document], batch_file_sha256: str) -> None:
        store.upsert_documents(batch_docs, file_sha256=batch_file_sha256)

    # 1. Remove vectors for files deleted from disk.
    for pdf_path in pdf_files:
        current_rel_paths.add(str(pdf_path.relative_to(source_dir)))

    deleted_paths = [rp for rp in list(manifest.keys()) if rp not in current_rel_paths]
    for rp in deleted_paths:
        logger.info("Xóa vector của file đã bị gỡ: %s", rp)
        store.delete_by_rel_path(rp)
        manifest.pop(rp, None)
        stats.removed_files += 1
        store_modified = True
    if deleted_paths:
        save_manifest(manifest, settings, cid)

    # 2. Index new or modified PDFs.
    batch_size = settings.embedding_batch_size
    for idx, pdf_path in enumerate(pdf_files, start=1):
        rel_path = str(pdf_path.relative_to(source_dir))
        if progress_callback:
            progress_callback(idx, stats.total_files, rel_path)

        try:
            file_hash = sha256_file(pdf_path)
        except OSError as exc:
            logger.error("Không đọc được file %s: %s", rel_path, exc)
            stats.failed_files.append(rel_path)
            continue

        prev = manifest.get(rel_path)
        if prev and prev.get("sha256") == file_hash:
            stats.skipped_files += 1
            stats.total_pages += int(prev.get("pages", 0))
            stats.total_chunks += int(prev.get("chunks", 0))
            continue

        # Modified file: clean up old vectors before re-adding.
        if prev:
            logger.info("File thay đổi, cập nhật lại: %s", rel_path)
            store.delete_by_rel_path(rel_path)

        try:
            if pdf_path.suffix.lower() == ".md":
                page_docs, page_count, scanned_count = load_markdown_documents(pdf_path, source_dir)
            else:
                page_docs, page_count, scanned_count = load_pdf_documents(pdf_path, source_dir)
            chunks = split_documents(
                page_docs,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embeddings=emb,
                chunking_strategy=settings.chunking_strategy,
                semantic_break_percentile=settings.semantic_break_percentile,
                semantic_min_chunk_chars=settings.semantic_min_chunk_chars,
                embedding_batch_size=settings.embedding_batch_size,
            )
            if not chunks:
                logger.warning("Không trích xuất được nội dung text từ: %s", rel_path)
                manifest[rel_path] = {"sha256": file_hash, "pages": page_count, "chunks": 0}
                save_manifest(manifest, settings, cid)
                stats.indexed_files += 1
                stats.total_pages += page_count
                stats.scanned_pages += scanned_count
                store_modified = True
                continue

            batches = [chunks[s : s + batch_size] for s in range(0, len(chunks), batch_size)]
            if settings.embedding_workers > 1 and len(batches) > 1:
                with ThreadPoolExecutor(max_workers=settings.embedding_workers) as executor:
                    futures = [executor.submit(_add_batch, b, file_hash) for b in batches]
                    for future in futures:
                        future.result()  # re-raises the first batch failure
            else:
                for batch in batches:
                    _add_batch(batch, file_hash)

            manifest[rel_path] = {
                "sha256": file_hash,
                "pages": page_count,
                "chunks": len(chunks),
            }
            save_manifest(manifest, settings, cid)
            stats.indexed_files += 1
            stats.total_pages += page_count
            stats.scanned_pages += scanned_count
            stats.total_chunks += len(chunks)
            store_modified = True
            logger.info(
                "[%d/%d] Indexed %s (%d trang, %d chunks)",
                idx,
                stats.total_files,
                rel_path,
                page_count,
                len(chunks),
            )
        except Exception as exc:
            logger.error("Bỏ qua file lỗi '%s': %s", rel_path, exc)
            stats.failed_files.append(rel_path)

    save_manifest(manifest, settings, cid)

    # 3. Sync BM25 corpus whenever Qdrant changed or bm25 file is missing.
    bm25_path = get_bm25_path(settings, cid)
    if store_modified or not bm25_path.exists():
        all_docs = store.scroll_all_documents()
        save_bm25_documents(all_docs, settings, cid)
        logger.info("Đã đồng bộ BM25 index (%d chunks) tại %s", len(all_docs), bm25_path)

    stats.elapsed_seconds = time.perf_counter() - t0
    return stats


def ingest_pdfs(
    settings: Settings,
    *,
    pdf_dir: Path | None = None,
    embeddings: Embeddings | None = None,
    reset: bool = False,
    collection_id: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IngestionStats:
    """Backward-compatible alias for :func:`ingest_documents` (PDF + Markdown)."""
    return ingest_documents(
        settings,
        pdf_dir=pdf_dir,
        embeddings=embeddings,
        reset=reset,
        collection_id=collection_id,
        progress_callback=progress_callback,
    )
