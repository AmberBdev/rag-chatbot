"""Chroma vector store management scoped per embedding model."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config import Settings
from rag.providers import embedding_id, get_embeddings

logger = logging.getLogger("rag.vectorstore")


class VectorStoreNotReadyError(RuntimeError):
    """Raised when querying a collection that has not been indexed yet."""


def get_collection_dir(settings: Settings, collection_id: str | None = None) -> Path:
    """Return filesystem directory dedicated to a specific embedding collection."""
    cid = collection_id or embedding_id(settings)
    return Path(settings.vectorstore_dir) / cid


def get_manifest_path(settings: Settings, collection_id: str | None = None) -> Path:
    """Return path to the incremental ingestion manifest JSON."""
    return get_collection_dir(settings, collection_id) / "manifest.json"


def get_bm25_path(settings: Settings, collection_id: str | None = None) -> Path:
    """Return path to the persisted BM25 index file."""
    return get_collection_dir(settings, collection_id) / "bm25_docs.json"


def load_manifest(settings: Settings, collection_id: str | None = None) -> dict[str, Any]:
    """Load incremental ingestion manifest, or return empty dict if absent."""
    path = get_manifest_path(settings, collection_id)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Không đọc được manifest %s (%s); sẽ khởi tạo mới.", path, exc)
        return {}


def save_manifest(
    manifest: dict[str, Any],
    settings: Settings,
    collection_id: str | None = None,
) -> None:
    """Persist incremental ingestion manifest to disk atomically."""
    path = get_manifest_path(settings, collection_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def open_vectorstore(
    settings: Settings,
    embeddings: Embeddings | None = None,
    *,
    collection_id: str | None = None,
    must_exist: bool = False,
) -> Chroma:
    """Open or create the Chroma vector store for the active embedding model."""
    cid = collection_id or embedding_id(settings)
    persist_dir = get_collection_dir(settings, cid) / "chroma"

    if must_exist and not persist_dir.exists():
        raise VectorStoreNotReadyError(
            f"Collection '{cid}' chưa tồn tại (chưa được index cho mode='{settings.mode}', "
            f"embedding='{settings.active_embedding_model}'). "
            f"Hãy chạy: `python -m app.cli ingest --mode {settings.mode}`"
        )

    persist_dir.mkdir(parents=True, exist_ok=True)
    emb = embeddings if embeddings is not None else get_embeddings(settings)

    store = Chroma(
        collection_name=cid,
        embedding_function=emb,
        persist_directory=str(persist_dir),
    )

    if must_exist and store._collection.count() == 0:
        raise VectorStoreNotReadyError(
            f"Collection '{cid}' đang rỗng. "
            f"Hãy chạy: `python -m app.cli ingest --mode {settings.mode}`"
        )

    return store


def delete_file_vectors(store: Chroma, rel_path: str) -> None:
    """Remove all vectors associated with a given relative file path."""
    try:
        store._collection.delete(where={"rel_path": rel_path})
    except Exception as exc:
        logger.warning("Không thể xóa vector cũ cho %s: %s", rel_path, exc)


def get_all_documents(store: Chroma) -> list[Document]:
    """Read all stored chunks from Chroma as LangChain Documents (for BM25 sync)."""
    raw = store.get(include=["documents", "metadatas"])
    texts = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    docs: list[Document] = []
    for text, meta in zip(texts, metadatas):
        if text:
            docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


def reset_collection(settings: Settings, collection_id: str | None = None) -> None:
    """Delete all persisted files (Chroma, manifest, BM25) for the active collection."""
    col_dir = get_collection_dir(settings, collection_id)
    if col_dir.exists():
        shutil.rmtree(col_dir)
        logger.info("Đã xóa collection tại %s", col_dir)


def get_store_stats(settings: Settings, collection_id: str | None = None) -> dict[str, Any]:
    """Return non-intrusive status metadata for the active collection."""
    cid = collection_id or embedding_id(settings)
    col_dir = get_collection_dir(settings, cid)
    manifest = load_manifest(settings, cid)
    chroma_dir = col_dir / "chroma"
    bm25_file = get_bm25_path(settings, cid)
    legacy_bm25 = col_dir / "bm25_docs.pkl"

    total_chunks = sum(int(entry.get("chunks", 0)) for entry in manifest.values())
    total_pages = sum(int(entry.get("pages", 0)) for entry in manifest.values())
    sources = sorted(manifest.keys())

    return {
        "collection_id": cid,
        "exists": chroma_dir.exists() and len(manifest) > 0,
        "bm25_ready": bm25_file.exists() or legacy_bm25.exists(),
        "file_count": len(manifest),
        "page_count": total_pages,
        "chunk_count": total_chunks,
        "files": sources,
    }
