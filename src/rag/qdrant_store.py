"""Qdrant vector store scoped per embedding model (one collection per model).

Vectors live in a local Qdrant server by default (Docker Compose,
``QDRANT_URL=http://localhost:6333``, dashboard at ``:6333/dashboard``), or in
an embedded on-disk Qdrant (``QDRANT_PATH``) for tests/dev offline when no
server is wanted. Only small auxiliary state (ingestion manifest + BM25
corpus cache) stays on disk under ``settings.state_dir``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from rag.config import Settings
from rag.providers import embedding_id, get_embeddings

logger = logging.getLogger("rag.qdrant_store")

_POINT_NAMESPACE = uuid.NAMESPACE_URL
# Payload fields used by source filters / per-file deletes; indexed on a Qdrant server.
_PAYLOAD_INDEX_FIELDS = ("rel_path", "source", "topic")
_SCROLL_BATCH_SIZE = 256

# Embedded on-disk Qdrant allows only one client per path per process, and a
# server client is safe to share — so clients are cached by location + key hash.
_CLIENT_CACHE: dict[str, QdrantClient] = {}


class VectorStoreError(RuntimeError):
    """Raised when Qdrant is misconfigured or unreachable."""


class VectorStoreNotReadyError(VectorStoreError):
    """Raised when querying a collection that has not been indexed yet."""


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Return a (cached) Qdrant client for the configured location.

    Precedence: embedded ``qdrant_path`` (tests/dev offline, no server) first,
    otherwise the local server at ``qdrant_url`` (default
    ``http://localhost:6333``, started with ``docker compose up -d``).
    """
    if settings.qdrant_path:
        path = Path(settings.qdrant_path)
        cache_key = f"path:{path.resolve()}"
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            try:
                client = QdrantClient(path=str(path))
            except Exception as exc:
                raise VectorStoreError(
                    f"Không mở được embedded Qdrant tại QDRANT_PATH={str(path)!r}: {exc}"
                ) from exc
            _CLIENT_CACHE[cache_key] = client
        return client

    url = settings.effective_qdrant_url
    key_hash = ""
    if settings.qdrant_key:
        key_hash = hashlib.sha256(settings.qdrant_key.encode()).hexdigest()[:16]
    cache_key = f"url:{url}:{key_hash}"
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        try:
            client = QdrantClient(
                url=url,
                api_key=settings.qdrant_key,
                timeout=float(settings.request_timeout),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Không khởi tạo được Qdrant client cho QDRANT_URL={url!r}: {exc}. "
                "Hãy chắc chắn Qdrant local đang chạy: `docker compose up -d` "
                "(dashboard: http://localhost:6333/dashboard)."
            ) from exc
        _CLIENT_CACHE[cache_key] = client
    return client

def build_source_filter(source_filter: str | None) -> models.Filter | None:
    """Build a Qdrant filter matching source OR rel_path OR topic."""
    if not source_filter:
        return None
    target = source_filter.strip()
    return models.Filter(
        should=[
            models.FieldCondition(key=field, match=models.MatchValue(value=target))
            for field in ("source", "rel_path", "topic")
        ]
    )


def _point_id(chunk_id: str) -> uuid.UUID:
    """Deterministic point UUID from the deterministic chunk_id (idempotent upserts)."""
    return uuid.uuid5(_POINT_NAMESPACE, chunk_id)


def _payload_to_document(payload: dict[str, Any] | None) -> Document:
    data = dict(payload or {})
    text = str(data.pop("page_content", "") or "")
    data.pop("file_sha256", None)
    return Document(page_content=text, metadata=data)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class QdrantStore:
    """Thin wrapper around a Qdrant collection with LangChain Documents."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embeddings: Embeddings,
        *,
        is_server: bool = False,
        is_remote: bool | None = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embeddings = embeddings
        # ``is_remote`` is kept as a deprecated alias for ``is_server``.
        self.is_server = is_remote if is_remote is not None else is_server

    @property
    def is_remote(self) -> bool:
        """Backward-compatible alias for :attr:`is_server`."""
        return self.is_server

    # --- collection lifecycle -------------------------------------------------

    def collection_exists(self) -> bool:
        try:
            return bool(self.client.collection_exists(self.collection_name))
        except Exception as exc:
            hint = (
                " Hãy chạy `docker compose up -d` rồi thử lại "
                "(dashboard: http://localhost:6333/dashboard)."
                if self.is_server
                else ""
            )
            raise VectorStoreError(
                f"Không kết nối được tới Qdrant để kiểm tra collection "
                f"'{self.collection_name}': {exc}.{hint}"
            ) from exc

    def ensure_collection(self) -> None:
        """Create the collection (Cosine) if missing, probing embedding size once."""
        if self.collection_exists():
            self._ensure_payload_indexes()
            return
        try:
            probe = self.embeddings.embed_query("Qdrant collection dimension probe")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=len(probe), distance=models.Distance.COSINE
                ),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Không tạo được collection '{self.collection_name}' trên Qdrant: {exc}"
            ) from exc
        logger.info(
            "Đã tạo collection '%s' trên Qdrant (size=%d, Cosine).",
            self.collection_name,
            len(probe),
        )
        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        # Payload indexes only matter on a real Qdrant server (including the
        # local Docker one); embedded path mode filters in memory anyway.
        if not self.is_server:
            return
        for field in _PAYLOAD_INDEX_FIELDS:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:  # noqa: BLE001 - indexing is best-effort
                logger.debug("Bỏ qua payload index %s cho %s: %s", field, self.collection_name, exc)

    def count_points(self) -> int:
        if not self.collection_exists():
            return 0
        try:
            return int(self.client.count(self.collection_name, exact=True).count)
        except Exception as exc:
            raise VectorStoreError(
                f"Không đếm được points trong collection '{self.collection_name}': {exc}"
            ) from exc

    # --- writes ---------------------------------------------------------------

    def upsert_documents(self, docs: list[Document], *, file_sha256: str | None = None) -> None:
        """Embed and upsert chunk Documents (deterministic ids from chunk_id)."""
        if not docs:
            return
        vectors = self.embeddings.embed_documents([doc.page_content for doc in docs])
        points: list[models.PointStruct] = []
        for doc, vector in zip(docs, vectors, strict=True):
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]
                chunk_id = (
                    f"{doc.metadata.get('rel_path', doc.metadata.get('source', 'unknown'))}"
                    f"#p{doc.metadata.get('page', 1)}#{digest}"
                )
            payload: dict[str, Any] = {**doc.metadata, "page_content": doc.page_content}
            if file_sha256:
                payload["file_sha256"] = file_sha256
            points.append(
                models.PointStruct(
                    id=_point_id(str(chunk_id)),
                    vector=[float(v) for v in vector],
                    payload=payload,
                )
            )
        try:
            self.client.upsert(
                collection_name=self.collection_name, points=points, wait=True
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Không upsert được {len(points)} points vào collection "
                f"'{self.collection_name}': {exc}"
            ) from exc

    def delete_by_rel_path(self, rel_path: str) -> None:
        """Remove all points belonging to one source file."""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="rel_path", match=models.MatchValue(value=rel_path)
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001 - cleanup is best-effort per file
            logger.warning("Không thể xóa vector cũ cho %s: %s", rel_path, exc)

    # --- reads ----------------------------------------------------------------

    def scroll_all_documents(self) -> list[Document]:
        """Read every point in the collection as Documents (for BM25 sync)."""
        docs: list[Document] = []
        offset: Any = None
        try:
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=_SCROLL_BATCH_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                docs.extend(_payload_to_document(point.payload) for point in points)
                if offset is None:
                    break
        except Exception as exc:
            raise VectorStoreError(
                f"Không đọc được toàn bộ points của collection "
                f"'{self.collection_name}' để đồng bộ BM25: {exc}"
            ) from exc
        return [doc for doc in docs if doc.page_content]

    def search_with_scores(
        self,
        query_vector: list[float],
        limit: int,
        *,
        source_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Cosine similarity search returning (Document, score) pairs."""
        try:
            result = self.client.query_points(
                collection_name=self.collection_name,
                query=[float(v) for v in query_vector],
                limit=limit,
                query_filter=build_source_filter(source_filter),
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Qdrant search lỗi (collection '{self.collection_name}'): {exc}"
            ) from exc
        return [
            (_payload_to_document(point.payload), float(point.score or 0.0))
            for point in result.points
        ]

    def mmr_search(
        self,
        query_vector: list[float],
        *,
        k: int,
        fetch_k: int,
        source_filter: str | None = None,
        lambda_mult: float = 0.5,
    ) -> list[Document]:
        """Maximal Marginal Relevance over a fetched candidate pool (with vectors)."""
        try:
            result = self.client.query_points(
                collection_name=self.collection_name,
                query=[float(v) for v in query_vector],
                limit=fetch_k,
                query_filter=build_source_filter(source_filter),
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Qdrant MMR search lỗi (collection '{self.collection_name}'): {exc}"
            ) from exc

        points = result.points
        if len(points) <= k:
            return [_payload_to_document(point.payload) for point in points]

        vectors: list[list[float]] = [
            [float(v) for v in point.vector] if point.vector else [] for point in points
        ]
        selected: list[int] = []
        remaining = set(range(len(points)))
        while remaining and len(selected) < k:
            best_idx: int | None = None
            best_score = -math.inf
            for idx in remaining:
                redundancy = (
                    max(_cosine_similarity(vectors[idx], vectors[s]) for s in selected)
                    if selected and vectors[idx]
                    else 0.0
                )
                score = lambda_mult * float(points[idx].score or 0.0) - (
                    1.0 - lambda_mult
                ) * redundancy
                if score > best_score:
                    best_score = score
                    best_idx = idx
            assert best_idx is not None
            selected.append(best_idx)
            remaining.discard(best_idx)
        return [_payload_to_document(points[i].payload) for i in selected]


def open_qdrant_store(
    settings: Settings,
    embeddings: Embeddings | None = None,
    *,
    collection_id: str | None = None,
    must_exist: bool = False,
) -> QdrantStore:
    """Open the Qdrant store for the active embedding model.

    With ``must_exist=True`` raise :class:`VectorStoreNotReadyError` when the
    collection is missing/empty; otherwise create the collection if needed.
    """
    cid = collection_id or embedding_id(settings)
    client = get_qdrant_client(settings)
    emb = embeddings if embeddings is not None else get_embeddings(settings)
    store = QdrantStore(client, cid, emb, is_server=settings.qdrant_is_server)

    if must_exist:
        if not store.collection_exists() or store.count_points() == 0:
            raise VectorStoreNotReadyError(
                f"Collection '{cid}' trên Qdrant chưa tồn tại hoặc đang rỗng "
                f"(chưa được index cho embedding='{settings.active_embedding_model}' "
                f"qua OpenRouter). Hãy chạy: `uv run python -m backend.cli ingest`"
            )
    else:
        store.ensure_collection()
    return store


# --- local auxiliary state (manifest + BM25 cache under settings.state_dir) ----


def get_collection_state_dir(settings: Settings, collection_id: str | None = None) -> Path:
    """Return local state directory dedicated to a specific embedding collection."""
    cid = collection_id or embedding_id(settings)
    return Path(settings.state_dir) / cid


def get_manifest_path(settings: Settings, collection_id: str | None = None) -> Path:
    """Return path to the incremental ingestion manifest JSON."""
    return get_collection_state_dir(settings, collection_id) / "manifest.json"


def get_bm25_path(settings: Settings, collection_id: str | None = None) -> Path:
    """Return path to the persisted BM25 index file."""
    return get_collection_state_dir(settings, collection_id) / "bm25_docs.json"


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


def reset_collection(settings: Settings, collection_id: str | None = None) -> None:
    """Delete the Qdrant collection and its local state (manifest, BM25)."""
    cid = collection_id or embedding_id(settings)
    client = get_qdrant_client(settings)
    try:
        if client.collection_exists(cid):
            client.delete_collection(cid)
    except Exception as exc:
        raise VectorStoreError(
            f"Không xoá được collection '{cid}' trên Qdrant: {exc}"
        ) from exc
    col_dir = get_collection_state_dir(settings, cid)
    if col_dir.exists():
        shutil.rmtree(col_dir)
        logger.info("Đã xóa collection '%s' (Qdrant + state tại %s)", cid, col_dir)


def get_store_stats(settings: Settings, collection_id: str | None = None) -> dict[str, Any]:
    """Return status metadata for the active collection (from Qdrant + manifest)."""
    cid = collection_id or embedding_id(settings)
    manifest = load_manifest(settings, cid)
    bm25_file = get_bm25_path(settings, cid)

    total_chunks = sum(int(entry.get("chunks", 0)) for entry in manifest.values())
    total_pages = sum(int(entry.get("pages", 0)) for entry in manifest.values())
    sources = sorted(manifest.keys())

    exists = False
    try:
        exists = get_qdrant_client(settings).collection_exists(cid) and len(manifest) > 0
    except Exception as exc:  # noqa: BLE001 - status must stay available when Qdrant is down
        logger.warning("Không kiểm tra được collection '%s' trên Qdrant: %s", cid, exc)

    return {
        "collection_id": cid,
        "qdrant_location": settings.qdrant_location,
        "qdrant_mode": "embedded" if settings.qdrant_is_embedded else "server",
        "qdrant_url": None if settings.qdrant_is_embedded else settings.effective_qdrant_url,
        "qdrant_path": str(settings.qdrant_path) if settings.qdrant_path else None,
        "exists": exists,
        "bm25_ready": bm25_file.exists(),
        "file_count": len(manifest),
        "page_count": total_pages,
        "chunk_count": total_chunks,
        "files": sources,
    }
