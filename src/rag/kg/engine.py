"""LightRAG engine: opens the pre-built knowledge graph for read-only retrieval.

LightRAG is asyncio-based and binds its storages (and their locks) to the
event loop that ran ``initialize_storages``. The chatbot is synchronous
(FastAPI threadpool endpoints, Typer CLI), so the engine owns one background
thread running a dedicated event loop and submits every coroutine to it.

The chatbot never inserts or deletes documents and disables the LLM cache, so
the storage files in ``kg_working_dir`` are not modified.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

from rag.config import Settings
from rag.kg.pages import load_chunk_pages

logger = logging.getLogger("rag.kg.engine")

T = TypeVar("T")

REQUIRED_STORAGE_FILES = (
    "kv_store_full_docs.json",
    "kv_store_text_chunks.json",
    "kv_store_doc_status.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
    "graph_chunk_entity_relation.graphml",
)


class KGError(RuntimeError):
    """Raised when the knowledge graph cannot be opened or queried."""


class KGNotReadyError(KGError):
    """Raised when the knowledge-graph storage is missing or not loaded yet."""


def missing_storage_files(working_dir: Path) -> list[str]:
    """Return the required LightRAG storage files absent from ``working_dir``."""
    return [name for name in REQUIRED_STORAGE_FILES if not (working_dir / name).is_file()]


class KGEngine:
    """Process-wide LightRAG instance driven from synchronous code."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.working_dir = Path(settings.kg_working_dir)
        self.chunk_pages: dict[str, dict[str, int]] = {}
        self._rag: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._start_error: Exception | None = None

    # --- lifecycle ------------------------------------------------------------

    @property
    def ready(self) -> bool:
        """True once the graph is loaded and queries can run."""
        return self._rag is not None

    @property
    def start_error(self) -> Exception | None:
        """The exception raised by the last failed :meth:`start`, if any."""
        return self._start_error

    def start(self) -> None:
        """Load the knowledge graph into memory (idempotent, blocking)."""
        with self._start_lock:
            if self._rag is not None:
                return
            try:
                missing = missing_storage_files(self.working_dir)
                if missing:
                    raise KGNotReadyError(
                        f"Thư mục knowledge graph '{self.working_dir}' thiếu: "
                        f"{', '.join(missing)}. "
                        "Hãy copy output của Build-knowledge-graph (rag_storage_duoc_ly) vào đây."
                    )
                self.settings.validate_openrouter_credentials()
                self._ensure_loop()
                self._rag = self._submit(
                    self._create_rag(), timeout=self.settings.kg_startup_timeout
                )
                self.chunk_pages = load_chunk_pages(self.working_dir)
                self._start_error = None
                logger.info(
                    "Đã nạp knowledge graph từ %s (%d chunk có số trang).",
                    self.working_dir,
                    len(self.chunk_pages),
                )
            except Exception as exc:
                self._start_error = exc
                raise

    def close(self) -> None:
        """Flush/close storages and stop the event-loop thread."""
        loop, thread = self._loop, self._thread
        if loop is None:
            return
        if self._rag is not None:
            try:
                self._submit(self._rag.finalize_storages(), timeout=120)
            except Exception as exc:
                logger.warning("Đóng LightRAG storages lỗi: %s", exc)
        self._rag = None
        try:
            # LightRAG keeps worker/health-check tasks alive on the loop; cancel
            # them so closing the loop does not log "Task was destroyed".
            self._submit(self._cancel_pending_tasks(), timeout=30)
        except Exception as exc:
            logger.debug("Huỷ task nền của LightRAG lỗi: %s", exc)
        loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=10)
        loop.close()
        self._loop = None
        self._thread = None

    @staticmethod
    async def _cancel_pending_tasks() -> None:
        current = asyncio.current_task()
        pending = [task for task in asyncio.all_tasks() if task is not current]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.get_running_loop().shutdown_asyncgens()

    def _ensure_loop(self) -> None:
        if self._loop is not None:
            return
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, name="lightrag-loop", daemon=True)
        thread.start()
        self._loop, self._thread = loop, thread

    def _submit(self, coro: Coroutine[Any, Any, T], *, timeout: float) -> T:
        if self._loop is None:
            coro.close()
            raise KGNotReadyError("Knowledge graph engine chưa được khởi động.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            raise KGError(f"Knowledge graph không phản hồi sau {timeout:.0f}s.") from exc

    def _require_rag(self) -> Any:
        if self._rag is None:
            detail = f": {self._start_error}" if self._start_error else ""
            raise KGNotReadyError(f"Knowledge graph chưa sẵn sàng{detail}")
        return self._rag

    # --- LightRAG construction -------------------------------------------------

    async def _create_rag(self) -> Any:
        # Imported lazily: importing LightRAG is slow and pulls in heavy deps.
        from lightrag import LightRAG
        from lightrag.llm.openai import openai_complete_if_cache, openai_embed
        from lightrag.utils import EmbeddingFunc

        settings = self.settings
        api_key = settings.openrouter_key
        # LightRAG's OpenAI client builds the OpenRouter attribution headers from
        # these variables (HTTP-Referer / X-Title).
        os.environ.setdefault("OR_APP_NAME", settings.openrouter_app_title)
        if settings.openrouter_http_referer:
            os.environ.setdefault("OR_SITE_URL", settings.openrouter_http_referer)
        raw_embed = openai_embed.func  # unwrap the 1536-dim default EmbeddingFunc

        async def embed(texts: list[str], context: str = "document", **_: Any) -> Any:
            input_type = (
                settings.kg_query_input_type
                if context == "query"
                else settings.kg_document_input_type
            )
            return await raw_embed(
                texts,
                model=settings.kg_embedding_model,
                base_url=settings.openrouter_base_url,
                api_key=api_key,
                embedding_dim=settings.kg_embedding_dim,
                context=context,
                input_type=input_type,
            )

        async def complete(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict[str, Any]] | None = None,
            **kwargs: Any,
        ) -> Any:
            for unused in ("hashing_kv", "entity_extraction"):
                kwargs.pop(unused, None)
            return await openai_complete_if_cache(
                settings.keyword_llm_model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                base_url=settings.openrouter_base_url,
                api_key=api_key,
                **kwargs,
            )

        rag = LightRAG(
            working_dir=str(self.working_dir),
            workspace=settings.kg_workspace,
            embedding_func=EmbeddingFunc(
                embedding_dim=settings.kg_embedding_dim,
                func=embed,
                max_token_size=settings.kg_embedding_max_tokens,
                model_name=settings.kg_embedding_model,
                supports_asymmetric=True,
            ),
            llm_model_func=complete,
            llm_model_name=settings.keyword_llm_model,
            default_llm_timeout=settings.request_timeout,
            enable_llm_cache=False,
            enable_llm_cache_for_entity_extract=False,
            vector_db_storage_cls_kwargs={
                "cosine_better_than_threshold": settings.kg_cosine_threshold
            },
        )
        await rag.initialize_storages()
        return rag

    # --- queries ---------------------------------------------------------------

    def query_data(
        self,
        query: str,
        *,
        mode: str | None = None,
        chunk_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Run LightRAG retrieval only (entities, relations, chunks; no answer)."""
        from lightrag import QueryParam

        rag = self._require_rag()
        settings = self.settings
        param = QueryParam(
            mode=mode or settings.kg_query_mode,
            top_k=settings.kg_top_k,
            chunk_top_k=chunk_top_k or settings.kg_chunk_top_k,
            max_entity_tokens=settings.kg_max_entity_tokens,
            max_relation_tokens=settings.kg_max_relation_tokens,
            max_total_tokens=settings.kg_max_total_tokens,
            enable_rerank=False,
        )
        # Keyword extraction (1 LLM call) + embeddings: allow a few request timeouts.
        timeout = settings.request_timeout * (settings.max_retries + 2)
        try:
            return self._submit(rag.aquery_data(query, param), timeout=timeout)
        except KGError:
            raise
        except Exception as exc:
            raise KGError(f"Truy vấn knowledge graph lỗi: {exc}") from exc

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """Return one stored text chunk (verbatim Markdown) by id."""
        rag = self._require_rag()
        return self._submit(rag.text_chunks.get_by_id(chunk_id), timeout=30)

    def stats(self) -> dict[str, Any]:
        """Counts of documents, chunks, entities and relations in the loaded graph."""
        rag = self._require_rag()
        return self._submit(self._collect_stats(rag), timeout=60)

    @staticmethod
    async def _collect_stats(rag: Any) -> dict[str, Any]:
        graph = await rag.chunk_entity_relation_graph._get_graph()
        doc_items: list[tuple[str, Any]] = []
        page = 1
        while True:
            # LightRAG caps page_size at 200.
            items, total = await rag.doc_status.get_docs_paginated(page=page, page_size=200)
            doc_items.extend(items)
            if not items or len(doc_items) >= total:
                break
            page += 1
        files = sorted(
            {str(status.file_path) for _, status in doc_items if getattr(status, "file_path", None)}
        )
        chunk_count = sum(int(getattr(status, "chunks_count", 0) or 0) for _, status in doc_items)
        return {
            "doc_count": len(doc_items),
            "chunk_count": chunk_count,
            "entity_count": graph.number_of_nodes(),
            "relation_count": graph.number_of_edges(),
            "files": files,
        }

    # --- graph exploration (read-only, no LLM or embedding calls) ---------------

    def graph_labels(self, query: str = "", *, limit: int = 20) -> list[str]:
        """Entity names matching ``query``, or the most connected entities when empty."""
        graph = self._require_rag().chunk_entity_relation_graph
        query = query.strip()
        coro = graph.search_labels(query, limit) if query else graph.get_popular_labels(limit)
        return self._submit(coro, timeout=30)

    def entities(self, names: list[str]) -> dict[str, dict[str, Any]]:
        """Stored properties (entity_type, description, file_path...) of the named entities."""
        graph = self._require_rag().chunk_entity_relation_graph
        return self._submit(graph.get_nodes_batch(names), timeout=30)

    def subgraph(self, label: str, *, max_depth: int, max_nodes: int) -> Any:
        """Neighbourhood of entity ``label`` (``*`` = most connected entities).

        Returns LightRAG's ``KnowledgeGraph`` (nodes, edges, is_truncated).
        """
        rag = self._require_rag()
        return self._submit(
            rag.get_knowledge_graph(label, max_depth=max_depth, max_nodes=max_nodes),
            timeout=60,
        )
