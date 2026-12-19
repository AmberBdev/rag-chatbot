"""Shared application state for the FastAPI backend.

Holds the base (``.env``) settings, the persistent conversation store, the
shared in-memory chat memory, the process-wide knowledge-graph engine, and a
small cache of answer LLM clients keyed by the frontend-supplied model/key.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from backend.schemas import ChatConfigIn
from rag.chain import RAGChatbot
from rag.config import Settings
from rag.conversations import Conversation, ConversationStore
from rag.kg.engine import KGEngine, KGNotReadyError, missing_storage_files
from rag.kg.retriever import KGRetriever
from rag.memory import MemoryStore
from rag.providers import get_llm

logger = logging.getLogger("rag.api.state")

# A bot builder receives (effective settings, frontend config) and returns a
# chat bot. Tests inject a fake builder to avoid network calls.
BotBuilder = Callable[[Settings, "ChatConfigIn | None"], Any]


def _hash_secret(secret: str | None) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()[:16] if secret else ""


class AppState:
    """Process-wide backend state (one instance per FastAPI app)."""

    def __init__(
        self,
        settings: Settings,
        *,
        engine: KGEngine | None = None,
        bot_builder: BotBuilder | None = None,
    ) -> None:
        self.settings = settings
        self.conversations = ConversationStore(settings.conversations_file)
        self.memory = MemoryStore(
            max_turns=settings.max_history_turns,
            max_tokens=settings.max_history_tokens,
        )
        self.engine = engine if engine is not None else KGEngine(settings)
        self.bot_builder = bot_builder
        self.lock = threading.Lock()
        self._llm_cache: dict[str, Any] = {}
        self._loader: threading.Thread | None = None
        self._stats: dict[str, Any] | None = None

    # --- knowledge-graph lifecycle -----------------------------------------------

    def start_engine(self, *, background: bool = True) -> None:
        """Load the knowledge graph (in a background thread by default)."""
        if self.engine.ready or (self._loader is not None and self._loader.is_alive()):
            return
        if not self.settings.openrouter_key:
            logger.warning(
                "Chưa có OPENROUTER_API_KEY trong .env: knowledge graph sẽ được nạp "
                "ở câu hỏi đầu tiên có API key từ giao diện."
            )
            return

        def _load() -> None:
            try:
                self.engine.start()
            except Exception as exc:
                logger.error("Không nạp được knowledge graph: %s", exc)

        if background:
            self._loader = threading.Thread(target=_load, name="kg-loader", daemon=True)
            self._loader.start()
        else:
            _load()

    def ensure_engine(self, settings: Settings) -> KGEngine:
        """Return a ready engine, loading it with ``settings`` when not started yet."""
        if self.engine.ready:
            return self.engine
        loader = self._loader
        if loader is not None and loader.is_alive():
            raise KGNotReadyError(
                "Knowledge graph đang được nạp vào bộ nhớ (khoảng 20–60 giây), vui lòng thử lại."
            )
        if self.engine.start_error is None and not self.settings.openrouter_key:
            # .env has no key: start once with the key supplied by the frontend.
            self.engine.settings = settings
        self.engine.start()
        return self.engine

    def engine_status(self) -> dict[str, Any]:
        """State + counts of the knowledge graph for ``/api/status``."""
        status: dict[str, Any] = {"kg_working_dir": str(self.settings.kg_working_dir)}
        if self.engine.ready:
            if self._stats is None:
                self._stats = self.engine.stats()
            return {**status, "state": "ready", **self._stats}
        missing = missing_storage_files(self.settings.kg_working_dir)
        if missing:
            return {**status, "state": "missing", "detail": "Thiếu file: " + ", ".join(missing)}
        if self._loader is not None and self._loader.is_alive():
            return {**status, "state": "loading", "detail": "Đang nạp knowledge graph…"}
        if self.engine.start_error is not None:
            return {**status, "state": "error", "detail": str(self.engine.start_error)}
        return {
            **status,
            "state": "loading",
            "detail": "Knowledge graph sẽ nạp ở câu hỏi đầu tiên.",
        }

    def shutdown(self) -> None:
        """Release the knowledge-graph engine."""
        self.engine.close()

    # --- settings & bots -----------------------------------------------------------

    def build_settings(self, config: ChatConfigIn | None = None) -> Settings:
        """Return effective settings: base settings with frontend overrides applied."""
        if config is None:
            return self.settings
        overrides: dict[str, Any] = {}
        if config.openrouter_api_key:
            overrides["openrouter_api_key"] = config.openrouter_api_key
        if config.openrouter_llm_model:
            overrides["openrouter_llm_model"] = config.openrouter_llm_model
        if config.retrieval_mode:
            overrides["kg_query_mode"] = config.retrieval_mode
        if config.top_k is not None:
            overrides["kg_chunk_top_k"] = config.top_k
        if not overrides:
            return self.settings
        return self.settings.model_copy(update=overrides)

    def _get_llm(self, settings: Settings) -> Any:
        key = f"{settings.openrouter_llm_model}|{_hash_secret(settings.openrouter_key)}"
        with self.lock:
            llm = self._llm_cache.get(key)
            if llm is None:
                llm = get_llm(settings)
                self._llm_cache[key] = llm
        return llm

    def get_bot(self, config: ChatConfigIn | None = None) -> Any:
        """Return a chatbot for the effective config (shared engine + cached LLM)."""
        settings = self.build_settings(config)
        if self.bot_builder is not None:
            return self.bot_builder(settings, config)
        settings.validate_openrouter_credentials()
        engine = self.ensure_engine(settings)
        retriever = KGRetriever(
            engine, mode=settings.kg_query_mode, chunk_top_k=settings.kg_chunk_top_k
        )
        return RAGChatbot(
            settings, retriever=retriever, llm=self._get_llm(settings), memory_store=self.memory
        )

    def lookup_chunk(self, chunk_id: str) -> str | None:
        """Verbatim chunk text by id (``None`` when the graph is not loaded)."""
        if not self.engine.ready:
            return None
        chunk = self.engine.get_chunk(chunk_id)
        return str(chunk.get("content")) if chunk else None

    # --- conversations ---------------------------------------------------------------

    def get_or_create_conversation(self, conversation_id: str | None) -> Conversation:
        """Return the requested conversation or a freshly created one."""
        if conversation_id:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                raise KeyError(conversation_id)
            return conv
        with self.lock:
            return self.conversations.create()

    def sync_memory(self, conversation_id: str) -> None:
        """Hydrate the in-memory turn window from persisted messages if needed."""
        self.conversations.sync_memory(conversation_id, self.memory)
