"""Shared application state for the FastAPI backend.

Holds the base (``.env``) settings, the persistent conversation store, the
shared in-memory ``MemoryStore``, and a cache of (LLM, retriever) component
pairs keyed by the frontend-supplied runtime configuration.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from typing import Any

from backend.schemas import ChatConfigIn
from rag.chain import RAGChatbot
from rag.config import Settings
from rag.conversations import Conversation, ConversationStore
from rag.memory import MemoryStore
from rag.providers import get_embeddings, get_llm
from rag.retriever import HybridRetriever, build_retriever

# A bot builder receives (effective settings, frontend config) and returns a
# chat bot. Tests inject a fake builder to avoid real OpenRouter/network calls.
BotBuilder = Callable[[Settings, "ChatConfigIn | None"], RAGChatbot]


class AppState:
    """Process-wide backend state (one instance per FastAPI app)."""

    def __init__(
        self,
        settings: Settings,
        *,
        bot_builder: BotBuilder | None = None,
    ) -> None:
        self.settings = settings
        self.conversations = ConversationStore(settings.conversations_file)
        self.memory = MemoryStore(
            max_turns=settings.max_history_turns,
            max_tokens=settings.max_history_tokens,
        )
        self.bot_builder = bot_builder
        self.lock = threading.Lock()
        self._component_cache: dict[str, tuple[Any, HybridRetriever]] = {}

    # --- settings resolution -------------------------------------------------

    def build_settings(self, config: ChatConfigIn | None = None) -> Settings:
        """Return effective settings: base settings with frontend overrides applied."""
        data: dict[str, Any] = self.settings.model_dump()
        if config is None:
            return Settings(**data)
        if config.openrouter_api_key:
            data["openrouter_api_key"] = config.openrouter_api_key
        if config.openrouter_llm_model:
            data["openrouter_llm_model"] = config.openrouter_llm_model
        if config.openrouter_embedding_model:
            data["openrouter_embedding_model"] = config.openrouter_embedding_model
        if config.retrieval_mode:
            data["retrieval_mode"] = config.retrieval_mode
        if config.top_k is not None:
            data["top_k"] = config.top_k
        if config.use_rerank is not None:
            data["use_rerank"] = config.use_rerank
        return Settings(**data)

    # --- bot / component cache ----------------------------------------------

    def _fingerprint(self, settings: Settings, config: ChatConfigIn | None) -> str:
        # Hash the effective API keys so raw secrets never appear in a cache key.
        def _hash(secret: str | None) -> str:
            return hashlib.sha256(secret.encode()).hexdigest()[:16] if secret else ""

        qdrant_location = settings.qdrant_location
        return "|".join(
            [
                settings.openrouter_llm_model,
                settings.openrouter_embedding_model,
                _hash(settings.openrouter_key),
                qdrant_location,
                _hash(settings.qdrant_key),
                str((config.retrieval_mode if config else None) or settings.retrieval_mode),
                str(config.top_k if config and config.top_k is not None else settings.top_k),
                str(settings.use_rerank),
                str((config.source_filter if config else None) or ""),
                str(settings.state_dir),
            ]
        )

    def get_bot(self, config: ChatConfigIn | None = None) -> RAGChatbot:
        """Return a RAGChatbot for the effective config, reusing cached LLM/retriever."""
        settings = self.build_settings(config)
        if self.bot_builder is not None:
            return self.bot_builder(settings, config)

        fingerprint = self._fingerprint(settings, config)
        with self.lock:
            cached = self._component_cache.get(fingerprint)
        if cached is None:
            llm = get_llm(settings)
            embeddings = get_embeddings(settings)
            retriever = build_retriever(
                settings,
                embeddings=embeddings,
                retrieval_mode=settings.retrieval_mode,
                top_k=settings.top_k,
                source_filter=config.source_filter if config else None,
            )
            with self.lock:
                self._component_cache[fingerprint] = (llm, retriever)
                cached = (llm, retriever)
        llm, retriever = cached
        return RAGChatbot(
            settings,
            llm=llm,
            retriever=retriever,
            memory_store=self.memory,
        )

    def clear_bot_cache(self) -> None:
        """Drop cached LLM/retriever pairs (e.g. after re-ingestion)."""
        with self.lock:
            self._component_cache.clear()

    # --- conversations --------------------------------------------------------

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
        """Hydrate the in-memory 5-turn window from persisted messages if needed."""
        self.conversations.sync_memory(conversation_id, self.memory)
