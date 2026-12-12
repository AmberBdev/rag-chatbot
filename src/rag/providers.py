"""Provider factory for LLM and Embeddings via OpenRouter (OpenAI-compatible)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag.config import Settings
from rag.utils import slugify

logger = logging.getLogger("rag.providers")


class ProviderError(RuntimeError):
    """Raised when the OpenRouter provider is misconfigured or unreachable."""


class TruncatingEmbeddings(Embeddings):
    """Client-side Matryoshka truncation wrapper for MRL embedding models.

    Cuts each vector to its first ``dimensions`` components and renormalizes it, so
    any OpenAI-compatible embeddings endpoint can serve a smaller vector size
    (e.g. Qwen3-Embedding-8B at 1024 instead of its native 4096) without relying on
    the provider honouring a ``dimensions`` request parameter. Documents and queries
    go through the same wrapper, keeping both sides in the same vector space.
    """

    def __init__(self, delegate: Embeddings, dimensions: int) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.delegate = delegate
        self.dimensions = dimensions

    def _truncate(self, vector: Sequence[float]) -> list[float]:
        cut = [float(v) for v in vector[: self.dimensions]]
        norm = math.sqrt(sum(v * v for v in cut))
        if norm > 0.0:
            cut = [v / norm for v in cut]
        return cut

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._truncate(v) for v in self.delegate.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._truncate(self.delegate.embed_query(text))


def embedding_id(settings: Settings) -> str:
    """Return a deterministic Qdrant collection name for the active embedding model."""
    raw = f"openrouter_{settings.openrouter_embedding_model}"
    if settings.embedding_dimensions:
        # Truncated vectors are not comparable with full-size ones: separate collection.
        raw = f"{raw}_d{settings.embedding_dimensions}"

    # Keep collection names to letters/digits/underscore/hyphen (Qdrant-safe slug).
    cleaned = slugify(raw).replace(".", "_")
    cleaned = cleaned.strip("_-")
    if len(cleaned) < 3:
        cleaned = f"col_{cleaned}"
    return cleaned


def _openrouter_default_headers(settings: Settings) -> dict[str, str]:
    """Optional OpenRouter app-attribution headers."""
    headers = {"X-OpenRouter-Title": settings.openrouter_app_title}
    if settings.openrouter_http_referer:
        headers["HTTP-Referer"] = settings.openrouter_http_referer
    return headers


def get_llm(settings: Settings) -> BaseChatModel:
    """Instantiate the OpenRouter chat model via LangChain's OpenAI-compatible client."""
    settings.validate_openrouter_credentials()

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openrouter_llm_model,
        api_key=settings.openrouter_key,
        base_url=settings.openrouter_base_url,
        default_headers=_openrouter_default_headers(settings),
        temperature=settings.temperature,
        max_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
        streaming=True,
    )


def get_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the OpenRouter embeddings model via LangChain's OpenAI-compatible client."""
    settings.validate_openrouter_credentials()

    from langchain_openai import OpenAIEmbeddings

    embeddings: Embeddings = OpenAIEmbeddings(
        model=settings.openrouter_embedding_model,
        api_key=settings.openrouter_key,
        base_url=settings.openrouter_base_url,
        # OpenRouter does not accept tokenized (token-id) embedding inputs:
        # send raw text instead (see langchain-openai OpenRouter note).
        check_embedding_ctx_length=False,
        encoding_format="float",
        default_headers=_openrouter_default_headers(settings),
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
    )
    if settings.embedding_dimensions:
        embeddings = TruncatingEmbeddings(
            delegate=embeddings, dimensions=settings.embedding_dimensions
        )
    return embeddings


def provider_summary(settings: Settings) -> dict[str, Any]:
    """Return a safe, secret-free summary of the OpenRouter configuration."""
    return {
        "provider": "openrouter",
        "base_url": settings.openrouter_base_url,
        "llm_model": settings.active_llm_model,
        "embedding_model": settings.active_embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "collection_id": embedding_id(settings),
    }
