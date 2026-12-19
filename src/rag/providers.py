"""OpenRouter chat model factory (OpenAI-compatible API)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from rag.config import Settings


def openrouter_headers(settings: Settings) -> dict[str, str]:
    """Optional OpenRouter app-attribution headers."""
    headers = {"X-OpenRouter-Title": settings.openrouter_app_title}
    if settings.openrouter_http_referer:
        headers["HTTP-Referer"] = settings.openrouter_http_referer
    return headers


def get_llm(settings: Settings) -> BaseChatModel:
    """Instantiate the answer LLM via LangChain's OpenAI-compatible client."""
    settings.validate_openrouter_credentials()

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openrouter_llm_model,
        api_key=settings.openrouter_key,
        base_url=settings.openrouter_base_url,
        default_headers=openrouter_headers(settings),
        temperature=settings.temperature,
        max_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
        streaming=True,
    )


def provider_summary(settings: Settings) -> dict[str, Any]:
    """Return a secret-free summary of the model and knowledge-graph configuration."""
    return {
        "provider": "openrouter",
        "base_url": settings.openrouter_base_url,
        "llm_model": settings.openrouter_llm_model,
        "keyword_llm_model": settings.keyword_llm_model,
        "kg_embedding_model": settings.kg_embedding_model,
        "kg_embedding_dim": settings.kg_embedding_dim,
        "kg_working_dir": str(settings.kg_working_dir),
        "kg_query_mode": settings.kg_query_mode,
    }
