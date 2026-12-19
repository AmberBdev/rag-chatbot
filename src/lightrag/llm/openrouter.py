from typing import Any, Union

from collections.abc import AsyncIterator

from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import logger

import numpy as np
import os


# OpenRouter is an OpenAI-compatible API. Point the base URL at OpenRouter and the
# existing OpenAI chat/embeddings drivers work unchanged. OpenRouter serves both
# chat completions and embeddings (POST /api/v1/embeddings). Asymmetric embedding
# models (e.g. perplexity/pplx-embed-v2-*) take an ``input_type`` body field.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _openrouter_api_key() -> str | None:
    return os.getenv("OR_API_KEY") or os.getenv("OPENROUTER_API_KEY")


async def openrouter_complete(
    prompt,
    model: str = "openai/gpt-4o-mini",
    system_prompt=None,
    history_messages=None,
    enable_cot: bool = False,
    keyword_extraction: bool = False,
    entity_extraction: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """OpenRouter chat completion (OpenAI-compatible).

    Defaults to the OpenRouter base URL and reads OR_API_KEY / OPENROUTER_API_KEY
    when no api_key is supplied. ``model`` is the OpenRouter model id, e.g.
    ``google/gemini-2.5-flash`` or ``openai/gpt-4o-mini``.
    """
    if history_messages is None:
        history_messages = []
    kwargs.pop("entity_extraction", None)
    kwargs.pop("hashing_kv", None)
    return await openai_complete_if_cache(
        model,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        base_url=base_url or OPENROUTER_BASE_URL,
        api_key=api_key or _openrouter_api_key(),
        **kwargs,
    )


async def openrouter_embed(
    texts: list[str],
    model: str = "text-embedding-3-small",
    base_url: str | None = None,
    api_key: str | None = None,
    embedding_dim: int | None = None,
    max_token_size: int | None = None,
    client_configs: dict[str, Any] | None = None,
    token_tracker: Any | None = None,
    context: str = "document",
    query_prefix: str | None = None,
    document_prefix: str | None = None,
    input_type: str | None = None,
) -> np.ndarray:
    """OpenRouter/OpenAI-compatible embedding call.

    ``input_type`` is forwarded as the OpenRouter request field of the same
    name (e.g. "query" / "document" for asymmetric models).
    """
    return await openai_embed(
        texts,
        model=model,
        base_url=base_url or OPENROUTER_BASE_URL,
        api_key=api_key or _openrouter_api_key(),
        embedding_dim=embedding_dim,
        max_token_size=max_token_size,
        client_configs=client_configs,
        token_tracker=token_tracker,
        context=context,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        input_type=input_type,
    )


logger.debug("OpenRouter LLM binding loaded (OpenAI-compatible)")
