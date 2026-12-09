"""Provider factory for LLM and Embeddings across API and Local modes."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag.config import Settings
from rag.utils import slugify

logger = logging.getLogger("rag.providers")


class ProviderError(RuntimeError):
    """Raised when an LLM or embedding provider is misconfigured or unreachable."""


def embedding_id(settings: Settings) -> str:
    """Return a deterministic Chroma-safe collection identifier for the active embedding model."""
    if settings.mode == "api":
        # Anthropic does not provide a native embedding API; fall back to OpenAI or Google when configured.
        emb_provider = settings.api_provider
        if emb_provider == "anthropic":
            if settings.openai_api_key:
                emb_provider = "openai"
            elif settings.google_api_key:
                emb_provider = "google"
        raw = f"api_{emb_provider}_{settings.api_embedding_model}"
    else:
        raw = f"local_{settings.local_backend}_{settings.local_embedding_model}"

    # Chroma collection names must be 3-63 chars, alphanumeric/underscore/hyphen, start/end alphanumeric.
    cleaned = slugify(raw).replace(".", "_")
    cleaned = cleaned.strip("_-")
    if len(cleaned) < 3:
        cleaned = f"col_{cleaned}"
    return cleaned[:63].rstrip("_-")


def check_ollama_ready(base_url: str, model_name: str, timeout: float = 5.0) -> None:
    """Verify Ollama server is reachable and the requested model has been pulled."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = httpx.get(tags_url, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:
        raise ProviderError(
            f"Không thể kết nối tới Ollama tại {base_url}. "
            "Hãy chắc chắn Ollama đang chạy (`ollama serve`) rồi thử lại."
        ) from exc

    models_data = resp.json().get("models", [])
    installed = {m.get("name", "") for m in models_data}
    installed_base = {name.split(":")[0] for name in installed}

    if model_name not in installed and model_name.split(":")[0] not in installed_base:
        raise ProviderError(
            f"Model '{model_name}' chưa có trên Ollama ({base_url}). "
            f"Hãy chạy lệnh: `ollama pull {model_name}`"
        )


def get_llm(settings: Settings, *, check_local: bool = False) -> BaseChatModel:
    """Instantiate the configured LangChain chat model (lazy-imported)."""
    settings.validate_provider_credentials()

    if settings.mode == "api":
        provider = settings.api_provider
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=settings.api_llm_model,
                api_key=settings.get_secret("openai"),
                temperature=settings.temperature,
                max_tokens=settings.max_output_tokens,
                timeout=settings.request_timeout,
                max_retries=settings.max_retries,
                streaming=True,
            )
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=settings.api_llm_model,
                api_key=settings.get_secret("anthropic"),
                temperature=settings.temperature,
                max_tokens=settings.max_output_tokens,
                timeout=settings.request_timeout,
                max_retries=settings.max_retries,
                streaming=True,
            )
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=settings.api_llm_model,
                google_api_key=settings.get_secret("google"),
                temperature=settings.temperature,
                max_output_tokens=settings.max_output_tokens,
                timeout=settings.request_timeout,
                max_retries=settings.max_retries,
            )
        raise ProviderError(f"Unsupported API_PROVIDER: {provider}")

    # Local mode
    if settings.local_backend == "ollama":
        if check_local:
            check_ollama_ready(settings.ollama_base_url, settings.local_llm_model)
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.local_llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.temperature,
            repeat_penalty=settings.repeat_penalty,
            repeat_last_n=128,
            num_predict=settings.max_output_tokens,
        )

    if settings.local_backend == "huggingface":
        try:
            from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
        except ImportError as exc:
            raise ProviderError(
                "LOCAL_BACKEND=huggingface yêu cầu cài thêm `langchain-huggingface` và `transformers`."
            ) from exc

        pipe = HuggingFacePipeline.from_model_id(
            model_id=settings.local_llm_model,
            task="text-generation",
            pipeline_kwargs={
                "temperature": settings.temperature,
                "max_new_tokens": settings.max_output_tokens,
            },
        )
        return ChatHuggingFace(llm=pipe)

    raise ProviderError(f"Unsupported LOCAL_BACKEND: {settings.local_backend}")


def get_embeddings(settings: Settings, *, check_local: bool = False) -> Embeddings:
    """Instantiate the configured LangChain embeddings model (lazy-imported)."""
    settings.validate_provider_credentials()

    if settings.mode == "api":
        provider = settings.api_provider
        if provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=settings.api_embedding_model,
                api_key=settings.get_secret("openai"),
                timeout=settings.request_timeout,
                max_retries=settings.max_retries,
            )
        if provider == "google":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            return GoogleGenerativeAIEmbeddings(
                model=settings.api_embedding_model,
                google_api_key=settings.get_secret("google"),
            )
        if provider == "anthropic":
            # Anthropic does not offer an embeddings endpoint; use OpenAI or Google key if provided.
            if settings.openai_api_key:
                from langchain_openai import OpenAIEmbeddings

                logger.info("API_PROVIDER=anthropic: sử dụng OpenAIEmbeddings cho vector hóa.")
                return OpenAIEmbeddings(
                    model=settings.api_embedding_model,
                    api_key=settings.get_secret("openai"),
                    timeout=settings.request_timeout,
                    max_retries=settings.max_retries,
                )
            if settings.google_api_key:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                google_emb_model = settings.api_embedding_model
                if google_emb_model.startswith("text-embedding-"):
                    logger.warning(
                        "API_EMBEDDING_MODEL='%s' là model của OpenAI; "
                        "tự động chuyển sang 'models/text-embedding-004' cho Google.",
                        google_emb_model,
                    )
                    google_emb_model = "models/text-embedding-004"
                logger.info("API_PROVIDER=anthropic: sử dụng GoogleGenerativeAIEmbeddings cho vector hóa.")
                return GoogleGenerativeAIEmbeddings(
                    model=google_emb_model,
                    google_api_key=settings.get_secret("google"),
                )
            raise ProviderError(
                "Anthropic không có API embedding riêng. Hãy cung cấp thêm OPENAI_API_KEY "
                "hoặc GOOGLE_API_KEY trong .env, hoặc chuyển sang MODE=local."
            )
        raise ProviderError(f"Unsupported API_PROVIDER: {provider}")

    # Local mode
    if settings.local_backend == "ollama":
        # If the configured embedding model looks like a HuggingFace repo (contains '/'),
        # prefer HuggingFaceEmbeddings when installed, otherwise use OllamaEmbeddings.
        if "/" in settings.local_embedding_model:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings

                return HuggingFaceEmbeddings(
                    model_name=settings.local_embedding_model,
                    encode_kwargs={"normalize_embeddings": True},
                )
            except ImportError:
                logger.warning(
                    "Model '%s' có dạng HuggingFace nhưng chưa cài `langchain-huggingface`; "
                    "thử dùng OllamaEmbeddings.",
                    settings.local_embedding_model,
                )

        if check_local:
            check_ollama_ready(settings.ollama_base_url, settings.local_embedding_model)
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.local_embedding_model,
            base_url=settings.ollama_base_url,
        )

    if settings.local_backend == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ProviderError(
                "LOCAL_BACKEND=huggingface yêu cầu cài thêm `langchain-huggingface` và `sentence-transformers`."
            ) from exc

        return HuggingFaceEmbeddings(
            model_name=settings.local_embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ProviderError(f"Unsupported LOCAL_BACKEND: {settings.local_backend}")


def provider_summary(settings: Settings) -> dict[str, Any]:
    """Return a safe, secret-free summary of the active provider configuration."""
    return {
        "mode": settings.mode,
        "backend": settings.api_provider if settings.mode == "api" else settings.local_backend,
        "llm_model": settings.active_llm_model,
        "embedding_model": settings.active_embedding_model,
        "collection_id": embedding_id(settings),
    }
