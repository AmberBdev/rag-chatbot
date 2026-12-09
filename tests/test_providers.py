"""Unit tests for Settings and provider factories (Phase 1)."""

from __future__ import annotations

import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag.config import Settings
from rag.providers import ProviderError, check_ollama_ready, embedding_id, get_embeddings, get_llm


def test_missing_api_key_raises_clear_error() -> None:
    s = Settings(_env_file=None, mode="api", api_provider="openai", openai_api_key=None)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_llm(s)


def test_missing_google_api_key_raises_clear_error() -> None:
    s = Settings(_env_file=None, mode="api", api_provider="google", google_api_key=None)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        get_embeddings(s)


def test_chunk_overlap_validation() -> None:
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, mode="local", chunk_size=500, chunk_overlap=500)


def test_switch_api_and_local_llm_without_code_change() -> None:
    api_settings = Settings(
        _env_file=None,
        mode="api",
        api_provider="openai",
        openai_api_key="sk-test-fake-key-1234567890",
        api_llm_model="gpt-4o-mini",
    )
    local_settings = Settings(
        _env_file=None,
        mode="local",
        local_backend="ollama",
        local_llm_model="qwen2.5:7b",
    )

    api_llm = get_llm(api_settings)
    local_llm = get_llm(local_settings)

    assert isinstance(api_llm, ChatOpenAI)
    assert isinstance(local_llm, ChatOllama)


def test_switch_api_and_local_embeddings_without_code_change() -> None:
    api_settings = Settings(
        _env_file=None,
        mode="api",
        api_provider="openai",
        openai_api_key="sk-test-fake-key-1234567890",
        api_embedding_model="text-embedding-3-small",
    )
    local_settings = Settings(
        _env_file=None,
        mode="local",
        local_backend="ollama",
        local_embedding_model="bge-m3",
    )

    api_emb = get_embeddings(api_settings)
    local_emb = get_embeddings(local_settings)

    assert isinstance(api_emb, OpenAIEmbeddings)
    assert isinstance(local_emb, OllamaEmbeddings)


def test_embedding_id_distinct_per_model_and_chroma_safe() -> None:
    s1 = Settings(
        _env_file=None,
        mode="api",
        api_provider="openai",
        openai_api_key="sk-test-1234567890",
        api_embedding_model="text-embedding-3-small",
    )
    s2 = Settings(
        _env_file=None,
        mode="local",
        local_backend="ollama",
        local_embedding_model="BAAI/bge-m3",
    )
    id1 = embedding_id(s1)
    id2 = embedding_id(s2)

    assert id1 != id2
    assert id1 == "api_openai_text-embedding-3-small"
    assert id2 == "local_ollama_BAAI_bge-m3"
    assert 3 <= len(id1) <= 63
    assert 3 <= len(id2) <= 63


def test_check_ollama_ready_reports_friendly_error_when_unreachable() -> None:
    with pytest.raises(ProviderError, match="ollama serve"):
        check_ollama_ready("http://127.0.0.1:19999", "qwen2.5:7b", timeout=0.5)


def test_gemini_free_api_defaults_and_key_alias() -> None:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    s = Settings(
        _env_file=None,
        mode="api",
        api_provider="google",
        gemini_api_key="AIzaSyFakeGeminiKeyForUnitTesting123456",
    )
    assert s.api_llm_model == "gemini-3.5-flash-lite"
    assert s.api_embedding_model == "models/gemini-embedding-001"
    assert s.get_secret("google") == "AIzaSyFakeGeminiKeyForUnitTesting123456"
    assert isinstance(get_llm(s), ChatGoogleGenerativeAI)
    assert isinstance(get_embeddings(s), GoogleGenerativeAIEmbeddings)
    assert embedding_id(s) == "api_google_models_gemini-embedding-001"
