"""Unit tests for Settings and the OpenRouter provider factory."""

from __future__ import annotations

import pytest
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    OPENROUTER_DEFAULT_EMBEDDING_MODEL,
    OPENROUTER_DEFAULT_LLM_MODEL,
    Settings,
)
from rag.providers import TruncatingEmbeddings, embedding_id, get_embeddings, get_llm

FAKE_KEY = "sk-or-v1-fake-key-for-unit-testing-1234567890"


def test_missing_openrouter_api_key_raises_clear_error() -> None:
    s = Settings(_env_file=None, openrouter_api_key=None)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm(s)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_embeddings(s)


def test_chunk_overlap_validation() -> None:
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=500)


def test_openrouter_defaults() -> None:
    s = Settings(_env_file=None, openrouter_api_key=FAKE_KEY)
    assert s.openrouter_base_url == OPENROUTER_DEFAULT_BASE_URL
    assert s.openrouter_llm_model == OPENROUTER_DEFAULT_LLM_MODEL
    assert s.openrouter_embedding_model == OPENROUTER_DEFAULT_EMBEDDING_MODEL
    assert s.active_llm_model == OPENROUTER_DEFAULT_LLM_MODEL
    assert s.active_embedding_model == OPENROUTER_DEFAULT_EMBEDDING_MODEL
    assert s.openrouter_key == FAKE_KEY


def test_get_llm_uses_openrouter_openai_compatible_client() -> None:
    s = Settings(
        _env_file=None,
        openrouter_api_key=FAKE_KEY,
        openrouter_llm_model="openai/gpt-4o-mini",
    )
    llm = get_llm(s)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "openai/gpt-4o-mini"
    assert llm.openai_api_base == "https://openrouter.ai/api/v1"
    assert llm.default_headers["X-OpenRouter-Title"] == "rag-chatbot"


def test_get_embeddings_uses_openrouter_openai_compatible_client() -> None:
    s = Settings(
        _env_file=None,
        openrouter_api_key=FAKE_KEY,
        openrouter_embedding_model="baai/bge-m3",
    )
    emb = get_embeddings(s)
    assert isinstance(emb, OpenAIEmbeddings)
    assert emb.model == "baai/bge-m3"
    assert emb.openai_api_base == "https://openrouter.ai/api/v1"


def test_embedding_id_distinct_per_model_and_qdrant_safe() -> None:
    s1 = Settings(
        _env_file=None,
        openrouter_api_key=FAKE_KEY,
        openrouter_embedding_model="openai/text-embedding-3-small",
    )
    s2 = Settings(
        _env_file=None,
        openrouter_api_key=FAKE_KEY,
        openrouter_embedding_model="baai/bge-m3",
    )
    id1 = embedding_id(s1)
    id2 = embedding_id(s2)

    assert id1 != id2
    assert id1 == "openrouter_openai_text-embedding-3-small"
    assert id2 == "openrouter_baai_bge-m3"
    assert 3 <= len(id1) <= 63
    assert 3 <= len(id2) <= 63


def test_embedding_id_includes_truncation_dimensions() -> None:
    s = Settings(
        _env_file=None,
        openrouter_embedding_model="qwen/qwen3-embedding-8b",
        embedding_dimensions=1024,
    )
    assert embedding_id(s) == "openrouter_qwen_qwen3-embedding-8b_d1024"


def test_truncating_embeddings_cuts_and_renormalizes() -> None:
    import math

    from langchain_core.embeddings import FakeEmbeddings

    wrapped = TruncatingEmbeddings(delegate=FakeEmbeddings(size=32), dimensions=8)
    query_vec = wrapped.embed_query("kháng sinh viêm phổi")
    assert len(query_vec) == 8
    assert math.isclose(math.sqrt(sum(v * v for v in query_vec)), 1.0, rel_tol=1e-6)
    doc_vecs = wrapped.embed_documents(["một", "hai"])
    assert len(doc_vecs) == 2
    assert all(len(v) == 8 for v in doc_vecs)


def test_get_embeddings_wraps_when_dimensions_configured() -> None:
    s = Settings(
        _env_file=None,
        openrouter_api_key=FAKE_KEY,
        openrouter_embedding_model="qwen/qwen3-embedding-8b",
        embedding_dimensions=1024,
    )
    assert isinstance(get_embeddings(s), TruncatingEmbeddings)
