"""Tests for local Qdrant defaults: Docker server by default, embedded path for tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.embeddings import FakeEmbeddings

from rag.config import QDRANT_DEFAULT_URL, Settings
from rag.qdrant_store import (
    _CLIENT_CACHE,
    get_qdrant_client,
    get_store_stats,
    open_qdrant_store,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_client_cache():
    _CLIENT_CACHE.clear()
    yield
    _CLIENT_CACHE.clear()


def test_qdrant_defaults_to_local_server() -> None:
    settings = Settings(_env_file=None)
    assert QDRANT_DEFAULT_URL == "http://localhost:6333"
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.qdrant_path is None
    assert settings.qdrant_is_server
    assert not settings.qdrant_is_embedded
    assert settings.effective_qdrant_url == "http://localhost:6333"
    assert settings.qdrant_location == "http://localhost:6333"


def test_empty_qdrant_url_falls_back_to_localhost() -> None:
    settings = Settings(_env_file=None, qdrant_url="", qdrant_path=None)
    assert settings.qdrant_url is None
    assert settings.effective_qdrant_url == "http://localhost:6333"
    # Constructing the client is lazy (no connection), so this stays offline.
    client = get_qdrant_client(settings)
    assert client._init_options["url"] == "http://localhost:6333"
    assert client._init_options["path"] is None


def test_qdrant_path_takes_precedence_over_url(tmp_path: Path) -> None:
    qdrant_path = tmp_path / "embedded_qdrant"
    settings = Settings(
        _env_file=None,
        qdrant_url="http://localhost:6333",
        qdrant_path=qdrant_path,
    )
    assert settings.qdrant_is_embedded
    assert settings.qdrant_location == f"path:{qdrant_path}"

    client = get_qdrant_client(settings)
    assert client._init_options["path"] == str(qdrant_path)
    assert client._init_options["url"] is None

    store = open_qdrant_store(settings, embeddings=FakeEmbeddings(size=16))
    assert not store.is_server
    assert not store.is_remote  # deprecated alias stays in sync

    stats = get_store_stats(settings)
    assert stats["qdrant_mode"] == "embedded"
    assert stats["qdrant_location"] == f"path:{qdrant_path}"
    assert stats["qdrant_path"] == str(qdrant_path)
    assert stats["qdrant_url"] is None


def test_docker_compose_defines_local_qdrant() -> None:
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "qdrant/qdrant" in compose
    assert '"6333:6333"' in compose
    assert "data/qdrant_storage:/qdrant/storage" in compose


def test_env_example_defaults_to_localhost_without_cloud() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "QDRANT_URL=http://localhost:6333" in example
    assert "cloud.qdrant.io" not in example
    assert "Qdrant Cloud" not in example
