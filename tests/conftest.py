"""Shared fixtures and fakes for offline tests (no network, no real graph)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rag.config import Settings

# Clear every Settings env var so tests are unaffected by the developer shell
# (``Settings(_env_file=None)`` disables only the .env *file* source).
_SETTINGS_ENV_KEYS = [name.upper() for name in Settings.model_fields] + ["PDF_DIR"]


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch):
    for key in _SETTINGS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Hermetic settings rooted in ``tmp_path``."""
    values: dict[str, Any] = {
        "_env_file": None,
        "openrouter_api_key": "sk-or-test-key-1234567890",
        "kg_working_dir": tmp_path / "kg",
        "docs_dir": tmp_path / "docs",
        "conversations_file": tmp_path / "conversations.json",
        "frontend_dir": tmp_path / "no-frontend",
        "max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def sample_query_result() -> dict[str, Any]:
    """A LightRAG ``aquery_data`` success payload."""
    return {
        "status": "success",
        "message": "Query processed successfully",
        "data": {
            "entities": [
                {
                    "entity_name": "Vancomycin",
                    "entity_type": "drug",
                    "description": "Kháng sinh glycopeptid.<SEP>Dùng cho MRSA.",
                    "file_path": "Dược thư.md<SEP>Khác.md",
                },
                {
                    "entity_name": "MRSA",
                    "entity_type": "bacteria",
                    "description": "Tụ cầu kháng methicillin.",
                },
            ],
            "relationships": [
                {
                    "src_id": "Vancomycin",
                    "tgt_id": "MRSA",
                    "description": "Vancomycin điều trị nhiễm MRSA.",
                    "keywords": "điều trị",
                    "weight": 2.0,
                    "file_path": "Dược thư.md",
                }
            ],
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "content": "## Trang 12\n\nVancomycin dùng điều trị nhiễm khuẩn do MRSA.",
                    "file_path": "Dược thư.md",
                    "reference_id": "1",
                },
                {
                    "chunk_id": "chunk-2",
                    "content": "Liều vancomycin 15 mg/kg mỗi 12 giờ.",
                    "file_path": "Dược thư.md",
                    "reference_id": "1",
                },
                {"chunk_id": "chunk-3", "content": "   ", "file_path": "Rỗng.md"},
            ],
            "references": [{"reference_id": "1", "file_path": "Dược thư.md"}],
        },
        "metadata": {
            "query_mode": "mix",
            "keywords": {"high_level": ["kháng sinh"], "low_level": ["vancomycin"]},
        },
    }


class FakeKGBackend:
    """Stands in for :class:`rag.kg.engine.KGEngine` in retriever/chain tests."""

    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.result = result if result is not None else sample_query_result()
        self.chunk_pages = {
            "chunk-1": {"start_page": 12, "end_page": 12},
            "chunk-2": {"start_page": 12, "end_page": 13},
        }
        self.calls: list[tuple[str, str | None, int | None]] = []

    def query_data(
        self, query: str, *, mode: str | None = None, chunk_top_k: int | None = None
    ) -> dict[str, Any]:
        self.calls.append((query, mode, chunk_top_k))
        return self.result
