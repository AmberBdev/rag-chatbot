"""Config and OpenRouter provider tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_settings
from pydantic import ValidationError

from rag.config import Settings
from rag.providers import get_llm, openrouter_headers, provider_summary
from rag.utils import redact_secrets


def test_get_llm_targets_openrouter(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, openrouter_http_referer="https://example.org")
    llm = get_llm(settings)
    assert llm.model_name == "anthropic/claude-haiku-5.5"
    assert str(llm.openai_api_base) == "https://openrouter.ai/api/v1"
    assert openrouter_headers(settings)["HTTP-Referer"] == "https://example.org"


def test_missing_key_is_reported(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, openrouter_api_key="  ")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm(settings)


def test_keyword_model_defaults_to_answer_model(tmp_path: Path) -> None:
    assert make_settings(tmp_path).keyword_llm_model == "anthropic/claude-haiku-5.5"
    custom = make_settings(tmp_path, kg_keyword_llm_model="openai/gpt-5-nano")
    assert custom.keyword_llm_model == "openai/gpt-5-nano"


def test_settings_validation_and_legacy_pdf_dir_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, kg_query_mode="keyword")
    monkeypatch.setenv("PDF_DIR", "legacy_docs")
    assert str(Settings(_env_file=None).docs_dir) == "legacy_docs"


def test_summary_and_logs_never_expose_secrets(tmp_path: Path) -> None:
    summary = provider_summary(make_settings(tmp_path))
    assert summary["kg_embedding_model"] == "perplexity/pplx-embed-v2-context-0.6b"
    assert "sk-or" not in str(summary)
    assert redact_secrets("key=sk-or-v1-abcdefghijklmnop") == "key=[REDACTED]"
