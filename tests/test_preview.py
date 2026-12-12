"""Tests for citation preview: markdown rendering, highlight, preview endpoint."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.state import AppState
from rag.config import Settings
from rag.preview import build_preview, find_highlight_span, render_markdown
from rag.providers import embedding_id

DOC_MD = (
    "# Tài liệu mẫu\n\n"
    "## Trang 1\nNội dung trang một về kháng sinh.\n\n"
    "## Trang 2\nCơ chế tác dụng gồm ức chế tổng hợp vách tế bào\n"
    "và ức chế tổng hợp protein. Đoạn văn khác ở trang hai.\n"
)


def test_find_highlight_span_ignores_whitespace() -> None:
    span = find_highlight_span("alpha beta\ngamma delta", "beta gamma")
    assert span == (6, 16)
    assert find_highlight_span("alpha beta", "không tồn tại") is None


def test_render_markdown_escapes_and_formats() -> None:
    html = render_markdown(
        "# Tiêu đề\n\nĐoạn **đậm** và <script>alert(1)</script>.\n\n"
        "- một\n- hai\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<strong>đậm</strong>" in html
    assert "<li>một</li>" in html
    assert "<td>1</td>" in html


@pytest.fixture()
def preview_setup(tmp_path: Path) -> tuple[Settings, Path]:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True)
    (pdf_dir / "doc.md").write_text(DOC_MD, encoding="utf-8")
    settings = Settings(
        _env_file=None,
        pdf_dir=pdf_dir,
        state_dir=tmp_path / "state",
        qdrant_path=tmp_path / "qdrant",
        conversations_file=tmp_path / "conversations.json",
        openrouter_api_key="sk-or-v1-fake-test-key",
    )
    return settings, pdf_dir


def test_build_preview_highlights_cited_snippet(preview_setup: tuple[Settings, Path]) -> None:
    settings, _ = preview_setup
    out = build_preview(
        settings,
        "doc.md",
        page=2,
        snippet="ức chế tổng hợp vách tế bào và ức chế tổng hợp protein.",
    )
    assert out["highlighted"] is True
    assert out["page"] == 2
    assert '<mark class="citation-highlight">' in out["html"]
    assert "ức chế tổng hợp vách tế bào" in out["html"]
    assert "Nội dung trang một" not in out["html"]


def test_build_preview_blocks_path_traversal(preview_setup: tuple[Settings, Path]) -> None:
    settings, _ = preview_setup
    with pytest.raises(ValueError, match="không hợp lệ"):
        build_preview(settings, "../secret.md", page=1)


@pytest.fixture()
def client(preview_setup: tuple[Settings, Path]) -> Iterator[TestClient]:
    settings, _ = preview_setup
    app = create_app(state=AppState(settings))
    with TestClient(app) as test_client:
        yield test_client


def test_preview_endpoint_by_snippet(client: TestClient) -> None:
    resp = client.get(
        "/api/documents/preview",
        params={
            "rel_path": "doc.md",
            "page": 2,
            "snippet": "ức chế tổng hợp vách tế bào và ức chế tổng hợp protein.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "doc.md"
    assert body["format"] == "md"
    assert body["highlighted"] is True
    assert '<mark class="citation-highlight">' in body["html"]


def test_preview_endpoint_resolves_exact_chunk_by_id(
    client: TestClient, preview_setup: tuple[Settings, Path]
) -> None:
    settings, _ = preview_setup
    bm25_path = settings.state_dir / embedding_id(settings) / "bm25_docs.json"
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    bm25_path.write_text(
        json.dumps(
            [
                {
                    "page_content": "ức chế tổng hợp vách tế bào và ức chế tổng hợp protein.",
                    "metadata": {"chunk_id": "doc.md#p2_c0", "page": 2},
                }
            ]
        ),
        encoding="utf-8",
    )
    resp = client.get(
        "/api/documents/preview",
        params={"rel_path": "doc.md", "page": 2, "chunk_id": "doc.md#p2_c0"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["highlighted"] is True
    assert '<mark class="citation-highlight">ức chế tổng hợp vách tế bào' in body["html"]


def test_preview_endpoint_errors(client: TestClient) -> None:
    assert client.get("/api/documents/preview", params={"rel_path": "../x.md"}).status_code == 400
    assert (
        client.get("/api/documents/preview", params={"rel_path": "missing.md"}).status_code == 404
    )
