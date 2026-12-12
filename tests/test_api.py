"""API tests for the FastAPI backend (offline; fake bot, no OpenRouter calls)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.state import AppState
from rag.chain import RAGResponse, StreamEvent
from rag.citations import Citation
from rag.config import Settings
from rag.ingestion import IngestionStats


class _FakeBot:
    """Chat bot stub yielding fixed tokens + a done event with citations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def stream(self, question: str, *, session_id: str = "default") -> Iterator[StreamEvent]:
        yield StreamEvent(type="token", token="Xin ")
        yield StreamEvent(type="token", token="chào")
        yield StreamEvent(
            type="done",
            response=RAGResponse(
                answer="Xin chào",
                citations=[
                    Citation(
                        source="sample.pdf",
                        rel_path="sample.pdf",
                        page=1,
                        snippet="Đoạn trích mẫu",
                    )
                ],
                standalone_question=question,
                turn_count=1,
                max_turns=5,
            ),
        )

    def ask(self, question: str, *, session_id: str = "default") -> RAGResponse:
        for event in self.stream(question, session_id=session_id):
            if event.type == "done":
                assert event.response is not None
                return event.response
        raise AssertionError("fake bot must yield a done event")


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        pdf_dir=tmp_path / "pdfs",
        state_dir=tmp_path / "state",
        qdrant_path=tmp_path / "qdrant",
        conversations_file=tmp_path / "conversations.json",
        **overrides,
    )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = _make_settings(tmp_path, openrouter_api_key="sk-or-v1-fake-test-key")
    state = AppState(
        settings,
        bot_builder=lambda s, cfg: _FakeBot(s),  # type: ignore[return-value]
    )
    app = create_app(state=state)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_config_never_leaks_api_key(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    body = cfg.json()
    assert body["provider"] == "openrouter"
    assert body["has_api_key"] is True
    assert "sk-or-v1-fake-test-key" not in cfg.text


def test_status_endpoint(client: TestClient) -> None:
    resp = client.get("/api/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["collection_id"].startswith("openrouter_")
    assert body["exists"] is False
    assert body["files"] == []


def test_conversation_crud_flow(client: TestClient) -> None:
    created = client.post("/api/conversations", json={})
    assert created.status_code == 201
    conv_id = created.json()["id"]

    listed = client.get("/api/conversations")
    assert listed.status_code == 200
    assert [c["id"] for c in listed.json()] == [conv_id]

    renamed = client.patch(f"/api/conversations/{conv_id}", json={"title": "Tên mới"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Tên mới"

    assert client.get("/api/conversations/does-not-exist").status_code == 404

    deleted = client.delete(f"/api/conversations/{conv_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404


def test_chat_creates_conversation_and_persists_messages(client: TestClient) -> None:
    resp = client.post("/api/chat", json={"message": "WAFFLED là gì?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Xin chào"
    assert body["citations"][0]["source"] == "sample.pdf"
    assert body["citations"][0]["page"] == 1

    detail = client.get(f"/api/conversations/{body['conversation_id']}")
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["citations"][0]["snippet"] == "Đoạn trích mẫu"


def test_chat_stream_sse(client: TestClient) -> None:
    resp = client.post("/api/chat/stream", json={"message": "Xin chào?"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "event: token" in resp.text
    assert "event: done" in resp.text
    assert "Xin chào" in resp.text


def test_chat_missing_api_key_returns_400(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = _make_settings(tmp_path, openrouter_api_key=None)
    app = create_app(settings=settings)
    with TestClient(app) as no_key_client:
        resp = no_key_client.post("/api/chat", json={"message": "hỏi gì đó"})
    assert resp.status_code == 400
    assert "OPENROUTER_API_KEY" in resp.json()["detail"]


def test_upload_pdf_validation(client: TestClient, tmp_path: Path) -> None:
    resp = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("ok.pdf", b"%PDF-1.4 fake content", "application/pdf")),
            ("files", ("bad.pdf", b"not a pdf", "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert [f["name"] for f in body["saved"]] == ["ok.pdf"]
    assert [f["name"] for f in body["rejected"]] == ["bad.pdf"]
    assert (tmp_path / "pdfs" / "uploaded" / "ok.pdf").exists()


def test_ingest_stream_sse(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.routers.documents as documents_module

    def fake_ingest(settings: object, *, reset: bool = False, **kwargs: object) -> IngestionStats:
        callback = kwargs.get("progress_callback")
        if callable(callback):
            callback(1, 1, "sample.pdf")
        return IngestionStats(collection_id="fake-collection", total_files=1, indexed_files=1)

    monkeypatch.setattr(documents_module, "ingest_pdfs", fake_ingest)

    resp = client.post("/api/documents/ingest/stream", json={"reset": False})
    assert resp.status_code == 200
    assert "event: progress" in resp.text
    assert "event: done" in resp.text
    assert "fake-collection" in resp.text


def test_frontend_is_served_at_root(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert 'id="chat-form"' in resp.text
    assert 'src="app.js"' in resp.text
