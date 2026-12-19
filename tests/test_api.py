"""FastAPI backend tests (offline: fake bot, fake engine, no network)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import make_settings
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.state import AppState
from rag.chain import RAGResponse, StreamEvent
from rag.citations import Citation
from rag.config import Settings
from rag.kg.engine import KGNotReadyError
from rag.kg.models import KGEntity, KGRelation


class _FakeBot:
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
                        source="sach.md",
                        rel_path="sach.md",
                        page=2,
                        end_page=3,
                        snippet="Đoạn trích",
                        chunk_id="c1",
                    )
                ],
                entities=[KGEntity("Vancomycin", "drug", "Kháng sinh " * 100)],
                relations=[KGRelation("Vancomycin", "MRSA", "điều trị", "điều trị")],
                standalone_question=question,
                turn_count=1,
                max_turns=5,
            ),
        )

    def ask(self, question: str, *, session_id: str = "default") -> RAGResponse:
        done = [e for e in self.stream(question, session_id=session_id) if e.type == "done"]
        assert done[0].response is not None
        return done[0].response


class _FakeEngine:
    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.start_error: Exception | None = None
        self.chunk_pages: dict[str, Any] = {}

    def stats(self) -> dict[str, Any]:
        return {
            "doc_count": 2,
            "chunk_count": 10,
            "entity_count": 5,
            "relation_count": 7,
            "files": ["sach.md"],
        }

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return {"content": "Vancomycin là kháng sinh glycopeptid."} if chunk_id == "c1" else None

    def graph_labels(self, query: str = "", *, limit: int = 20) -> list[str]:
        labels = ["Vancomycin", "MRSA", "Vancomycin-resistant Enterococcus"]
        return [label for label in labels if query.lower() in label.lower()][:limit]

    def entities(self, names: list[str]) -> dict[str, dict[str, Any]]:
        known = {"MRSA": {"entity_type": "PATHOGEN", "description": "Tụ cầu<SEP>kháng"}}
        return {n: known[n] for n in names if n in known}

    def subgraph(self, label: str, *, max_depth: int, max_nodes: int) -> Any:
        from lightrag.types import KnowledgeGraph, KnowledgeGraphEdge, KnowledgeGraphNode

        if label not in ("*", "Vancomycin"):
            return KnowledgeGraph()
        props = {"entity_type": "DRUG", "description": "A<SEP>B", "file_path": "a.md<SEP>b.md"}
        return KnowledgeGraph(
            nodes=[
                KnowledgeGraphNode(id="Vancomycin", labels=["Vancomycin"], properties=props),
                KnowledgeGraphNode(id="MRSA", labels=["MRSA"], properties={}),
            ],
            edges=[
                KnowledgeGraphEdge(
                    id="Vancomycin-MRSA",
                    type="DIRECTED",
                    source="Vancomycin",
                    target="MRSA",
                    properties={"weight": "2.0", "keywords": "điều trị"},
                ),
                # Points outside the returned nodes: must be dropped.
                KnowledgeGraphEdge(id="x", type=None, source="MRSA", target="Ghost", properties={}),
            ],
            is_truncated=max_nodes < 3,
        )

    def start(self) -> None:
        raise KGNotReadyError("chưa có dữ liệu")

    def close(self) -> None:
        pass


def _client(tmp_path: Path, *, engine_ready: bool = True, fake_bot: bool = True) -> TestClient:
    settings = make_settings(tmp_path)
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    (settings.docs_dir / "sach.md").write_text(
        "## Trang 2\n\nVancomycin là kháng sinh glycopeptid.\n\n## Trang 3\n\nKết thúc.\n",
        encoding="utf-8",
    )
    state = AppState(
        settings,
        engine=_FakeEngine(ready=engine_ready),  # type: ignore[arg-type]
        bot_builder=(lambda s, _c: _FakeBot(s)) if fake_bot else None,
    )
    return TestClient(create_app(settings, state, load_engine=False))


def _sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    frames = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        frames.append((lines["event"], json.loads(lines["data"])))
    return frames


def test_health_config_and_status(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/health").json() == {"status": "ok"}
    config = client.get("/api/config").json()
    assert config["retrieval_mode"] == "mix"
    assert config["retrieval_modes"] == ["mix", "local", "global", "hybrid", "naive"]
    assert config["has_api_key"] is True
    assert "sk-or" not in json.dumps(config)
    status = client.get("/api/status").json()
    assert status["state"] == "ready"
    assert (status["entity_count"], status["relation_count"]) == (5, 7)


def test_status_reports_missing_storage(tmp_path: Path) -> None:
    status = _client(tmp_path, engine_ready=False).get("/api/status").json()
    assert status["state"] == "missing"
    assert "vdb_chunks.json" in status["detail"]


def test_chat_persists_citations_and_graph(tmp_path: Path) -> None:
    client = _client(tmp_path)
    body = client.post("/api/chat", json={"message": "Vancomycin?"}).json()
    assert body["answer"] == "Xin chào"
    assert body["citations"][0]["end_page"] == 3
    assert body["entities"][0]["name"] == "Vancomycin"
    assert len(body["entities"][0]["description"]) <= 300
    assert body["relations"][0]["target"] == "MRSA"

    conv = client.get(f"/api/conversations/{body['conversation_id']}").json()
    assistant = conv["messages"][1]
    assert assistant["citations"][0]["chunk_id"] == "c1"
    assert assistant["graph"]["relations"][0]["source"] == "Vancomycin"


def test_chat_stream_emits_tokens_then_done(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.post("/api/chat/stream", json={"message": "Xin chào"})
    frames = _sse(response.text)
    assert [kind for kind, _ in frames] == ["token", "token", "done"]
    assert frames[-1][1]["entities"][0]["type"] == "drug"


def test_chat_unknown_conversation_and_kg_not_ready(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert (
        client.post("/api/chat", json={"message": "x", "conversation_id": "nope"}).status_code
        == 404
    )

    not_ready = _client(tmp_path / "b", engine_ready=False, fake_bot=False)
    response = not_ready.post("/api/chat", json={"message": "Vancomycin?"})
    assert response.status_code == 503
    frames = _sse(not_ready.post("/api/chat/stream", json={"message": "x"}).text)
    assert frames[0][0] == "error" and frames[0][1]["status"] == 503


def test_conversation_crud(tmp_path: Path) -> None:
    client = _client(tmp_path)
    conv = client.post("/api/conversations", json={"title": "Thử"}).json()
    assert (
        client.patch(f"/api/conversations/{conv['id']}", json={"title": "Mới"}).json()["title"]
        == "Mới"
    )
    assert len(client.get("/api/conversations").json()) == 1
    assert client.post(f"/api/conversations/{conv['id']}/messages/clear").status_code == 200
    assert client.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}
    assert client.get(f"/api/conversations/{conv['id']}").status_code == 404


def test_preview_uses_chunk_text_from_engine(tmp_path: Path) -> None:
    client = _client(tmp_path)
    data = client.get(
        "/api/documents/preview", params={"rel_path": "sach.md", "page": 2, "chunk_id": "c1"}
    ).json()
    assert data["highlighted"] is True and data["page"] == 2
    assert client.get("/api/documents/preview", params={"rel_path": "../x.md"}).status_code == 400
    assert client.get("/api/documents/preview", params={"rel_path": "none.md"}).status_code == 404


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"retrieval_mode": "global", "top_k": 4}, ("global", 4)),
        ({}, ("mix", 10)),
    ],
)
def test_build_settings_maps_frontend_overrides(
    tmp_path: Path, config: dict[str, Any], expected: tuple[str, int]
) -> None:
    from backend.schemas import ChatConfigIn

    state = AppState(make_settings(tmp_path), engine=_FakeEngine())  # type: ignore[arg-type]
    settings = state.build_settings(ChatConfigIn(**config))
    assert (settings.kg_query_mode, settings.kg_chunk_top_k) == expected


@pytest.mark.parametrize(
    ("origins", "allowed"),
    [([], None), (["http://localhost:5500"], "http://localhost:5500")],
)
def test_cors_is_opt_in(tmp_path: Path, origins: list[str], allowed: str | None) -> None:
    settings = make_settings(tmp_path, api_cors_origins=origins)
    state = AppState(settings, engine=_FakeEngine(), bot_builder=lambda s, _c: _FakeBot(s))  # type: ignore[arg-type]
    client = TestClient(create_app(settings, state, load_engine=False))
    origin = allowed or "https://evil.example"
    resp = client.get("/api/config", headers={"Origin": origin})
    assert resp.headers.get("access-control-allow-origin") == allowed


def test_graph_labels_and_subgraph(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/graph/labels", params={"q": "vanco"}).json() == [
        "Vancomycin",
        "Vancomycin-resistant Enterococcus",
    ]
    graph = client.get("/api/graph/subgraph", params={"label": "Vancomycin", "max_nodes": 2}).json()
    assert graph["label"] == "Vancomycin" and graph["is_truncated"] is True
    vanco = graph["nodes"][0]
    assert (vanco["type"], vanco["description"], vanco["files"], vanco["degree"]) == (
        "drug",
        "A; B",
        ["a.md", "b.md"],
        1,
    )
    assert graph["nodes"][1]["type"] == "other"
    assert [(e["source"], e["target"], e["weight"]) for e in graph["edges"]] == [
        ("Vancomycin", "MRSA", 2.0)
    ]
    assert client.get("/api/graph/subgraph").json()["label"] == "*"

    found = client.get("/api/graph/entities", params={"name": ["MRSA", "Không có"]}).json()
    assert [(n["id"], n["type"], n["description"]) for n in found] == [
        ("MRSA", "pathogen", "Tụ cầu; kháng")
    ]


def test_graph_endpoints_report_missing_entity_and_not_ready(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/graph/subgraph", params={"label": "Không có"}).status_code == 404
    assert client.get("/api/graph/subgraph", params={"max_nodes": 5000}).status_code == 422

    not_ready = _client(tmp_path / "b", engine_ready=False)
    assert not_ready.get("/api/graph/labels").status_code == 503
    assert not_ready.get("/api/graph/subgraph").status_code == 503
