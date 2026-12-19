"""KGEngine lifecycle and event-loop bridging (LightRAG replaced by a fake)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import make_settings

from rag.kg.engine import REQUIRED_STORAGE_FILES, KGEngine, KGError, KGNotReadyError


class _FakeChunks:
    async def get_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        return {"content": f"text of {chunk_id}"} if chunk_id == "c1" else None


class _FakeRag:
    def __init__(self) -> None:
        self.text_chunks = _FakeChunks()
        self.loop_threads: set[str] = set()
        self.finalized = False

    async def aquery_data(self, query: str, param: Any) -> dict[str, Any]:
        self.loop_threads.add(threading.current_thread().name)
        if query == "slow":
            await asyncio.sleep(5)
        if query == "boom":
            raise RuntimeError("provider down")
        return {"status": "success", "data": {}, "param": param}

    async def finalize_storages(self) -> None:
        self.finalized = True


def _storage(tmp_path: Path) -> Path:
    kg = tmp_path / "kg"
    kg.mkdir()
    for name in REQUIRED_STORAGE_FILES:
        (kg / name).write_text("{}", encoding="utf-8")
    return kg


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KGEngine:
    _storage(tmp_path)
    eng = KGEngine(make_settings(tmp_path, request_timeout=5))
    fake = _FakeRag()

    async def _create() -> _FakeRag:
        return fake

    monkeypatch.setattr(eng, "_create_rag", _create)
    eng.start()
    yield eng
    eng.close()
    assert fake.finalized


def test_missing_storage_raises_not_ready(tmp_path: Path) -> None:
    eng = KGEngine(make_settings(tmp_path))
    with pytest.raises(KGNotReadyError, match="thiếu"):
        eng.start()
    assert isinstance(eng.start_error, KGNotReadyError)
    with pytest.raises(KGNotReadyError):
        eng.query_data("x")


def test_missing_api_key_fails_start(tmp_path: Path) -> None:
    _storage(tmp_path)
    eng = KGEngine(make_settings(tmp_path, openrouter_api_key=None))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        eng.start()


def test_queries_run_on_the_dedicated_loop_thread(engine: KGEngine) -> None:
    results: list[dict[str, Any]] = []
    workers = [
        threading.Thread(target=lambda: results.append(engine.query_data("q", mode="local")))
        for _ in range(3)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert len(results) == 3
    assert results[0]["param"].mode == "local"
    assert results[0]["param"].chunk_top_k == engine.settings.kg_chunk_top_k
    assert engine._rag.loop_threads == {"lightrag-loop"}


def test_errors_are_wrapped_and_chunks_resolved(engine: KGEngine) -> None:
    with pytest.raises(KGError, match="provider down"):
        engine.query_data("boom")
    assert engine.get_chunk("c1") == {"content": "text of c1"}
    assert engine.get_chunk("nope") is None
    assert engine.ready


class _FakeGraph:
    def number_of_nodes(self) -> int:
        return 7

    def number_of_edges(self) -> int:
        return 9


class _FakeDocStatus:
    """Paginates like LightRAG (page_size capped at 200)."""

    def __init__(self, count: int) -> None:
        self.docs = [
            (f"doc-{i}", type("S", (), {"file_path": f"f{i}.md", "chunks_count": 2})())
            for i in range(count)
        ]

    async def get_docs_paginated(self, *, page: int, page_size: int) -> tuple[list, int]:
        start = (page - 1) * page_size
        return self.docs[start : start + page_size], len(self.docs)


def test_stats_reads_every_page_of_documents() -> None:
    rag = type("R", (), {})()

    async def _get_graph() -> _FakeGraph:
        return _FakeGraph()

    rag.chunk_entity_relation_graph = type("G", (), {"_get_graph": staticmethod(_get_graph)})()
    rag.doc_status = _FakeDocStatus(450)
    stats = asyncio.run(KGEngine._collect_stats(rag))
    assert stats["doc_count"] == 450
    assert stats["chunk_count"] == 900
    assert len(stats["files"]) == 450
    assert (stats["entity_count"], stats["relation_count"]) == (7, 9)
