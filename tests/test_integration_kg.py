"""End-to-end check against the real knowledge graph (opt-in, costs a few cents).

Run with:  RUN_KG_INTEGRATION=1 uv run pytest -m integration -s
Needs data/kg_storage (output of Build-knowledge-graph) and OPENROUTER_API_KEY in .env.
"""

from __future__ import annotations

import os

import pytest

from rag.chain import RAGChatbot
from rag.config import Settings
from rag.kg.engine import KGEngine, missing_storage_files
from rag.kg.retriever import KGRetriever

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine() -> KGEngine:
    if os.getenv("RUN_KG_INTEGRATION") != "1":
        pytest.skip("set RUN_KG_INTEGRATION=1 to run against the real knowledge graph")
    settings = Settings()
    if missing_storage_files(settings.kg_working_dir) or not settings.openrouter_key:
        pytest.skip("knowledge graph or OPENROUTER_API_KEY not available")
    eng = KGEngine(settings)
    eng.start()
    yield eng
    eng.close()


def test_real_graph_answers_with_page_citations(engine: KGEngine) -> None:
    stats = engine.stats()
    assert stats["doc_count"] > 0 and stats["entity_count"] > 0
    assert len(engine.chunk_pages) > 0

    retriever = KGRetriever(engine, mode="mix", chunk_top_k=5)
    bot = RAGChatbot(engine.settings, retriever=retriever)
    response = bot.ask("Cơ chế kháng vancomycin của Enterococcus là gì?")

    assert response.citations, response.answer
    assert any(c.page is not None for c in response.citations)
    assert response.entities
