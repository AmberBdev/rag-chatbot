"""Unit and integration tests for Phase 4 (RAG chain, 5-turn memory, citations, streaming)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult

from rag.chain import RAGChatbot
from rag.citations import extract_citations, format_citations_markdown, format_context
from rag.config import Settings
from rag.ingestion import ingest_pdfs
from rag.memory import MemoryStore, SlidingWindowChatHistory
from rag.prompts import NOT_FOUND_MESSAGE


class _RecordingFakeChatModel(GenericFakeChatModel):
    """Fake chat model that records every prompt message list it receives."""

    recorded_prompts: list[list[BaseMessage]] = []

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_prompts.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _create_sample_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    pages = [
        "Page 1: WAFFLED is a technique exploiting HTTP parsing discrepancies in Web Application Firewalls.",
        "Page 2: CRYSTALS-Kyber is a NIST standardized post-quantum key encapsulation mechanism.",
        "Page 3: Harvest Now Decrypt Later (HNDL) describes adversaries storing encrypted traffic today.",
    ]
    for content in pages:
        p = doc.new_page()
        p.insert_text((72, 72), content, fontsize=11)
    doc.save(path)
    doc.close()


def test_memory_sliding_window_7_turns_keeps_only_last_5() -> None:
    history = SlidingWindowChatHistory(max_turns=5, max_tokens=5000)
    for i in range(1, 8):
        history.add_turn(f"Question {i}", f"Answer {i}")

    assert history.turn_count == 5
    assert len(history.messages) == 10
    contents = [m.content for m in history.messages]
    assert "Question 1" not in contents
    assert "Question 2" not in contents
    assert "Question 3" in contents
    assert "Question 7" in contents


def test_memory_session_isolation_and_clear() -> None:
    store = MemoryStore(max_turns=5)
    store.get_history("sess_a").add_turn("Q_A1", "A_A1")
    store.get_history("sess_b").add_turn("Q_B1", "A_B1")

    assert store.turn_count("sess_a") == 1
    assert store.turn_count("sess_b") == 1
    assert store.get_history("sess_a").messages[0].content == "Q_A1"
    assert store.get_history("sess_b").messages[0].content == "Q_B1"

    store.clear("sess_a")
    assert store.turn_count("sess_a") == 0
    assert store.turn_count("sess_b") == 1


def test_citations_deduplication_and_snippet_limit() -> None:
    long_text = "A" * 350
    docs = [
        Document(page_content=long_text, metadata={"source": "a.pdf", "rel_path": "a.pdf", "page": 2}),
        Document(page_content="Second chunk same page", metadata={"source": "a.pdf", "rel_path": "a.pdf", "page": 2}),
        Document(page_content="Another page", metadata={"source": "b.pdf", "rel_path": "b.pdf", "page": 5}),
    ]
    cits = extract_citations(docs, max_snippet_chars=200)
    assert len(cits) == 2
    assert cits[0].source == "a.pdf" and cits[0].page == 2
    assert len(cits[0].snippet) <= 200
    assert cits[1].source == "b.pdf" and cits[1].page == 5

    md = format_citations_markdown(cits)
    assert "[a.pdf – trang 2]" in md
    assert "[b.pdf – trang 5]" in md
    ctx = format_context(docs)
    assert "[a.pdf, trang 2]" in ctx


def test_rag_chain_integration_7_turns_memory_eviction_and_citations(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    vs_dir = tmp_path / "vs"
    _create_sample_pdf(pdf_dir / "sample.pdf")

    settings = Settings(
        _env_file=None,
        mode="local",
        pdf_dir=pdf_dir,
        vectorstore_dir=vs_dir,
        max_history_turns=5,
        top_k=3,
        min_relevance_score=0.0,
        max_retries=0,
    )
    fake_emb = FakeEmbeddings(size=32)
    ingest_pdfs(settings, embeddings=fake_emb)

    # Turn 1 has no history -> 1 LLM call (QA).
    # Turns 2..7 each have history -> 2 LLM calls (rewrite + QA).
    # Total = 1 + 6 * 2 = 13 responses.
    responses = [AIMessage(content="WAFFLED exploits HTTP parsing discrepancies.")]
    for i in range(2, 8):
        responses.append(AIMessage(content=f"Standalone question {i} about CRYSTALS-Kyber"))
        responses.append(AIMessage(content=f"Answer {i} from document."))

    fake_llm = _RecordingFakeChatModel(messages=iter(responses), recorded_prompts=[])
    bot = RAGChatbot(settings, llm=fake_llm, embeddings=fake_emb, retrieval_mode="hybrid")

    r1 = bot.ask("What is WAFFLED?", session_id="s1")
    assert "WAFFLED" in r1.answer
    assert r1.turn_count == 1
    assert any(c.source == "sample.pdf" and c.page == 1 for c in r1.citations)

    for i in range(2, 8):
        resp = bot.ask(f"Follow-up {i}?", session_id="s1")
        assert resp.turn_count == min(i, 5)

    # At turn 7, the QA prompt sent to LLM had history from turns 2..6 (before adding turn 7),
    # and after turn 7 memory holds turns 3..7 (5 turns max).
    final_history = [m.content for m in bot.memory.get_history("s1").messages]
    assert len(final_history) == 10
    assert "What is WAFFLED?" not in final_history
    assert "Follow-up 2?" not in final_history
    assert "Follow-up 3?" in final_history
    assert "Follow-up 7?" in final_history

    # Check the last prompt passed to LLM did not contain turn 1 ("What is WAFFLED?").
    last_prompt_texts = [str(m.content) for m in fake_llm.recorded_prompts[-1]]
    assert "What is WAFFLED?" not in last_prompt_texts


def test_rag_chain_out_of_scope_refusal_and_streaming(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    vs_dir = tmp_path / "vs"
    _create_sample_pdf(pdf_dir / "sample.pdf")

    settings = Settings(
        _env_file=None,
        mode="local",
        pdf_dir=pdf_dir,
        vectorstore_dir=vs_dir,
        max_retries=0,
    )
    fake_emb = FakeEmbeddings(size=32)
    ingest_pdfs(settings, embeddings=fake_emb)

    fake_llm = _RecordingFakeChatModel(
        messages=iter([AIMessage(content=NOT_FOUND_MESSAGE)]),
        recorded_prompts=[],
    )
    bot = RAGChatbot(settings, llm=fake_llm, embeddings=fake_emb, retrieval_mode="keyword")

    tokens: list[str] = []
    final_resp = None
    for event in bot.stream("Ai vô địch World Cup 2050?", session_id="stream_sess"):
        if event.type == "token":
            tokens.append(event.token)
        elif event.type == "done":
            final_resp = event.response

    assert final_resp is not None
    assert final_resp.answer == NOT_FOUND_MESSAGE
    assert "".join(tokens).strip() == NOT_FOUND_MESSAGE
    assert bot.turn_count("stream_sess") == 1
