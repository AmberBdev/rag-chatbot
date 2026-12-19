"""Chatbot pipeline: memory, rewriting, grounded answers, refusals, streaming."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from conftest import FakeKGBackend, make_settings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import PrivateAttr

from rag.chain import RAGChatbot, format_history_for_rewrite
from rag.kg.retriever import KGRetriever
from rag.language import is_vietnamese, not_found_message
from rag.memory import MemoryStore, SlidingWindowChatHistory
from rag.prompts import NOT_FOUND_MESSAGE, NOT_FOUND_MESSAGE_EN


class RecordingChatModel(GenericFakeChatModel):
    """Fake chat model that records the prompts it receives."""

    _prompts: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def prompts(self) -> list[list[BaseMessage]]:
        return self._prompts

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._prompts.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _llm(*answers: str) -> RecordingChatModel:
    return RecordingChatModel(messages=iter([AIMessage(content=a) for a in answers]))


def _bot(
    tmp_path: Path, llm: RecordingChatModel, backend: FakeKGBackend | None = None
) -> RAGChatbot:
    settings = make_settings(tmp_path, kg_display_entities=1)
    retriever = KGRetriever(backend or FakeKGBackend(), mode="mix", chunk_top_k=5)
    return RAGChatbot(settings, retriever=retriever, llm=llm)


def test_memory_sliding_window_keeps_last_turns() -> None:
    history = SlidingWindowChatHistory(max_turns=5, max_tokens=5000)
    for i in range(1, 8):
        history.add_turn(f"Question {i}", f"Answer {i}")
    contents = [m.content for m in history.messages]
    assert history.turn_count == 5
    assert "Question 2" not in contents and "Question 3" in contents


def test_memory_sessions_are_isolated() -> None:
    store = MemoryStore(max_turns=5)
    store.get_history("a").add_turn("Q_A", "A_A")
    store.get_history("b").add_turn("Q_B", "A_B")
    store.clear("a")
    assert (store.turn_count("a"), store.turn_count("b")) == (0, 1)


def test_ask_answers_with_citations_and_graph(tmp_path: Path) -> None:
    llm = _llm("Vancomycin điều trị MRSA.")
    bot = _bot(tmp_path, llm)
    response = bot.ask("Vancomycin dùng để làm gì?", session_id="s1")

    assert response.answer == "Vancomycin điều trị MRSA."
    assert [c.chunk_id for c in response.citations] == ["chunk-1", "chunk-2"]
    assert [e.name for e in response.entities] == ["Vancomycin"]  # display limit = 1
    assert len(response.relations) == 1
    assert response.turn_count == 1
    system_prompt = str(llm.prompts[0][0].content)
    assert "[1] [Dược thư.md, trang 12]" in system_prompt
    assert "Vancomycin → MRSA" in system_prompt


def test_empty_context_refuses_without_calling_llm(tmp_path: Path) -> None:
    llm = _llm()
    backend = FakeKGBackend({"status": "failure", "message": "none", "data": {}})
    bot = _bot(tmp_path, llm, backend)

    response = bot.ask("Thuốc X có tác dụng gì?")
    assert response.answer == NOT_FOUND_MESSAGE
    assert response.citations == [] and response.entities == []
    assert llm.prompts == []
    assert bot.ask("What does drug X do?").answer == NOT_FOUND_MESSAGE_EN


def test_model_refusal_drops_sources(tmp_path: Path) -> None:
    bot = _bot(tmp_path, _llm(NOT_FOUND_MESSAGE))
    response = bot.ask("Câu hỏi ngoài tài liệu?")
    assert response.citations == [] and response.entities == [] and response.relations == []


def test_follow_up_is_rewritten_before_retrieval(tmp_path: Path) -> None:
    backend = FakeKGBackend()
    llm = _llm("Trả lời 1", "Vancomycin có gây độc thận không?", "Trả lời 2")
    bot = _bot(tmp_path, llm, backend)
    bot.ask("Vancomycin là gì?", session_id="s")
    response = bot.ask("nó có gây độc thận không", session_id="s")

    assert response.standalone_question == "Vancomycin có gây độc thận không?"
    assert backend.calls[-1][0] == "Vancomycin có gây độc thận không?"
    assert response.turn_count == 2


def test_stream_yields_tokens_then_done(tmp_path: Path) -> None:
    bot = _bot(tmp_path, _llm("Xin chào bạn"))
    events = list(bot.stream("Vancomycin?", session_id="st"))
    tokens = "".join(e.token for e in events if e.type == "token")
    done = [e for e in events if e.type == "done"]
    assert tokens.strip() == "Xin chào bạn"
    assert len(done) == 1 and done[0].response is not None
    assert done[0].response.answer == "Xin chào bạn"
    assert bot.turn_count("st") == 1


def test_language_helpers() -> None:
    assert is_vietnamese("thuoc nay dieu tri benh gi")
    assert not is_vietnamese("What is vancomycin?")
    assert not_found_message("Thuốc gì?") == NOT_FOUND_MESSAGE
    transcript = format_history_for_rewrite(
        [*SlidingWindowChatHistory().messages, AIMessage(content="x" * 400)]
    )
    assert transcript.startswith("Assistant: ") and transcript.endswith("…")
