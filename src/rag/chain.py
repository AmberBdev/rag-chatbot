"""Conversational knowledge-graph RAG chatbot.

Pipeline per question: rewrite the follow-up into a standalone query using the
last turns of the conversation, retrieve entities/relations/chunks from the
LightRAG knowledge graph, then answer with the grounded QA prompt (sync or
streamed) and attach page-level citations.

Transient API errors (429, 5xx, timeouts) are retried by the OpenAI client
itself (``MAX_RETRIES``, see :func:`rag.providers.get_llm`), so this module does
not add a second retry layer.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from rag.citations import Citation, extract_citations
from rag.config import Settings
from rag.context import format_context
from rag.kg.models import KGContext, KGEntity, KGRelation
from rag.language import is_refusal, language_instruction, not_found_message
from rag.memory import MemoryStore, SlidingWindowChatHistory
from rag.prompts import build_qa_prompt, build_rewrite_prompt
from rag.providers import get_llm

logger = logging.getLogger("rag.chain")


class ContextRetriever(Protocol):
    """Anything that turns a standalone question into a :class:`KGContext`."""

    def retrieve(self, query: str) -> KGContext: ...


@dataclass
class RAGResponse:
    """Complete result of one chatbot turn."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    entities: list[KGEntity] = field(default_factory=list)
    relations: list[KGRelation] = field(default_factory=list)
    standalone_question: str = ""
    turn_count: int = 0
    max_turns: int = 5


@dataclass
class StreamEvent:
    """Event yielded by :meth:`RAGChatbot.stream` for UI/CLI streaming."""

    type: Literal["token", "done"]
    token: str = ""
    response: RAGResponse | None = None


@dataclass
class _Turn:
    question: str
    history: SlidingWindowChatHistory
    chat_history: list[BaseMessage]
    standalone_question: str
    context: KGContext


def format_history_for_rewrite(
    chat_history: list[BaseMessage], max_chars_per_msg: int = 280
) -> str:
    """Compact plain-text transcript of recent turns for query rewriting."""
    lines: list[str] = []
    for msg in chat_history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        content = " ".join(str(msg.content).split())
        if len(content) > max_chars_per_msg:
            content = content[: max_chars_per_msg - 1].rstrip() + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class RAGChatbot:
    """High-level conversational chatbot over the knowledge graph."""

    def __init__(
        self,
        settings: Settings,
        *,
        retriever: ContextRetriever,
        llm: BaseChatModel | None = None,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm if llm is not None else get_llm(settings)
        self.memory = (
            memory_store
            if memory_store is not None
            else MemoryStore(
                max_turns=settings.max_history_turns,
                max_tokens=settings.max_history_tokens,
            )
        )
        self._rewrite_chain = build_rewrite_prompt() | self.llm | StrOutputParser()
        self._qa_chain = build_qa_prompt() | self.llm | StrOutputParser()

    # --- memory helpers --------------------------------------------------------

    def clear_history(self, session_id: str = "default") -> None:
        """Forget remembered turns for a session."""
        self.memory.clear(session_id)

    def turn_count(self, session_id: str = "default") -> int:
        """Number of remembered turns (0..max_history_turns) for a session."""
        return self.memory.turn_count(session_id)

    # --- pipeline steps ----------------------------------------------------------

    def _rewrite_question(self, question: str, chat_history: list[BaseMessage]) -> str:
        """Rewrite a follow-up question into a standalone query when history exists."""
        if not chat_history:
            return question
        try:
            rewritten = self._rewrite_chain.invoke(
                {
                    "history_text": format_history_for_rewrite(chat_history),
                    "question": question,
                }
            ).strip()
        except Exception as exc:
            logger.warning("Rewrite câu hỏi thất bại (%s); dùng câu hỏi gốc.", exc)
            return question
        # Guard against multi-line rambling; keep only the first non-empty line.
        first_line = next((ln.strip() for ln in rewritten.splitlines() if ln.strip()), "")
        return first_line or question

    def _start_turn(self, question: str, session_id: str) -> _Turn:
        question = question.strip()
        history = self.memory.get_history(session_id)
        chat_history = history.get_trimmed_messages()
        standalone = self._rewrite_question(question, chat_history)
        context = self.retriever.retrieve(standalone)
        return _Turn(question, history, chat_history, standalone, context)

    def _qa_payload(self, turn: _Turn) -> dict[str, Any]:
        return {
            "context": format_context(turn.context),
            "language_instruction": language_instruction(turn.question),
            "chat_history": turn.chat_history,
            "question": turn.standalone_question,
        }

    def _finish_turn(self, turn: _Turn, answer: str, *, grounded: bool) -> RAGResponse:
        turn.history.add_turn(turn.question, answer)
        show_sources = grounded and not is_refusal(answer)
        ctx = turn.context
        return RAGResponse(
            answer=answer,
            citations=extract_citations(ctx.chunks) if show_sources else [],
            entities=ctx.entities[: self.settings.kg_display_entities] if show_sources else [],
            relations=ctx.relations[: self.settings.kg_display_relations] if show_sources else [],
            standalone_question=turn.standalone_question,
            turn_count=turn.history.turn_count,
            max_turns=self.settings.max_history_turns,
        )

    # --- public API ---------------------------------------------------------------

    def ask(self, question: str, *, session_id: str = "default") -> RAGResponse:
        """Answer synchronously and update the session memory."""
        turn = self._start_turn(question, session_id)
        if turn.context.is_empty:
            return self._finish_turn(turn, not_found_message(turn.question), grounded=False)
        answer = self._qa_chain.invoke(self._qa_payload(turn)).strip()
        return self._finish_turn(turn, answer, grounded=True)

    def stream(self, question: str, *, session_id: str = "default") -> Iterator[StreamEvent]:
        """Stream answer tokens, then yield one final ``done`` event."""
        turn = self._start_turn(question, session_id)
        if turn.context.is_empty:
            refusal = not_found_message(turn.question)
            yield StreamEvent(type="token", token=refusal)
            yield StreamEvent(
                type="done", response=self._finish_turn(turn, refusal, grounded=False)
            )
            return

        chunks: list[str] = []
        for token in self._qa_chain.stream(self._qa_payload(turn)):
            text = str(token)
            if text:
                chunks.append(text)
                yield StreamEvent(type="token", token=text)

        answer = "".join(chunks).strip()
        yield StreamEvent(type="done", response=self._finish_turn(turn, answer, grounded=True))
