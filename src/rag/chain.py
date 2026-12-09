"""LCEL RAG chain with 5-turn sliding-window memory, question rewriting, streaming, and citations."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterator, Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from tenacity import retry, stop_after_attempt, wait_exponential

from rag.citations import Citation, extract_citations, format_context
from rag.config import Settings
from rag.memory import MemoryStore
from rag.prompts import (
    NOT_FOUND_MESSAGE,
    NOT_FOUND_MESSAGE_EN,
    build_qa_prompt,
    build_rewrite_prompt,
)
from rag.providers import get_embeddings, get_llm
from rag.retriever import build_retriever

logger = logging.getLogger("rag.chain")

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_VI_UNACCENTED_WORDS = frozenset(
    {"khong", "nhung", "trong", "cua", "cho", "voi", "nhu", "the", "nao", "bao", "nhieu", "tai", "lieu", "la", "gi"}
)


def _is_vietnamese(text: str) -> bool:
    """Return True if the text appears to be Vietnamese (accented or unaccented)."""
    if _VI_DIACRITIC_RE.search(text):
        return True
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & _VI_UNACCENTED_WORDS) >= 2


def _select_not_found_message(question: str) -> str:
    """Return Vietnamese or English not-found message matching the user's question language."""
    return NOT_FOUND_MESSAGE if _is_vietnamese(question) else NOT_FOUND_MESSAGE_EN


def _language_instruction(question: str) -> str:
    """Return an explicit positive language instruction for the QA prompt."""
    if _is_vietnamese(question):
        return "Luôn trả lời hoàn toàn bằng tiếng Việt tự nhiên, chuẩn dấu và chính tả."
    return "Always answer strictly in clear, natural English."


def _format_history_for_rewrite(chat_history: list[BaseMessage], max_chars_per_msg: int = 280) -> str:
    """Format recent chat history into a compact plain-text transcript for query rewriting."""
    lines: list[str] = []
    for msg in chat_history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        content = " ".join(str(msg.content).split())
        if len(content) > max_chars_per_msg:
            content = content[: max_chars_per_msg - 1].rstrip() + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


@dataclass
class RAGResponse:
    """Complete result returned by RAGChatbot.ask()."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    standalone_question: str = ""
    retrieved_docs: list[Document] = field(default_factory=list)
    turn_count: int = 0
    max_turns: int = 5


@dataclass
class StreamEvent:
    """Event yielded by RAGChatbot.stream() for UI/CLI streaming."""

    type: Literal["token", "done"]
    token: str = ""
    response: RAGResponse | None = None


class RAGChatbot:
    """High-level conversational RAG chatbot supporting API and Local modes."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: BaseChatModel | None = None,
        retriever: BaseRetriever | None = None,
        embeddings: Embeddings | None = None,
        memory_store: MemoryStore | None = None,
        retrieval_mode: Literal["hybrid", "semantic", "keyword"] | None = None,
        source_filter: str | None = None,
        check_local: bool = False,
    ) -> None:
        self.settings = settings
        self.llm = llm if llm is not None else get_llm(settings, check_local=check_local)
        if retriever is not None:
            self.retriever = retriever
        else:
            emb = embeddings if embeddings is not None else get_embeddings(settings, check_local=check_local)
            self.retriever = build_retriever(
                settings,
                embeddings=emb,
                retrieval_mode=retrieval_mode,
                source_filter=source_filter,
            )

        self.memory = memory_store if memory_store is not None else MemoryStore(
            max_turns=settings.max_history_turns,
            max_tokens=settings.max_history_tokens,
        )
        self._rewrite_chain = build_rewrite_prompt() | self.llm | StrOutputParser()
        self._qa_chain = build_qa_prompt() | self.llm | StrOutputParser()

    def _invoke_with_retry(self, chain, payload: dict) -> str:
        @retry(
            stop=stop_after_attempt(max(1, self.settings.max_retries + 1)),
            wait=wait_exponential(multiplier=1, min=1, max=16),
            reraise=True,
        )
        def _call() -> str:
            return str(chain.invoke(payload))

        return _call()

    def _rewrite_question(self, question: str, chat_history: list[BaseMessage]) -> str:
        """Rewrite a follow-up question into a standalone query when history is present."""
        if not chat_history:
            return question
        try:
            history_text = _format_history_for_rewrite(chat_history)
            rewritten = self._invoke_with_retry(
                self._rewrite_chain,
                {"history_text": history_text, "question": question},
            ).strip()
            # Guard against multi-line rambling; keep only the first non-empty line.
            first_line = next((ln.strip() for ln in rewritten.splitlines() if ln.strip()), "")
            return first_line or question
        except Exception as exc:
            logger.warning("Rewrite câu hỏi thất bại (%s); dùng câu hỏi gốc.", exc)
            return question

    def clear_history(self, session_id: str = "default") -> None:
        """Clear remembered conversation turns for the given session."""
        self.memory.clear(session_id)

    def turn_count(self, session_id: str = "default") -> int:
        """Return number of remembered turns (0..max_history_turns) for a session."""
        return self.memory.turn_count(session_id)

    def ask(self, question: str, *, session_id: str = "default") -> RAGResponse:
        """Answer a user question synchronously and update the 5-turn session memory."""
        question = question.strip()
        history_obj = self.memory.get_history(session_id)
        chat_history = history_obj.get_trimmed_messages()

        standalone_q = self._rewrite_question(question, chat_history)
        docs = self.retriever.invoke(standalone_q)

        if not docs:
            not_found = _select_not_found_message(question)
            history_obj.add_turn(question, not_found)
            return RAGResponse(
                answer=not_found,
                citations=[],
                standalone_question=standalone_q,
                retrieved_docs=[],
                turn_count=history_obj.turn_count,
                max_turns=self.settings.max_history_turns,
            )

        context = format_context(docs)
        citations = extract_citations(docs)

        answer = self._invoke_with_retry(
            self._qa_chain,
            {
                "context": context,
                "language_instruction": _language_instruction(question),
                "chat_history": chat_history,
                "question": standalone_q,
            },
        ).strip()

        if (
            NOT_FOUND_MESSAGE.lower() in answer.lower()
            or NOT_FOUND_MESSAGE_EN.lower() in answer.lower()
        ):
            citations = []

        history_obj.add_turn(question, answer)

        return RAGResponse(
            answer=answer,
            citations=citations,
            standalone_question=standalone_q,
            retrieved_docs=docs,
            turn_count=history_obj.turn_count,
            max_turns=self.settings.max_history_turns,
        )

    def stream(self, question: str, *, session_id: str = "default") -> Iterator[StreamEvent]:
        """Stream answer tokens incrementally, then yield a final 'done' StreamEvent."""
        question = question.strip()
        history_obj = self.memory.get_history(session_id)
        chat_history = history_obj.get_trimmed_messages()

        standalone_q = self._rewrite_question(question, chat_history)
        docs = self.retriever.invoke(standalone_q)

        if not docs:
            not_found = _select_not_found_message(question)
            yield StreamEvent(type="token", token=not_found)
            history_obj.add_turn(question, not_found)
            yield StreamEvent(
                type="done",
                response=RAGResponse(
                    answer=not_found,
                    citations=[],
                    standalone_question=standalone_q,
                    retrieved_docs=[],
                    turn_count=history_obj.turn_count,
                    max_turns=self.settings.max_history_turns,
                ),
            )
            return

        context = format_context(docs)
        citations = extract_citations(docs)

        payload = {
            "context": context,
            "language_instruction": _language_instruction(question),
            "chat_history": chat_history,
            "question": standalone_q,
        }

        chunks: list[str] = []
        max_attempts = max(1, self.settings.max_retries + 1)
        for attempt in range(1, max_attempts + 1):
            try:
                for token in self._qa_chain.stream(payload):
                    text = str(token)
                    if text:
                        chunks.append(text)
                        yield StreamEvent(type="token", token=text)
                break
            except Exception as exc:
                if chunks or attempt >= max_attempts:
                    raise
                logger.warning(
                    "Stream thất bại trước token đầu (lần %d/%d): %s; thử lại...",
                    attempt,
                    max_attempts,
                    exc,
                )

        answer = "".join(chunks).strip()
        if (
            NOT_FOUND_MESSAGE.lower() in answer.lower()
            or NOT_FOUND_MESSAGE_EN.lower() in answer.lower()
        ):
            citations = []

        history_obj.add_turn(question, answer)

        response = RAGResponse(
            answer=answer,
            citations=citations,
            standalone_question=standalone_q,
            retrieved_docs=docs,
            turn_count=history_obj.turn_count,
            max_turns=self.settings.max_history_turns,
        )
        yield StreamEvent(type="done", response=response)
