"""Chat endpoints: one-shot JSON and SSE-streamed answers."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.deps import get_state
from backend.schemas import (
    ChatRequestIn,
    ChatResponseOut,
    CitationOut,
    EntityOut,
    RelationOut,
)
from backend.sse import format_sse
from backend.state import AppState
from rag.chain import RAGResponse
from rag.conversations import Conversation
from rag.kg.engine import KGError, KGNotReadyError
from rag.utils import redact_secrets

logger = logging.getLogger("rag.api.chat")

router = APIRouter(prefix="/api", tags=["chat"])

_DESCRIPTION_MAX_CHARS = 300


def _short(text: str, limit: int = _DESCRIPTION_MAX_CHARS) -> str:
    compact = " ".join(text.replace("<SEP>", "; ").split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def _http_error(exc: Exception) -> HTTPException:
    """Map domain errors to HTTP errors (503 while the graph loads)."""
    if isinstance(exc, KGNotReadyError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, KGError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def _prepare(state: AppState, payload: ChatRequestIn) -> tuple[Conversation, Any]:
    """Resolve conversation + bot, mapping domain errors to HTTP errors."""
    try:
        conv = state.get_or_create_conversation(payload.conversation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.") from None
    state.sync_memory(conv.id)
    try:
        bot = state.get_bot(payload.config)
    except (ValueError, KGError) as exc:
        raise _http_error(exc) from exc
    return conv, bot


def to_response_out(conversation_id: str, response: RAGResponse) -> ChatResponseOut:
    """Serialize a chatbot response for the API."""
    return ChatResponseOut(
        conversation_id=conversation_id,
        answer=response.answer,
        citations=[
            CitationOut(
                source=c.source,
                rel_path=c.rel_path,
                page=c.page,
                end_page=c.end_page,
                snippet=c.snippet,
                chunk_id=c.chunk_id,
            )
            for c in response.citations
        ],
        entities=[
            EntityOut(name=e.name, type=e.type, description=_short(e.description))
            for e in response.entities
        ],
        relations=[
            RelationOut(
                source=r.source,
                target=r.target,
                description=_short(r.description),
                keywords=_short(r.keywords, 120),
            )
            for r in response.relations
        ],
        standalone_question=response.standalone_question,
        turn_count=response.turn_count,
        max_turns=response.max_turns,
    )


def _persist(state: AppState, out: ChatResponseOut, question: str) -> None:
    graph = {
        "entities": [e.model_dump() for e in out.entities],
        "relations": [r.model_dump() for r in out.relations],
    }
    extra = {
        "citations": [c.model_dump() for c in out.citations],
        "graph": graph if (graph["entities"] or graph["relations"]) else None,
    }
    with state.lock:
        state.conversations.append_message(out.conversation_id, "user", question)
        state.conversations.append_message(
            out.conversation_id, "assistant", out.answer, extra=extra
        )


@router.post("/chat", response_model=ChatResponseOut)
def chat(payload: ChatRequestIn, state: AppState = Depends(get_state)) -> ChatResponseOut:
    conv, bot = _prepare(state, payload)
    try:
        response = bot.ask(payload.message, session_id=conv.id)
    except (ValueError, KGError) as exc:
        raise _http_error(exc) from exc
    out = to_response_out(conv.id, response)
    _persist(state, out, payload.message.strip())
    return out


def _stream_events(state: AppState, payload: ChatRequestIn) -> Iterator[str]:
    try:
        conv, bot = _prepare(state, payload)
    except HTTPException as exc:
        yield format_sse("error", {"detail": exc.detail, "status": exc.status_code})
        return
    try:
        for event in bot.stream(payload.message, session_id=conv.id):
            if event.type == "token":
                yield format_sse("token", {"token": event.token})
            elif event.type == "done" and event.response is not None:
                out = to_response_out(conv.id, event.response)
                _persist(state, out, payload.message.strip())
                yield format_sse("done", out.model_dump())
    except (ValueError, KGError) as exc:
        logger.warning("Chat stream lỗi: %s", exc)
        yield format_sse("error", {"detail": str(exc)})
    except Exception as exc:
        logger.warning("Chat stream lỗi không mong muốn: %s", exc)
        detail = redact_secrets(f"Đã xảy ra lỗi khi xử lý câu hỏi: {exc}")
        yield format_sse("error", {"detail": detail})


@router.post("/chat/stream")
def chat_stream(payload: ChatRequestIn, state: AppState = Depends(get_state)) -> StreamingResponse:
    return StreamingResponse(
        _stream_events(state, payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
