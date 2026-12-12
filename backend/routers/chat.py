"""Chat endpoints: one-shot JSON and SSE-streamed answers."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.deps import get_state
from backend.schemas import ChatRequestIn, ChatResponseOut, CitationOut
from backend.sse import format_sse
from backend.state import AppState
from rag.chain import RAGResponse
from rag.conversations import Conversation
from rag.providers import ProviderError
from rag.qdrant_store import VectorStoreError, VectorStoreNotReadyError

logger = logging.getLogger("rag.api.chat")

router = APIRouter(prefix="/api", tags=["chat"])


def _prepare(state: AppState, payload: ChatRequestIn) -> tuple[Conversation, object]:
    """Resolve conversation + bot, mapping domain errors to HTTP errors."""
    try:
        conv = state.get_or_create_conversation(payload.conversation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.") from None
    state.sync_memory(conv.id)
    try:
        bot = state.get_bot(payload.config)
    except VectorStoreNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, ProviderError, VectorStoreError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return conv, bot


def _to_out(conversation_id: str, response: RAGResponse) -> ChatResponseOut:
    return ChatResponseOut(
        conversation_id=conversation_id,
        answer=response.answer,
        citations=[
            CitationOut(source=c.source, rel_path=c.rel_path, page=c.page, snippet=c.snippet, chunk_id=c.chunk_id)
            for c in response.citations
        ],
        standalone_question=response.standalone_question,
        turn_count=response.turn_count,
        max_turns=response.max_turns,
    )


def _persist(state: AppState, conversation_id: str, question: str, response: RAGResponse) -> None:
    citations = [
        {
            "source": c.source,
            "rel_path": c.rel_path,
            "page": c.page,
            "snippet": c.snippet,
            "chunk_id": c.chunk_id,
        }
        for c in response.citations
    ]
    with state.lock:
        state.conversations.append_message(conversation_id, "user", question)
        state.conversations.append_message(
            conversation_id, "assistant", response.answer, citations=citations or None
        )


@router.post("/chat", response_model=ChatResponseOut)
def chat(payload: ChatRequestIn, state: AppState = Depends(get_state)) -> ChatResponseOut:
    conv, bot = _prepare(state, payload)
    try:
        response = bot.ask(payload.message, session_id=conv.id)  # type: ignore[attr-defined]
    except VectorStoreNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, ProviderError, VectorStoreError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _persist(state, conv.id, payload.message.strip(), response)
    return _to_out(conv.id, response)


def _stream_events(state: AppState, payload: ChatRequestIn) -> Iterator[str]:
    try:
        conv, bot = _prepare(state, payload)
    except HTTPException as exc:
        yield format_sse("error", {"detail": exc.detail})
        return
    try:
        for event in bot.stream(payload.message, session_id=conv.id):  # type: ignore[attr-defined]
            if event.type == "token":
                yield format_sse("token", {"token": event.token})
            elif event.type == "done" and event.response is not None:
                _persist(state, conv.id, payload.message.strip(), event.response)
                yield format_sse("done", _to_out(conv.id, event.response).model_dump())
    except (ValueError, ProviderError, VectorStoreError) as exc:
        logger.warning("Chat stream lỗi: %s", exc)
        yield format_sse("error", {"detail": str(exc)})
    except Exception as exc:  # noqa: BLE001 - surface any provider failure to the UI
        logger.warning("Chat stream lỗi không mong muốn: %s", exc)
        yield format_sse("error", {"detail": f"Đã xảy ra lỗi khi xử lý câu hỏi: {exc}"})


@router.post("/chat/stream")
def chat_stream(payload: ChatRequestIn, state: AppState = Depends(get_state)) -> StreamingResponse:
    return StreamingResponse(
        _stream_events(state, payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
