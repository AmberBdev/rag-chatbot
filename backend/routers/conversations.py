"""Conversation CRUD endpoints (persisted via ConversationStore)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.deps import get_state
from backend.schemas import (
    ConversationOut,
    ConversationSummaryOut,
    CreateConversationIn,
    RenameConversationIn,
)
from backend.state import AppState
from rag.conversations import Conversation

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def _summary(conv: Conversation) -> ConversationSummaryOut:
    return ConversationSummaryOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        message_count=len(conv.messages),
    )


def _detail(state: AppState, conv: Conversation) -> ConversationOut:
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=conv.messages,
        turn_count=state.memory.turn_count(conv.id),
        max_turns=state.settings.max_history_turns,
    )


@router.get("", response_model=list[ConversationSummaryOut])
def list_conversations(state: AppState = Depends(get_state)) -> list[ConversationSummaryOut]:
    return [_summary(c) for c in state.conversations.list_conversations()]


@router.post("", response_model=ConversationOut, status_code=201)
def create_conversation(
    payload: CreateConversationIn | None = None,
    state: AppState = Depends(get_state),
) -> ConversationOut:
    title = (payload.title if payload else None) or "Cuộc trò chuyện mới"
    with state.lock:
        conv = state.conversations.create(title)
    return _detail(state, conv)


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(
    conversation_id: str,
    state: AppState = Depends(get_state),
) -> ConversationOut:
    conv = state.conversations.get(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    state.sync_memory(conversation_id)
    return _detail(state, conv)


@router.patch("/{conversation_id}", response_model=ConversationOut)
def rename_conversation(
    conversation_id: str,
    payload: RenameConversationIn,
    state: AppState = Depends(get_state),
) -> ConversationOut:
    with state.lock:
        conv = state.conversations.rename(conversation_id, payload.title)
    if conv is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return _detail(state, conv)


@router.delete("/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    state: AppState = Depends(get_state),
) -> dict[str, bool]:
    with state.lock:
        deleted = state.conversations.delete(conversation_id)
        if deleted:
            state.memory.clear(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return {"ok": True}


@router.post("/{conversation_id}/messages/clear", response_model=ConversationOut)
def clear_messages(
    conversation_id: str,
    state: AppState = Depends(get_state),
) -> ConversationOut:
    with state.lock:
        conv = state.conversations.clear_messages(conversation_id)
        if conv is not None:
            state.memory.clear(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return _detail(state, conv)
