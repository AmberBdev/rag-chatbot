"""Persistent multi-conversation store (JSON file, atomic writes).

The store is shared by concurrent FastAPI threadpool requests, so every read
and write goes through one re-entrant lock.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.memory import MemoryStore

logger = logging.getLogger("rag.conversations")

DEFAULT_CONVERSATION_TITLE = "Cuộc trò chuyện mới"
MAX_AUTO_TITLE_LEN = 45


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _make_auto_title(text: str, max_len: int = MAX_AUTO_TITLE_LEN) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return DEFAULT_CONVERSATION_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


@dataclass
class Conversation:
    """Single chat conversation with metadata and message history."""

    id: str
    title: str = DEFAULT_CONVERSATION_TITLE
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": self.messages,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Conversation:
        now = _now_iso()
        return cls(
            id=str(data["id"]),
            title=str(data.get("title") or DEFAULT_CONVERSATION_TITLE),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
            messages=list(data.get("messages") or []),
        )


class ConversationStore:
    """JSON-backed registry of conversations."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._conversations: dict[str, Conversation] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._conversations = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("conversations", []) if isinstance(raw, dict) else []
            loaded: dict[str, Conversation] = {}
            for item in items:
                if isinstance(item, dict) and item.get("id"):
                    conv = Conversation.from_dict(item)
                    loaded[conv.id] = conv
            self._conversations = loaded
        except Exception as exc:
            logger.warning(
                "Không thể đọc file lịch sử hội thoại %s (%s); khởi tạo mới.", self.path, exc
            )
            self._conversations = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "conversations": [c.to_dict() for c in self.list_conversations()],
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def list_conversations(self) -> list[Conversation]:
        """Return all conversations ordered from most recently updated to oldest."""
        with self._lock:
            return sorted(
                self._conversations.values(),
                key=lambda c: (c.updated_at, c.created_at),
                reverse=True,
            )

    def get(self, conv_id: str) -> Conversation | None:
        with self._lock:
            return self._conversations.get(conv_id)

    def create(self, title: str = DEFAULT_CONVERSATION_TITLE) -> Conversation:
        now = _now_iso()
        conv = Conversation(
            id=uuid.uuid4().hex[:12],
            title=title.strip() or DEFAULT_CONVERSATION_TITLE,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        with self._lock:
            self._conversations[conv.id] = conv
            self._save()
        return conv

    def rename(self, conv_id: str, new_title: str) -> Conversation | None:
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return None
            cleaned = new_title.strip()
            if cleaned:
                conv.title = cleaned
                conv.updated_at = _now_iso()
                self._save()
            return conv

    def delete(self, conv_id: str) -> bool:
        with self._lock:
            if conv_id not in self._conversations:
                return False
            del self._conversations[conv_id]
            self._save()
            return True

    def clear_messages(self, conv_id: str) -> Conversation | None:
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return None
            conv.messages = []
            conv.updated_at = _now_iso()
            self._save()
            return conv

    def append_exchange(
        self,
        conv_id: str,
        question: str,
        answer: str,
        extra: dict[str, Any] | None = None,
    ) -> Conversation | None:
        """Append a user question and its answer together (one write, never half a turn)."""
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return None
            self._add(conv, "user", question, None)
            self._add(conv, "assistant", answer, extra)
            self._save()
            return conv

    @staticmethod
    def _add(conv: Conversation, role: str, content: str, extra: dict[str, Any] | None) -> None:
        msg: dict[str, Any] = {"role": role, "content": content}
        msg.update({key: value for key, value in (extra or {}).items() if value})
        if role == "user" and conv.title == DEFAULT_CONVERSATION_TITLE:
            conv.title = _make_auto_title(content)
        conv.messages.append(msg)
        conv.updated_at = _now_iso()

    def sync_memory(self, conv_id: str, memory_store: MemoryStore) -> None:
        """Hydrate in-memory sliding-window chat history from persisted messages if needed."""
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return
            history = memory_store.get_history(conv_id)
            if history.messages or not conv.messages:
                return

            # Rebuild Q&A pairs in order; SlidingWindowChatHistory trims automatically.
            pending_user: str | None = None
            for msg in conv.messages:
                role = msg.get("role")
                content = str(msg.get("content") or "")
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    history.add_turn(pending_user, content)
                    pending_user = None
