"""Sliding-window conversation memory retaining the latest N Q&A turns per session."""

from __future__ import annotations

from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def _estimate_tokens(text: str) -> int:
    """Fast token count approximation (works offline without downloading tokenizer tables)."""
    if not text:
        return 0
    # ~3.5-4 chars/token for English, slightly denser for Vietnamese -> conservative /3.5
    return max(1, int(len(text) / 3.5))


class SlidingWindowChatHistory(BaseChatMessageHistory):
    """In-memory chat history enforcing a strict sliding window of `max_turns` Q&A pairs."""

    def __init__(self, max_turns: int = 5, max_tokens: int = 2000) -> None:
        self.max_turns = max(1, max_turns)
        self.max_tokens = max(100, max_tokens)
        self._messages: list[BaseMessage] = []

    @property
    def messages(self) -> list[BaseMessage]:
        return list(self._messages)

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        self._trim()

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        self._messages.extend(messages)
        self._trim()

    def add_turn(self, question: str, answer: str) -> None:
        """Append one complete user/assistant turn and enforce the sliding window."""
        self._messages.append(HumanMessage(content=question))
        self._messages.append(AIMessage(content=answer))
        self._trim()

    def clear(self) -> None:
        self._messages.clear()

    @property
    def turn_count(self) -> int:
        """Number of complete Q&A turns currently retained."""
        return len(self._messages) // 2

    def get_trimmed_messages(self, max_tokens: int | None = None) -> list[BaseMessage]:
        """Return messages trimmed to both max_turns and token budget (keeping newest turns)."""
        budget = max_tokens if max_tokens is not None else self.max_tokens
        max_msgs = self.max_turns * 2
        recent = self._messages[-max_msgs:]

        # Keep whole pairs from the end while within token budget.
        kept: list[BaseMessage] = []
        used_tokens = 0
        idx = len(recent) - 1
        while idx >= 0:
            if idx >= 1 and isinstance(recent[idx], AIMessage) and isinstance(recent[idx - 1], HumanMessage):
                pair = [recent[idx - 1], recent[idx]]
                pair_tokens = sum(_estimate_tokens(str(m.content)) for m in pair)
                if kept and (used_tokens + pair_tokens) > budget:
                    break
                kept = pair + kept
                used_tokens += pair_tokens
                idx -= 2
            else:
                msg = recent[idx]
                msg_tokens = _estimate_tokens(str(msg.content))
                if kept and (used_tokens + msg_tokens) > budget:
                    break
                kept = [msg] + kept
                used_tokens += msg_tokens
                idx -= 1

        return kept

    def _trim(self) -> None:
        max_msgs = self.max_turns * 2
        if len(self._messages) > max_msgs:
            self._messages = self._messages[-max_msgs:]


class MemoryStore:
    """Registry of isolated SlidingWindowChatHistory instances keyed by session_id."""

    def __init__(self, max_turns: int = 5, max_tokens: int = 2000) -> None:
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self._sessions: dict[str, SlidingWindowChatHistory] = {}

    def get_history(self, session_id: str) -> SlidingWindowChatHistory:
        """Return (or create) the history object for a session."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SlidingWindowChatHistory(
                max_turns=self.max_turns,
                max_tokens=self.max_tokens,
            )
        return self._sessions[session_id]

    def clear(self, session_id: str) -> None:
        """Clear all messages for the given session_id."""
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    def clear_all(self) -> None:
        """Clear all sessions."""
        self._sessions.clear()

    def turn_count(self, session_id: str) -> int:
        """Return number of remembered turns for a session."""
        if session_id not in self._sessions:
            return 0
        return self._sessions[session_id].turn_count

    def list_sessions(self) -> list[str]:
        """Return active session IDs."""
        return sorted(self._sessions.keys())
