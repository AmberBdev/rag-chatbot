"""Unit tests for persistent multi-conversation management."""

from __future__ import annotations

from pathlib import Path

from rag.conversations import DEFAULT_CONVERSATION_TITLE, ConversationStore
from rag.memory import MemoryStore


def test_create_list_rename_delete_conversations(tmp_path: Path) -> None:
    store_path = tmp_path / "conversations.json"
    store = ConversationStore(store_path)

    assert store.list_conversations() == []

    c1 = store.create()
    c2 = store.create("Hội thoại B")
    assert c1.title == DEFAULT_CONVERSATION_TITLE
    assert c2.title == "Hội thoại B"
    assert len(store.list_conversations()) == 2

    renamed = store.rename(c1.id, "  Chủ đề mới  ")
    assert renamed is not None
    assert renamed.title == "Chủ đề mới"

    # Reload from disk to verify persistence
    reloaded = ConversationStore(store_path)
    assert len(reloaded.list_conversations()) == 2
    assert reloaded.get(c1.id) is not None
    assert reloaded.get(c1.id).title == "Chủ đề mới"  # type: ignore[union-attr]

    assert reloaded.delete(c1.id) is True
    assert reloaded.delete("nonexistent") is False
    assert len(reloaded.list_conversations()) == 1


def test_auto_title_and_clear_messages(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "conversations.json")
    conv = store.create()

    long_prompt = "Giải thích chi tiết quy trình đánh giá hiệu năng hệ thống RAG với tài liệu dài"
    store.append_message(conv.id, "user", long_prompt)
    store.append_message(
        conv.id,
        "assistant",
        "Đây là câu trả lời.",
        extra={
            "citations": [{"source": "doc.md", "page": 2, "snippet": "trích đoạn"}],
            "graph": None,
        },
    )

    updated = store.get(conv.id)
    assert updated is not None
    assert updated.title != DEFAULT_CONVERSATION_TITLE
    assert updated.title.endswith("…")
    assert len(updated.messages) == 2
    assert updated.messages[1]["citations"][0]["source"] == "doc.md"
    assert "graph" not in updated.messages[1]

    # Subsequent user message should not overwrite the title
    first_title = updated.title
    store.append_message(conv.id, "user", "Câu hỏi thứ hai")
    assert store.get(conv.id).title == first_title  # type: ignore[union-attr]

    # Clear messages keeps the conversation entry
    store.clear_messages(conv.id)
    assert store.get(conv.id) is not None
    assert store.get(conv.id).messages == []  # type: ignore[union-attr]


def test_sync_memory_hydrates_sliding_window(tmp_path: Path) -> None:
    store_path = tmp_path / "conversations.json"
    store = ConversationStore(store_path)
    conv = store.create("Test memory")

    for i in range(1, 5):
        store.append_message(conv.id, "user", f"Câu hỏi {i}")
        store.append_message(conv.id, "assistant", f"Trả lời {i}")

    # Simulate fresh app restart with new store and memory_store
    reloaded_store = ConversationStore(store_path)
    memory = MemoryStore(max_turns=2, max_tokens=2000)

    reloaded_store.sync_memory(conv.id, memory)
    assert memory.turn_count(conv.id) == 2
    msgs = memory.get_history(conv.id).messages
    assert [m.content for m in msgs] == [
        "Câu hỏi 3",
        "Trả lời 3",
        "Câu hỏi 4",
        "Trả lời 4",
    ]


def test_corrupted_json_recovers_gracefully(tmp_path: Path) -> None:
    store_path = tmp_path / "conversations.json"
    store_path.write_text("{invalid json", encoding="utf-8")

    store = ConversationStore(store_path)
    assert store.list_conversations() == []
    conv = store.create("Khôi phục")
    assert store.get(conv.id) is not None
