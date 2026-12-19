"""Lightweight Vietnamese/English detection for answer language and refusals."""

from __future__ import annotations

import re

from rag.prompts import NOT_FOUND_MESSAGE, NOT_FOUND_MESSAGE_EN

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_VI_UNACCENTED_WORDS = frozenset(
    {
        "khong", "nhung", "trong", "cua", "cho", "voi", "nhu", "the", "nao",
        "bao", "nhieu", "tai", "lieu", "la", "gi", "thuoc", "benh", "dieu", "tri",
    }
)  # fmt: skip


def is_vietnamese(text: str) -> bool:
    """Return True if the text appears to be Vietnamese (accented or unaccented)."""
    if _VI_DIACRITIC_RE.search(text):
        return True
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & _VI_UNACCENTED_WORDS) >= 2


def not_found_message(question: str) -> str:
    """Vietnamese or English refusal matching the question language."""
    return NOT_FOUND_MESSAGE if is_vietnamese(question) else NOT_FOUND_MESSAGE_EN


def language_instruction(question: str) -> str:
    """Explicit answer-language instruction for the QA prompt."""
    if is_vietnamese(question):
        return "Luôn trả lời hoàn toàn bằng tiếng Việt tự nhiên, chuẩn dấu và chính tả."
    return "Always answer strictly in clear, natural English."


def is_refusal(answer: str) -> bool:
    """True when the model answered with the not-found message."""
    lowered = answer.lower()
    return NOT_FOUND_MESSAGE.lower() in lowered or NOT_FOUND_MESSAGE_EN.lower() in lowered
