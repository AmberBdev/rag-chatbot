"""Utility helpers for logging, file hashing, Unicode normalization, and secrets redaction."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z\-_]{20,}|sk-ant-[A-Za-z0-9_\-]{10,})"
)


class _SecretRedactingFilter(logging.Filter):
    """Mask API keys if they accidentally appear in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", record.msg)
        if record.args:
            redacted_args = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    redacted_args.append(_SECRET_PATTERN.sub("[REDACTED]", arg))
                else:
                    redacted_args.append(arg)
            record.args = tuple(redacted_args) if isinstance(record.args, tuple) else redacted_args[0]
        return True


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger for the RAG application and return the package logger."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(numeric_level)

    redact_filter = _SecretRedactingFilter()
    for handler in root_logger.handlers:
        if not any(isinstance(f, _SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(redact_filter)

    logger = logging.getLogger("rag")
    logger.setLevel(numeric_level)
    return logger


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(chunk_size):
            hasher.update(data)
    return hasher.hexdigest()


def normalize_nfc(text: str) -> str:
    """Normalize Unicode text to NFC (important for Vietnamese diacritics)."""
    return unicodedata.normalize("NFC", text)


def strip_accents(text: str) -> str:
    """Return accent-stripped lowercase version of text (useful for Vietnamese BM25 recall)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped).lower()


def slugify(value: str) -> str:
    """Convert an arbitrary identifier into a safe collection name slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("_.-")
    return cleaned or "default"
