"""Logging setup with API-key redaction."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERN = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z\-_]{20,})"
)


def redact_secrets(text: str) -> str:
    """Mask API keys that may appear in ``text``."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class _SecretRedactingFilter(logging.Filter):
    """Mask API keys if they accidentally appear in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            args = record.args if isinstance(record.args, tuple) else (record.args,)
            redacted = tuple(redact_secrets(a) if isinstance(a, str) else a for a in args)
            record.args = redacted if isinstance(record.args, tuple) else redacted[0]
        return True


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure the root logger and return the ``rag`` package logger."""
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
