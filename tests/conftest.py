"""Hermetic Settings for unit tests.

``Settings(_env_file=None)`` disables the .env *file* source but pydantic-settings
still reads process environment variables. Clear every Settings env var so tests
that pass explicit values (or rely on code defaults) are unaffected by whatever
the developer shell exports (e.g. a sourced .env).
"""

from __future__ import annotations

import pytest

from rag.config import Settings

_SETTINGS_ENV_KEYS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch):
    for key in _SETTINGS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield
