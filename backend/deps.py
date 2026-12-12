"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from backend.state import AppState


def get_state(request: Request) -> AppState:
    """Return the AppState attached to the FastAPI application."""
    return request.app.state.rag_state
