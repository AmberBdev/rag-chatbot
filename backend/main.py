"""FastAPI application entrypoint.

Run with either:
    uv run rag-serve
    uv run uvicorn backend.main:app --reload --port 8000

Serves the JSON/SSE API under ``/api`` and the static frontend from
``frontend/`` at ``/``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routers import chat, conversations, documents, meta
from backend.state import AppState
from rag.config import Settings
from rag.utils import setup_logging

logger = logging.getLogger("rag.api")


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    """Build the FastAPI app (factory so tests can inject settings/state)."""
    if state is None:
        state = AppState(settings or Settings())

    app = FastAPI(title="RAG PDF Chatbot API", version="0.1.0")
    app.state.rag_state = state

    # Allow the frontend/ folder to be served separately during development
    # (e.g. a static file server on another port). Same-origin use needs no CORS.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(meta.router)
    app.include_router(conversations.router)
    app.include_router(chat.router)
    app.include_router(documents.router)

    frontend_dir = Path(state.settings.frontend_dir)
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    else:
        logger.warning("Thư mục frontend '%s' không tồn tại; chỉ phục vụ API.", frontend_dir)

    return app


app = create_app()


def main() -> None:
    """Console-script entrypoint (`rag-serve`)."""
    settings = Settings()
    setup_logging(settings.log_level)
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
