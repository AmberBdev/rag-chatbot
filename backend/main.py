"""FastAPI application entrypoint.

Run with either:
    uv run rag-serve
    uv run uvicorn backend.main:create_app --factory --port 8000   (one worker only)

Serves the JSON/SSE API under ``/api`` and the static frontend from
``frontend/`` at ``/``. The knowledge graph (~4 GB RAM once loaded) is loaded
once per process in the background at startup, so run exactly one worker.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routers import chat, conversations, documents, graph, meta
from backend.state import AppState
from rag.config import Settings
from rag.log import setup_logging

logger = logging.getLogger("rag.api")


def create_app(
    settings: Settings | None = None,
    state: AppState | None = None,
    *,
    load_engine: bool = True,
) -> FastAPI:
    """Build the FastAPI app (factory so tests can inject settings/state)."""
    if state is None:
        state = AppState(settings or Settings())

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if load_engine:
            state.start_engine(background=True)
        yield
        await run_in_threadpool(state.shutdown)

    app = FastAPI(title="Knowledge-Graph RAG Chatbot API", version="0.2.0", lifespan=lifespan)
    app.state.rag_state = state

    # The bundled frontend is served from the same origin and needs no CORS.
    # Opening the API to other origins would let any web page the user visits
    # spend the configured OpenRouter key, so it is opt-in (API_CORS_ORIGINS).
    if state.settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=state.settings.api_cors_origins,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Content-Type"],
        )

    app.include_router(meta.router)
    app.include_router(conversations.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(graph.router)

    frontend_dir = Path(state.settings.frontend_dir)
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    else:
        logger.warning("Thư mục frontend '%s' không tồn tại; chỉ phục vụ API.", frontend_dir)

    return app


def main() -> None:
    """Console-script entrypoint (``rag-serve``)."""
    settings = Settings()
    setup_logging(settings.log_level)
    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port, workers=1)


if __name__ == "__main__":
    main()
