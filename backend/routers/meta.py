"""Health, public config, and vector-store status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.deps import get_state
from backend.schemas import ConfigOut, StatusOut
from backend.state import AppState
from rag.config import Settings
from rag.qdrant_store import get_store_stats

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/config", response_model=ConfigOut)
def get_config(state: AppState = Depends(get_state)) -> ConfigOut:
    s = state.settings
    return ConfigOut(
        provider="openrouter",
        base_url=s.openrouter_base_url,
        llm_model=s.openrouter_llm_model,
        embedding_model=s.openrouter_embedding_model,
        retrieval_mode=s.retrieval_mode,
        top_k=s.top_k,
        use_rerank=s.use_rerank,
        rerank_model=s.rerank_model,
        # Boolean only — the secret itself is never exposed to the frontend.
        has_api_key=bool(s.openrouter_key),
        max_history_turns=s.max_history_turns,
        max_upload_mb=s.max_upload_mb,
        pdf_dir=str(s.pdf_dir),
    )


@router.get("/status", response_model=StatusOut)
def get_status(
    embedding_model: str | None = None,
    state: AppState = Depends(get_state),
) -> StatusOut:
    # Status only depends on the embedding model (collection id) and paths,
    # so no API key is required here.
    overrides: dict[str, object] = {}
    if embedding_model:
        overrides["openrouter_embedding_model"] = embedding_model
    settings = Settings(**{**state.settings.model_dump(), **overrides})
    stats = get_store_stats(settings)
    return StatusOut(
        collection_id=stats["collection_id"],
        qdrant_location=str(stats.get("qdrant_location", settings.qdrant_location)),
        qdrant_mode=str(stats.get("qdrant_mode", "")),
        exists=stats["exists"],
        bm25_ready=stats["bm25_ready"],
        file_count=stats["file_count"],
        page_count=stats["page_count"],
        chunk_count=stats["chunk_count"],
        files=stats["files"],
        embedding_model=settings.openrouter_embedding_model,
    )
