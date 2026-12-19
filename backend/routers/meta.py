"""Health, public config, and knowledge-graph status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.deps import get_state
from backend.schemas import ConfigOut, StatusOut
from backend.state import AppState
from rag.config import QUERY_MODES

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/config", response_model=ConfigOut)
def get_config(state: AppState = Depends(get_state)) -> ConfigOut:
    settings = state.settings
    return ConfigOut(
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        llm_model=settings.openrouter_llm_model,
        keyword_llm_model=settings.keyword_llm_model,
        kg_embedding_model=settings.kg_embedding_model,
        retrieval_mode=settings.kg_query_mode,
        retrieval_modes=list(QUERY_MODES),
        top_k=settings.kg_chunk_top_k,
        # Boolean only: the secret itself is never exposed to the frontend.
        has_api_key=bool(settings.openrouter_key),
        max_history_turns=settings.max_history_turns,
    )


@router.get("/status", response_model=StatusOut)
def get_status(state: AppState = Depends(get_state)) -> StatusOut:
    return StatusOut(**state.engine_status())
