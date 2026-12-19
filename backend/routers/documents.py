"""Document endpoints: citation preview of the source Markdown files."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.deps import get_state
from backend.schemas import DocumentPreviewOut
from backend.state import AppState
from rag.kg.engine import KGError
from rag.preview import build_preview

logger = logging.getLogger("rag.api.documents")

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("/preview", response_model=DocumentPreviewOut)
def document_preview(
    rel_path: str = Query(min_length=1, max_length=500),
    page: int | None = Query(default=None, ge=1),
    end_page: int | None = Query(default=None, ge=1),
    chunk_id: str | None = Query(default=None, max_length=200),
    snippet: str | None = Query(default=None, max_length=1000),
    state: AppState = Depends(get_state),
) -> DocumentPreviewOut:
    """Render the cited page(s) as HTML with the cited chunk highlighted."""

    def _lookup(cid: str) -> str | None:
        try:
            return state.lookup_chunk(cid)
        except KGError as exc:
            logger.warning("Không lấy được chunk %s: %s", cid, exc)
            return None

    try:
        data = build_preview(
            state.settings.docs_dir,
            rel_path,
            page,
            end_page=end_page,
            chunk_id=chunk_id,
            snippet=snippet,
            chunk_lookup=_lookup,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentPreviewOut(**data)
