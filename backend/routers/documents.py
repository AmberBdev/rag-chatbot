"""Document endpoints: PDF upload and (streaming) ingestion."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.deps import get_state
from backend.schemas import DocumentPreviewOut, IngestionStatsOut, IngestRequestIn
from backend.sse import format_sse
from backend.state import AppState
from rag.ingestion import IngestionStats, ingest_pdfs
from rag.preview import build_preview
from rag.providers import ProviderError
from rag.qdrant_store import VectorStoreError, VectorStoreNotReadyError

logger = logging.getLogger("rag.api.documents")

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _is_valid_pdf_bytes(data: bytes) -> bool:
    return data.startswith(b"%PDF-")


@router.get("/preview", response_model=DocumentPreviewOut)
def document_preview(
    rel_path: str,
    page: int = 1,
    chunk_id: str | None = None,
    snippet: str | None = None,
    state: AppState = Depends(get_state),
) -> DocumentPreviewOut:
    """Render one cited page as HTML with the cited chunk highlighted."""
    try:
        data = build_preview(
            state.settings, rel_path, page, chunk_id=chunk_id, snippet=snippet
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentPreviewOut(**data)


@router.post("/upload")
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    state: AppState = Depends(get_state),
) -> dict[str, list[dict[str, object]]]:
    """Save uploaded PDFs into `<pdf_dir>/uploaded/` with size/magic checks."""
    settings = state.settings
    upload_dir = Path(settings.pdf_dir) / "uploaded"
    upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    saved: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    for uf in files:
        raw = await uf.read()
        safe_name = Path(uf.filename or "upload.pdf").name
        if len(raw) > max_bytes:
            rejected.append(
                {"name": safe_name, "error": f"Vượt quá giới hạn {settings.max_upload_mb}MB."}
            )
            continue
        if not _is_valid_pdf_bytes(raw):
            rejected.append({"name": safe_name, "error": "Không đúng định dạng PDF hợp lệ."})
            continue
        (upload_dir / safe_name).write_bytes(raw)
        saved.append({"name": safe_name, "size": len(raw)})
    return {"saved": saved, "rejected": rejected}


def _stats_out(stats: IngestionStats) -> IngestionStatsOut:
    return IngestionStatsOut(
        collection_id=stats.collection_id,
        total_files=stats.total_files,
        indexed_files=stats.indexed_files,
        skipped_files=stats.skipped_files,
        removed_files=stats.removed_files,
        failed_files=stats.failed_files,
        total_pages=stats.total_pages,
        scanned_pages=stats.scanned_pages,
        total_chunks=stats.total_chunks,
        elapsed_seconds=stats.elapsed_seconds,
    )


def _run_ingest(state: AppState, payload: IngestRequestIn) -> IngestionStats:
    settings = state.build_settings(payload.config)
    return ingest_pdfs(settings, reset=payload.reset)


@router.post("/ingest", response_model=IngestionStatsOut)
def ingest(payload: IngestRequestIn, state: AppState = Depends(get_state)) -> IngestionStatsOut:
    try:
        stats = _run_ingest(state, payload)
    except VectorStoreNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, ProviderError, VectorStoreError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.clear_bot_cache()
    return _stats_out(stats)


def _ingest_stream_events(state: AppState, payload: IngestRequestIn) -> Iterator[str]:
    events: queue.Queue[tuple[str, dict[str, object]]] = queue.Queue()

    def _on_progress(idx: int, total: int, rel_path: str) -> None:
        events.put(("progress", {"current": idx, "total": total, "rel_path": rel_path}))

    def _worker() -> None:
        try:
            settings = state.build_settings(payload.config)
            stats = ingest_pdfs(settings, reset=payload.reset, progress_callback=_on_progress)
            state.clear_bot_cache()
            events.put(("done", _stats_out(stats).model_dump()))
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            logger.warning("Ingest lỗi: %s", exc)
            events.put(("error", {"detail": str(exc)}))
        finally:
            events.put(("end", {}))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    while True:
        kind, data = events.get()
        if kind == "end":
            break
        yield format_sse(kind, data)
    thread.join(timeout=1)


@router.post("/ingest/stream")
def ingest_stream(
    payload: IngestRequestIn, state: AppState = Depends(get_state)
) -> StreamingResponse:
    return StreamingResponse(
        _ingest_stream_events(state, payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
