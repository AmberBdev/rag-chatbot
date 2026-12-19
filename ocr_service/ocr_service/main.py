"""FastAPI application for the self-hosted OCR service.

Run with either:
    uv run ocr-serve
    uv run uvicorn ocr_service.main:app --port 8100
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from ocr_service.config import Settings
from ocr_service.documents import DocumentError, load_pages
from ocr_service.engine import MODEL_NAME, EngineError, EngineOutOfMemoryError, OCREngine
from ocr_service.schemas import BlockOut, InfoOut, OcrResponse, PageOut

logger = logging.getLogger("ocr_service")


class _Admission:
    """Bounded admission control: 1 request running + ``max_queue`` waiting."""

    def __init__(self, max_queue: int) -> None:
        self.capacity = 1 + max_queue
        self.in_flight = 0
        self._gpu = asyncio.Semaphore(1)

    def try_enter(self) -> bool:
        if self.in_flight >= self.capacity:
            return False
        self.in_flight += 1
        return True

    def leave(self) -> None:
        self.in_flight -= 1

    @property
    def gpu(self) -> asyncio.Semaphore:
        return self._gpu


def create_app(settings: Settings | None = None, engine: OCREngine | None = None) -> FastAPI:
    """Build the app. Tests inject a fake ``engine`` to avoid loading the model."""
    settings = settings or Settings()
    engine = engine or OCREngine(settings)
    admission = _Admission(settings.max_queue)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.preload:
            logger.info("Preload model...")
            await run_in_threadpool(engine.load)
        yield
        await run_in_threadpool(engine.unload)

    app = FastAPI(title="OCR Service (PaddleOCR-VL-1.8)", version="0.1.0", lifespan=lifespan)

    def require_auth(authorization: Annotated[str | None, Header()] = None) -> None:
        if not settings.api_key:
            return
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token, settings.api_key):
            raise HTTPException(status_code=401, detail="Thiếu hoặc sai API key.")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_loaded": engine.loaded}

    @app.get("/v1/info", response_model=InfoOut, dependencies=[Depends(require_auth)])
    def info() -> InfoOut:
        runtime = engine.runtime
        return InfoOut(
            model=MODEL_NAME,
            pipeline_version=settings.pipeline_version,
            device=runtime.device if runtime else settings.device,
            dtype=runtime.precision if runtime else settings.precision,
            model_loaded=engine.loaded,
            queue_size=max(0, admission.in_flight - 1),
            max_queue=settings.max_queue,
            max_pages=settings.max_pages,
            max_upload_mb=settings.max_upload_mb,
            **engine.gpu_stats(),
        )

    @app.post("/v1/ocr", response_model=OcrResponse, dependencies=[Depends(require_auth)])
    async def ocr(
        file: Annotated[UploadFile, File(description="PDF hoặc ảnh (PNG/JPG/TIFF/WEBP...).")],
        pages: Annotated[
            str | None, Form(description="Ví dụ '1-3,5'. Mặc định: tất cả trang.")
        ] = None,
        dpi: Annotated[int | None, Form(ge=72, le=400, description="DPI render PDF.")] = None,
        include_blocks: Annotated[
            bool, Form(description="Trả về từng vùng layout + bbox.")
        ] = False,
    ) -> OcrResponse:
        started = time.perf_counter()
        if not admission.try_enter():
            raise HTTPException(
                status_code=429,
                detail="Máy chủ OCR đang bận (hàng đợi đầy). Thử lại sau.",
                headers={"Retry-After": "10"},
            )
        try:
            data = await _read_limited(file, settings.max_upload_mb)
            try:
                page_images, page_count = await run_in_threadpool(
                    load_pages,
                    data,
                    pages=pages,
                    dpi=dpi or settings.pdf_dpi,
                    max_pages=settings.max_pages,
                    max_image_side=settings.max_image_side,
                )
            except DocumentError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            out_pages: list[PageOut] = []
            async with admission.gpu:
                for item in page_images:
                    t0 = time.perf_counter()
                    try:
                        result = await run_in_threadpool(engine.recognize, item.image)
                    except EngineOutOfMemoryError as exc:
                        raise HTTPException(status_code=507, detail=str(exc)) from exc
                    except EngineError as exc:
                        logger.exception("OCR lỗi ở trang %d", item.number)
                        raise HTTPException(status_code=500, detail=str(exc)) from exc
                    out_pages.append(
                        PageOut(
                            page=item.number,
                            markdown=result.markdown,
                            blocks=[
                                BlockOut(label=b.label, text=b.text, bbox=b.bbox)
                                for b in result.blocks
                            ]
                            if include_blocks
                            else [],
                            width=result.width,
                            height=result.height,
                            elapsed_seconds=round(time.perf_counter() - t0, 3),
                        )
                    )
        finally:
            admission.leave()

        return OcrResponse(
            filename=file.filename,
            page_count=page_count,
            processed_pages=len(out_pages),
            markdown="\n\n".join(p.markdown for p in out_pages if p.markdown),
            pages=out_pages,
            model=MODEL_NAME,
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )

    return app


async def _read_limited(upload: UploadFile, max_mb: int) -> bytes:
    """Read an upload, aborting as soon as it exceeds the size limit."""
    limit = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    size = 0
    while chunk := await upload.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise HTTPException(status_code=413, detail=f"File vượt quá giới hạn {max_mb}MB.")
        chunks.append(chunk)
    if not size:
        raise HTTPException(status_code=422, detail="File rỗng.")
    return b"".join(chunks)


def main() -> None:
    """Console-script entrypoint (``ocr-serve``)."""
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


def _app_factory() -> FastAPI:
    return create_app()


# `uvicorn ocr_service.main:app` support (lazy: building the app does not load the model).
app = _app_factory()


if __name__ == "__main__":
    main()
