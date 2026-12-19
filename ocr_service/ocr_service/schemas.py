"""Response models for the OCR HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BlockOut(BaseModel):
    """One layout region recognised on a page, in reading order."""

    label: str = Field(
        description="Layout class, e.g. text, paragraph_title, table, formula, image."
    )
    text: str = Field(
        default="", description="Recognised content (Markdown/HTML/LaTeX for tables and formulas)."
    )
    bbox: list[float] = Field(
        default_factory=list, description="[x1, y1, x2, y2] in page-image pixels."
    )


class PageOut(BaseModel):
    page: int = Field(description="1-based page number in the source document.")
    markdown: str
    blocks: list[BlockOut] = []
    width: int
    height: int
    elapsed_seconds: float


class OcrResponse(BaseModel):
    filename: str | None = None
    page_count: int = Field(description="Total pages in the source document.")
    processed_pages: int
    markdown: str = Field(description="All processed pages joined in order.")
    pages: list[PageOut] = []
    model: str
    elapsed_seconds: float


class InfoOut(BaseModel):
    model: str
    pipeline_version: str
    device: str
    dtype: str
    model_loaded: bool
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_allocated_mb: int | None = None
    queue_size: int
    max_queue: int
    max_pages: int
    max_upload_mb: int
