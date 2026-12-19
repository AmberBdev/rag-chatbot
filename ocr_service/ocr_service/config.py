"""Service configuration, loaded from ``OCR_*`` environment variables / ``.env``."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OCR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- HTTP ---
    host: str = "127.0.0.1"
    port: int = Field(default=8100, ge=1, le=65535)
    # Optional shared secret. When set, clients must send ``Authorization: Bearer <key>``.
    api_key: str | None = None
    log_level: str = "INFO"

    # --- Model ---
    pipeline_version: str = "v1.8"
    # "auto" picks cuda when available, else cpu.
    device: Literal["auto", "cuda", "cpu"] = "auto"
    # Numeric precision of the 0.9B recognition model (the layout model is always fp32,
    # it produces NaN boxes in fp16).
    #   auto  -> bf16 on Ampere+ (CC >= 8), fp16 on GPUs with tensor cores (V100/T4/RTX 20),
    #            "mixed" on GPUs without tensor cores (GTX 16xx) and fp32 on CPU.
    #   mixed -> vision encoder + projector in fp32, language model in fp16. On GTX 16xx
    #            fp16 matmuls are ~5x slower than fp32 for M > 1 (no tensor cores), so the
    #            vision encoder (thousands of patches) stays fp32 while token-by-token
    #            decoding (M = 1) benefits from fp16. Full fp32 needs ~3.5 GB for the VLM.
    precision: Literal["auto", "mixed", "fp16", "bf16", "fp32"] = "auto"
    # Load the model at startup instead of on the first request.
    preload: bool = True
    # Enable PP-DocLayoutV4 page rectification (helps photographed/skewed pages, slower).
    use_layout_deform: bool = False
    # Chart / seal recognition are off by default upstream; regions stay as images.
    use_chart_recognition: bool = False
    use_seal_recognition: bool = False
    # Upper bound on tokens generated per region (a dense table can be long).
    max_new_tokens: int = Field(default=1024, ge=64, le=8192)

    # --- Input limits ---
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    max_pages: int = Field(default=50, ge=1, le=2000)
    # PDF rasterisation resolution. 200 DPI is a good accuracy/VRAM trade-off.
    pdf_dpi: int = Field(default=200, ge=72, le=400)
    # Longest page side (pixels) after rasterisation; keeps layout-model memory bounded.
    max_image_side: int = Field(default=2600, ge=512, le=8000)

    # --- Concurrency ---
    # The GPU runs one page at a time; extra requests wait in a bounded queue.
    # Soft limit: requests beyond 1 running + max_queue waiting get HTTP 429.
    max_queue: int = Field(default=4, ge=0, le=100)
