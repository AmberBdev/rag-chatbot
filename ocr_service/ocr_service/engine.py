"""PaddleOCR-VL-1.8 engine wrapper: runtime selection, loading, and per-page inference.

The full two-stage pipeline is used (PP-DocLayoutV4 layout analysis + the 0.9B recognition
VLM). Running only the VLM on a whole page is not equivalent and hallucinates more.

Hardware notes (measured on a GTX 1650 4 GB, compute capability 7.5, no tensor cores):

* ``PP-DocLayoutV4`` returns NaN boxes in fp16 -> always run it in fp32 (it is tiny).
* ``torch.cuda.is_bf16_supported()`` is ``True`` on sm_75 (emulated) and is not a usable
  signal, so the dtype is chosen from compute capability + GPU name instead.
* On GTX 16xx fp16 matmuls with M > 1 are ~5x slower than fp32. The vision encoder
  (thousands of patches) therefore runs in fp32 while the language model decodes in fp16
  (M = 1, where fp16 is faster and halves memory). Result: ~23 s -> ~9 s per page.
"""

from __future__ import annotations

import logging
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ocr_service.config import Settings

logger = logging.getLogger("ocr_service.engine")

MODEL_NAME = "PaddleOCR-VL-1.8-0.9B"

# Turing parts without tensor cores (GTX 1650/1660 and Ti/Super variants).
_NO_TENSOR_CORE_RE = re.compile(r"\bGTX\s*16\d{2}\b|\bTU11\d\b", re.IGNORECASE)


class EngineError(RuntimeError):
    """Model failed to load or run (maps to HTTP 5xx)."""


class EngineOutOfMemoryError(EngineError):
    """CUDA ran out of memory while processing a page."""


@dataclass(frozen=True)
class Runtime:
    """Resolved device/precision plan."""

    device: str  # "gpu" | "cpu"
    precision: str  # "mixed" | "fp16" | "bf16" | "fp32"
    gpu_name: str | None = None
    compute_capability: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def vlm_load_dtype(self) -> str:
        # "mixed" loads in the checkpoint dtype (bf16) and is split per-module afterwards.
        return {
            "mixed": "bfloat16",
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32",
        }[self.precision]


def resolve_runtime(settings: Settings) -> Runtime:
    import torch

    cuda_ok = torch.cuda.is_available()
    if settings.device == "cuda" and not cuda_ok:
        raise EngineError("OCR_DEVICE=cuda nhưng PyTorch không thấy GPU CUDA nào.")
    if settings.device == "cpu" or not cuda_ok:
        precision = "fp32"
        if settings.precision not in ("auto", "fp32"):
            logger.warning(
                "Precision %s không dùng được trên CPU; chuyển sang fp32.", settings.precision
            )
        return Runtime(
            "cpu", precision, notes=["CPU inference is slow (tens of seconds per page)."]
        )

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    notes: list[str] = []
    if cc < (7, 0):
        notes.append(
            f"Compute capability {cc[0]}.{cc[1]} < 7.0 is below PaddleOCR-VL's tested range."
        )

    if settings.precision != "auto":
        precision = settings.precision
    elif cc >= (8, 0):
        precision = "bf16"
    elif cc >= (7, 0) and not _NO_TENSOR_CORE_RE.search(name):
        precision = "fp16"
    else:
        precision = "mixed"
    return Runtime("gpu", precision, name, cc, notes)


def _apply_mixed_precision(vlm: Any) -> None:
    """Vision encoder + projector -> fp32, language model + lm_head -> fp16."""
    import torch

    try:
        inner = vlm.model
        vision, projector, language = inner.visual, inner.projector, inner.language_model
        lm_head = vlm.lm_head
    except AttributeError as exc:
        raise EngineError(
            "Cấu trúc model PaddleOCR-VL thay đổi (không thấy visual/projector/language_model); "
            "đặt OCR_PRECISION=fp16 hoặc fp32 để bỏ qua chế độ mixed."
        ) from exc

    vision.float()
    projector.float()
    language.half()
    lm_head.half()

    def _to_half(_module: Any, _inputs: Any, output: Any) -> Any:
        if torch.is_tensor(output):
            return output.half()
        return tuple(o.half() if torch.is_tensor(o) else o for o in output)

    # The fp32 projector output feeds the fp16 language model's embedding stream.
    projector.register_forward_hook(_to_half)
    torch.cuda.empty_cache()


def _build_pipeline_config(settings: Settings, runtime: Runtime) -> dict[str, Any]:
    import paddlex
    import yaml

    base = Path(paddlex.__file__).parent / "configs" / "pipelines" / "PaddleOCR-VL-1.8.yaml"
    if settings.pipeline_version != "v1.8":
        raise EngineError("Chỉ hỗ trợ pipeline_version='v1.8' (xem PaddleOCR-VL-1.8).")
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))

    device = (
        {"device_type": runtime.device, "device_id": 0}
        if runtime.device == "gpu"
        else {"device_type": "cpu"}
    )
    cfg["use_queues"] = False  # one page at a time; avoids extra threads around the GPU
    cfg["use_layout_deform"] = settings.use_layout_deform
    cfg["use_chart_recognition"] = settings.use_chart_recognition
    cfg["use_seal_recognition"] = settings.use_seal_recognition

    layout = cfg["SubModules"]["LayoutDetection"]
    layout["engine"] = "transformers"
    layout["engine_config"] = {"transformers": {"dtype": "float32", **device}}

    vlm = cfg["SubModules"]["VLRecognition"]
    vlm["engine"] = "transformers"
    vlm["engine_config"] = {
        "transformers": {
            "dtype": runtime.vlm_load_dtype,
            "generation_config": {"max_new_tokens": settings.max_new_tokens},
            **device,
        }
    }
    return cfg


@dataclass
class BlockResult:
    label: str
    text: str
    bbox: list[float]


@dataclass
class PageResult:
    markdown: str
    blocks: list[BlockResult]
    width: int
    height: int


class OCREngine:
    """Lazy-loaded, thread-safe wrapper around ``PaddleOCRVL``."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.runtime: Runtime | None = None
        self._pipeline: Any = None
        self._lock = threading.Lock()  # serialises GPU work and model loading

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        """Load the model (idempotent). The first call downloads weights (~2 GB)."""
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if self._pipeline is not None:
            return
        t0 = time.perf_counter()
        runtime = resolve_runtime(self.settings)
        logger.info(
            "Nạp %s | device=%s precision=%s gpu=%s cc=%s",
            MODEL_NAME,
            runtime.device,
            runtime.precision,
            runtime.gpu_name,
            runtime.compute_capability,
        )
        for note in runtime.notes:
            logger.warning(note)

        import yaml
        from paddleocr import PaddleOCRVL

        cfg = _build_pipeline_config(self.settings, runtime)
        with tempfile.TemporaryDirectory(prefix="ocr_service_") as tmp:
            cfg_path = Path(tmp) / "pipeline.yaml"
            cfg_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            try:
                pipeline = PaddleOCRVL(paddlex_config=str(cfg_path))
            except Exception as exc:
                raise EngineError(f"Không nạp được PaddleOCR-VL: {exc}") from exc

        if runtime.device == "gpu" and runtime.precision == "mixed":
            vlm = _find_vlm(pipeline)
            _apply_mixed_precision(vlm)

        self.runtime = runtime
        self._pipeline = pipeline
        logger.info("Model sẵn sàng sau %.1fs", time.perf_counter() - t0)

    def unload(self) -> None:
        with self._lock:
            pipeline, self._pipeline = self._pipeline, None
            if pipeline is not None:
                try:
                    pipeline.close()
                except Exception:
                    logger.debug("pipeline.close() lỗi", exc_info=True)
            del pipeline
            self._release_gpu_memory()

    @staticmethod
    def _release_gpu_memory() -> None:
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("Không giải phóng được bộ nhớ GPU", exc_info=True)

    def recognize(self, image: Image.Image) -> PageResult:
        """Parse one page image into Markdown + layout blocks (blocking)."""
        import torch

        with self._lock:
            self._load_locked()
            # PaddleX treats ndarray input as BGR (OpenCV convention).
            bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
            try:
                results = list(self._pipeline.predict(bgr))
            except torch.cuda.OutOfMemoryError as exc:
                self._release_gpu_memory()
                raise EngineOutOfMemoryError(
                    "Hết VRAM khi xử lý trang này. Giảm OCR_MAX_IMAGE_SIDE / OCR_PDF_DPI "
                    "hoặc OCR_MAX_NEW_TOKENS."
                ) from exc
            except Exception as exc:
                raise EngineError(f"Lỗi khi nhận dạng trang: {exc}") from exc
        if not results:
            return PageResult("", [], image.width, image.height)
        return _to_page_result(results[0], image)

    def gpu_stats(self) -> dict[str, Any]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {}
            free, total = torch.cuda.mem_get_info(0)
            return {
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_total_mb": total // 2**20,
                "vram_allocated_mb": (total - free) // 2**20,
            }
        except Exception:  # noqa: BLE001
            return {}


def _find_vlm(pipeline: Any) -> Any:
    """Locate the underlying ``PaddleOCRVLForConditionalGeneration`` torch module."""
    try:
        return pipeline.paddlex_pipeline._pipeline.vl_rec_model.infer
    except AttributeError as exc:
        raise EngineError(
            "Không truy cập được model VLM bên trong pipeline (phiên bản PaddleOCR thay đổi?). "
            "Đặt OCR_PRECISION=fp16 hoặc fp32."
        ) from exc


def _to_page_result(res: Any, image: Image.Image) -> PageResult:
    data = res.json.get("res", res.json)
    blocks = [
        BlockResult(
            label=str(b.get("block_label", "")),
            text=str(b.get("block_content") or ""),
            bbox=[float(v) for v in (b.get("block_bbox") or [])],
        )
        for b in (data.get("parsing_res_list") or [])
    ]
    markdown = str(res.markdown.get("markdown_texts", "") or "")
    return PageResult(
        markdown=markdown,
        blocks=blocks,
        width=int(data.get("width") or image.width),
        height=int(data.get("height") or image.height),
    )
