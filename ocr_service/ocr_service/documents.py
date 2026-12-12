"""Turn uploaded bytes (PDF or image) into a list of page images."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import pymupdf
from PIL import Image, ImageOps

logger = logging.getLogger("ocr_service.documents")

Image.MAX_IMAGE_PIXELS = 200_000_000  # decompression-bomb guard (PIL default is ~90M)


class DocumentError(ValueError):
    """Raised for unreadable, unsupported or over-limit input."""


@dataclass(frozen=True)
class PageImage:
    number: int  # 1-based page number in the source document
    image: Image.Image


def parse_page_selection(spec: str | None, page_count: int) -> list[int]:
    """Parse ``"1-3,5"`` into sorted 1-based page numbers within ``page_count``."""
    if not spec or not spec.strip():
        return list(range(1, page_count + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start, end = int(start_s), int(end_s)
            else:
                start = end = int(part)
        except ValueError:
            raise DocumentError(f"Giá trị 'pages' không hợp lệ: {part!r}.") from None
        if start < 1 or end < start:
            raise DocumentError(f"Khoảng trang không hợp lệ: {part!r}.")
        pages.update(range(start, min(end, page_count) + 1))
    selected = sorted(p for p in pages if p <= page_count)
    if not selected:
        raise DocumentError(f"Không có trang nào nằm trong 1..{page_count}.")
    return selected


def _limit_side(image: Image.Image, max_side: int) -> Image.Image:
    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _normalise(image: Image.Image, max_side: int) -> Image.Image:
    image = ImageOps.exif_transpose(image)  # honour phone-camera orientation
    if image.mode != "RGB":
        image = image.convert("RGB")
    return _limit_side(image, max_side)


def load_pages(
    data: bytes,
    *,
    pages: str | None,
    dpi: int,
    max_pages: int,
    max_image_side: int,
) -> tuple[list[PageImage], int]:
    """Decode ``data`` into page images.

    Returns ``(selected_pages, total_page_count)``. PDFs are rasterised lazily, one
    selected page at a time, so a large PDF never sits in memory as full-size bitmaps.
    """
    if data.startswith(b"%PDF-"):
        return _load_pdf(data, pages, dpi, max_pages, max_image_side)
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            frames = getattr(img, "n_frames", 1)
            if frames > 1:  # multi-page TIFF
                selected = parse_page_selection(pages, frames)
                if len(selected) > max_pages:
                    raise DocumentError(f"Vượt quá giới hạn {max_pages} trang mỗi yêu cầu.")
                out: list[PageImage] = []
                for n in selected:
                    img.seek(n - 1)
                    out.append(PageImage(n, _normalise(img.copy(), max_image_side)))
                return out, frames
            selected = parse_page_selection(pages, 1)
            return [PageImage(selected[0], _normalise(img.copy(), max_image_side))], 1
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("File không phải PDF hoặc ảnh hợp lệ.") from exc


def _load_pdf(
    data: bytes, pages: str | None, dpi: int, max_pages: int, max_image_side: int
) -> tuple[list[PageImage], int]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentError("Không mở được file PDF (hỏng hoặc không hợp lệ).") from exc
    with doc:
        if doc.is_encrypted:
            raise DocumentError("PDF có mật khẩu bảo vệ.")
        total = len(doc)
        selected = parse_page_selection(pages, total)
        if len(selected) > max_pages:
            raise DocumentError(
                f"PDF có {len(selected)} trang được chọn, vượt giới hạn {max_pages} trang "
                "mỗi yêu cầu. Dùng tham số 'pages' để chia nhỏ."
            )
        zoom = dpi / 72.0
        out: list[PageImage] = []
        for n in selected:
            pix = doc[n - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            out.append(PageImage(n, _limit_side(image, max_image_side)))
        return out, total
