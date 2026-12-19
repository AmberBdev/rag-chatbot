"""Batch-convert a directory tree of PDFs to Markdown, mirroring the folder structure.

    uv run ocr-batch --src ../data/raw --dst ../data/processed

For ``<src>/a/b.pdf`` the result is ``<dst>/a/b.md``. The destination only ever contains
finished ``.md`` files. Per-page progress lives in a separate state directory, so a long
run can be stopped and restarted without redoing finished pages or files.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from pathlib import Path

import pymupdf
from PIL import Image

from ocr_service.config import Settings
from ocr_service.documents import _limit_side
from ocr_service.engine import EngineError, OCREngine

logger = logging.getLogger("ocr_service.batch")

_stop = False


def _request_stop(signum: int, _frame: object) -> None:
    global _stop
    _stop = True
    logger.warning("Signal %d received: stopping after the current page.", signum)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _page_count(pdf: Path) -> int:
    try:
        with pymupdf.open(pdf) as doc:
            return 0 if doc.is_encrypted else len(doc)
    except Exception:  # noqa: BLE001
        return 0


def _recognize(engine: OCREngine, image: Image.Image) -> str:
    """OCR one page; retry once (after freeing GPU memory) on engine errors."""
    for attempt in (1, 2):
        try:
            return engine.recognize(image).markdown
        except EngineError:  # includes out-of-memory; the engine already freed the cache
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


def convert_pdf(engine: OCREngine, pdf: Path, out: Path, state: Path, settings: Settings) -> bool:
    """Convert one PDF. Returns True when ``out`` was written (all pages done)."""
    zoom = settings.pdf_dpi / 72.0
    try:
        doc = pymupdf.open(pdf)
    except Exception as exc:  # noqa: BLE001
        logger.error("SKIP %s: cannot open (%s)", pdf, exc)
        return False
    with doc:
        if doc.is_encrypted:
            logger.error("SKIP %s: password protected", pdf)
            return False
        total = len(doc)
        state.mkdir(parents=True, exist_ok=True)
        failed: list[int] = []
        for n in range(1, total + 1):
            if _stop:
                return False
            page_file = state / f"{n:05d}.md"
            if page_file.exists():
                continue
            t0 = time.perf_counter()
            try:
                pix = doc[n - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                image = _limit_side(image, settings.max_image_side)
                markdown = _recognize(engine, image)
            except Exception as exc:  # noqa: BLE001
                logger.error("FAIL %s page %d/%d: %s", pdf.name, n, total, exc)
                failed.append(n)
                continue
            _atomic_write(page_file, markdown)
            logger.info(
                "%s page %d/%d (%.1fs, %d chars)",
                pdf.name,
                n,
                total,
                time.perf_counter() - t0,
                len(markdown),
            )
        if failed:
            logger.error("INCOMPLETE %s: failed pages %s (rerun to retry)", pdf, failed)
            return False
        pages = [
            (state / f"{n:05d}.md").read_text(encoding="utf-8").strip() for n in range(1, total + 1)
        ]
    _atomic_write(out, "\n\n".join(p for p in pages if p) + "\n")
    for f in state.glob("*.md"):
        f.unlink()
    state.rmdir()
    logger.info("DONE %s -> %s", pdf, out)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="per-page progress dir (default: <dst>/../state/ocr_pages)",
    )
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    state_root = (args.state or dst.parent / "state" / "ocr_pages").resolve()

    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    pdfs = sorted(src.rglob("*.pdf"))
    todo = [p for p in pdfs if not (dst / p.relative_to(src)).with_suffix(".md").exists()]
    # Directory skeleton mirrors the source tree (including folders with no PDFs).
    for d in [src, *[p for p in src.rglob("*") if p.is_dir()]]:
        (dst / d.relative_to(src)).mkdir(parents=True, exist_ok=True)
    logger.info("%d PDFs found, %d still to convert", len(pdfs), len(todo))
    # Smallest documents first so finished files appear early.
    sized = sorted(((_page_count(p), p) for p in todo), key=lambda t: (t[0], str(t[1])))

    engine = OCREngine(settings)
    engine.load()
    done = 0
    for count, pdf in sized:
        if _stop:
            break
        rel = pdf.relative_to(src)
        logger.info("START %s (%d pages)", rel, count)
        if convert_pdf(engine, pdf, (dst / rel).with_suffix(".md"), state_root / rel, settings):
            done += 1
    engine.unload()
    logger.info("Finished run: %d files converted this run.", done)


if __name__ == "__main__":
    main()
