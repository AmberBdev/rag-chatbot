# OCR service (self-hosted)

HTTP service that turns PDFs and images into Markdown using **PaddleOCR-VL-1.8**
(PP-DocLayoutV4 layout analysis + 0.9B recognition VLM, Apache-2.0). It runs locally
and has its own environment, separate from the main project.

## Why this model

Chosen for the machine this was built on: **GTX 1650 4 GB (sm_75, no tensor cores), 7.5 GB RAM**.

| Model (Dec 2026) | OmniDocBench v1.6 | Fits 4 GB VRAM | Note |
|---|---|---|---|
| **PaddleOCR-VL-1.8 (0.9B)** | **97.44** (best published) | **yes, ~2.9 GB** | 109 languages, best on the 17-language MDPBench (91.02) |
| TeleOCR / OXR-1.0 / OvisOCR3 | 96.5-97.0 | unverified | Lower multilingual scores (MDPBench 58-89) or restrictive licence |
| DeepSeek-OCR (~3B MoE) | n/a | no (~8 GB fp16) | |
| dots.ocr (~1.7B) | n/a | marginal (~3.5 GB fp16) | |

Scores are from the [PaddleOCR-VL-1.8 report](https://huggingface.co/blog/PaddlePaddle/paddleocr-vl-18-higher-accuracy-faster-inference-b);
vendor-reported, not independently reproduced here. Vietnamese is not individually benchmarked
upstream; it was checked by hand on the project's own PDFs (diacritics were read correctly).

## GPU-specific design (measured on the GTX 1650)

- **Layout model runs in fp32.** In fp16 PP-DocLayoutV4 returns NaN boxes, so every page came back empty.
- **Mixed precision for the VLM.** GTX 16xx has no tensor cores: fp16 matmuls with M > 1 are ~5x
  slower than fp32 (fp32 3000x1152 linear: 19 ms, fp16: 90 ms). The vision encoder therefore runs
  in fp32 and the language model (token-by-token decoding, M = 1) in fp16. Full fp32 does not fit
  (CUDA OOM at load). Result: ~23 s -> ~9 s on a 4-region page, peak ~2.9 GB.
- `torch.cuda.is_bf16_supported()` is `True` on sm_75 (emulated), so it is **not** used to pick the
  dtype. Precision is chosen from compute capability and GPU name (`OCR_PRECISION=auto`).

On GPUs with tensor cores (RTX 20+/T4/A-series), `auto` selects fp16/bf16 without the mixed split.

## Setup

Requires Python 3.11-3.13 (uv installs 3.12 automatically) and an NVIDIA driver supporting CUDA 12.8+.

```bash
cd ocr_service
uv sync                      # creates ocr_service/.venv (torch cu128 wheels, ~5 GB)
cp .env.example .env         # optional
uv run ocr-serve             # http://127.0.0.1:8100
```

The first start downloads ~2 GB of weights to `~/.paddlex/official_models/` (once).
Model load takes ~6 s afterwards.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + `model_loaded` (no auth) |
| GET | `/v1/info` | Model, precision, VRAM, queue |
| POST | `/v1/ocr` | multipart upload: `file` (PDF or image), optional `pages` (`1-3,5`), `dpi`, `include_blocks` |

```bash
curl -F "file=@document.pdf" -F "pages=1-3" -F "include_blocks=true" http://127.0.0.1:8100/v1/ocr
```

Response: `markdown` (all processed pages joined), `pages[]` with per-page `markdown`, size, timing,
and (with `include_blocks`) layout blocks `{label, text, bbox}` in reading order.
Tables come back as HTML `<table>` and formulas as LaTeX.

Errors: `401` bad key, `413` too large, `422` unreadable input / bad `pages`, `429` queue full
(`Retry-After: 10`), `507` GPU out of memory, `500` other model error.

Python client:

```python
import httpx

with open("scan.pdf", "rb") as fh:
    r = httpx.post(
        "http://127.0.0.1:8100/v1/ocr", files={"file": fh}, data={"pages": "1-5"}, timeout=600
    )
r.raise_for_status()
text = r.json()["markdown"]
```

## Behaviour and limits

- One page is processed at a time on the GPU; up to `OCR_MAX_QUEUE` further requests wait, the rest get 429.
- Speed on the GTX 1650 depends on how many layout regions a page has (each region is a separate
  VLM call): ~4-10 s for a sparse page, **~40-55 s for a dense text page with formulas**. A 300-page
  book therefore takes hours; use `pages=` to process ranges and run long jobs in the background.
- Even at `dpi=400` the 2600 px side cap kept VRAM flat (~3.3 GB used of 3.7 GB), so DPI mostly
  affects time, not memory. The 507 (out-of-memory) path is implemented but was never triggered in testing.
- Limits (override in `.env`): 50 MB upload, 50 pages per request, 200 DPI, longest side 2600 px.
- Set `OCR_API_KEY` if the port is reachable by anything other than localhost.
- Scanned/empty ruled boxes can come back as empty `<table>` blocks; filter them if indexing for RAG.
- Not enabled (unverified in this environment): document orientation classification and unwarping.

## Batch conversion (folder tree -> Markdown)

```bash
cd ocr_service
nohup setsid .venv/bin/python -m ocr_service.batch --src ../data/raw --dst ../data/processed \
  > ../data/state/ocr_batch.log 2>&1 &
```

Mirrors the tree of `--src` under `--dst`; `a/b.pdf` becomes `a/b.md`, and `--dst` only holds
finished `.md` files. Per-page progress is kept in `data/state/ocr_pages/`, so the job can be
stopped (SIGTERM) and restarted; finished pages and files are skipped. Non-PDF files are ignored.
Smallest PDFs run first. A file whose page failed twice is not written; rerun to retry it.

## Layout

```
ocr_service/
  pyproject.toml        own dependencies / uv environment (Python 3.12)
  .env.example
  ocr_service/
    config.py           OCR_* settings
    documents.py        PDF/image -> page images, page-range parsing, size guards
    engine.py           runtime/precision selection, PaddleOCR-VL loading, mixed precision
    schemas.py          response models
    batch.py            ocr-batch: directory tree of PDFs -> Markdown
    main.py             FastAPI app, auth, admission control
```
