"""Page-number mapping for knowledge-graph chunks."""

from __future__ import annotations

import json
from pathlib import Path

from rag.kg.pages import (
    CHUNK_PAGES_FILE,
    FULL_DOCS_FILE,
    TEXT_CHUNKS_FILE,
    PageIndex,
    compute_chunk_pages,
    load_chunk_pages,
    split_pages,
)

DOC = (
    "# Tiêu đề tài liệu\n\n"
    "## Trang 1\n\nMở đầu về kháng sinh.\n\n"
    "## Trang 2\n\nNội dung trang hai.\n\n"
    "## Một heading OCR nhầm giữa trang\n\nVẫn thuộc trang hai.\n\n"
    "## Trang 3\n\nTrang ba kết thúc.\n"
)
DOC_EN = "# Book\n\n## Page 7\n\nAlpha text.\n\n## Page 8\n\nBeta text.\n"


def _chunks() -> dict[str, dict[str, object]]:
    return {
        "c-title": {"full_doc_id": "d1", "chunk_order_index": 0, "content": "# Tiêu đề tài liệu"},
        "c-mid": {
            "full_doc_id": "d1",
            "chunk_order_index": 1,
            "content": "## Một heading OCR nhầm giữa trang\n\nVẫn thuộc trang hai.",
        },
        "c-span": {
            "full_doc_id": "d1",
            "chunk_order_index": 2,
            "content": "Vẫn thuộc trang hai.\n\n## Trang 3\n\nTrang ba",
        },
        "c-en": {"full_doc_id": "d2", "chunk_order_index": 0, "content": "## Page 8\n\nBeta text."},
        "c-missing": {
            "full_doc_id": "d1",
            "chunk_order_index": 3,
            "content": "không có trong tài liệu",
        },
    }


def test_page_index_handles_trang_page_and_preamble() -> None:
    index = PageIndex.from_text(DOC)
    assert index.pages == [1, 2, 3]
    assert index.page_at(0) == 1  # title/preamble belongs to the first page
    assert index.page_at(DOC.index("Vẫn thuộc")) == 2  # non-page ## heading keeps page 2
    assert PageIndex.from_text(DOC_EN).pages == [7, 8]
    assert PageIndex.from_text("no headings").page_at(0) is None


def test_split_pages_merges_preamble_into_first_page() -> None:
    segments = split_pages(DOC)
    assert [num for num, _ in segments] == [1, 2, 3]
    assert segments[0][1].startswith("# Tiêu đề")
    assert "OCR nhầm" in segments[1][1]
    assert "".join(text for _, text in segments) == DOC
    assert split_pages("plain") == [(1, "plain")]


def test_compute_chunk_pages_maps_ranges_and_reports_unresolved() -> None:
    docs = {"d1": {"content": DOC}, "d2": {"content": DOC_EN}}
    mapping, unresolved = compute_chunk_pages(docs, _chunks())
    assert mapping["c-title"] == {"start_page": 1, "end_page": 1}
    assert mapping["c-mid"] == {"start_page": 2, "end_page": 2}
    assert mapping["c-span"] == {"start_page": 2, "end_page": 3}
    assert mapping["c-en"] == {"start_page": 8, "end_page": 8}
    assert "c-missing" not in mapping
    assert unresolved == 1


def test_load_chunk_pages_caches_and_rebuilds_when_chunks_change(tmp_path: Path) -> None:
    (tmp_path / FULL_DOCS_FILE).write_text(
        json.dumps({"d1": {"content": DOC}, "d2": {"content": DOC_EN}}), encoding="utf-8"
    )
    chunks_path = tmp_path / TEXT_CHUNKS_FILE
    chunks_path.write_text(json.dumps(_chunks()), encoding="utf-8")

    first = load_chunk_pages(tmp_path)
    assert (tmp_path / CHUNK_PAGES_FILE).exists()
    assert first["c-en"]["start_page"] == 8

    # Valid cache is reused as-is.
    cache = json.loads((tmp_path / CHUNK_PAGES_FILE).read_text(encoding="utf-8"))
    cache["chunks"]["c-en"]["start_page"] = 99
    (tmp_path / CHUNK_PAGES_FILE).write_text(json.dumps(cache), encoding="utf-8")
    assert load_chunk_pages(tmp_path)["c-en"]["start_page"] == 99

    # Changing the chunk store invalidates the cache.
    chunks = _chunks()
    del chunks["c-title"]
    chunks_path.write_text(json.dumps(chunks, indent=1), encoding="utf-8")
    rebuilt = load_chunk_pages(tmp_path)
    assert "c-title" not in rebuilt
    assert rebuilt["c-en"]["start_page"] == 8


def test_load_chunk_pages_without_storage_returns_empty(tmp_path: Path) -> None:
    assert load_chunk_pages(tmp_path) == {}
