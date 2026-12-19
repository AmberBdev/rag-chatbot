"""Markdown rendering, highlight placement and citation preview."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.markdown import MARK_CLOSE, MARK_OPEN, place_highlight, render_markdown
from rag.preview import build_preview, find_highlight_span

DOC = (
    "# Sách\n\n"
    "## Trang 1\n\nGiới thiệu chung.\n\n"
    "## Trang 2\n\nVancomycin là kháng sinh glycopeptid.\n\n"
    "| Thuốc | Liều |\n|---|---|\n| Vancomycin | 15 mg/kg |\n\n"
    "## Trang 3\n\nTheo dõi nồng độ đáy.\n"
)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "sach.md").write_text(DOC, encoding="utf-8")
    (root / "note.txt").write_text("x", encoding="utf-8")
    return root


def test_render_markdown_escapes_html_and_renders_blocks() -> None:
    html = render_markdown(
        "## Tiêu đề\n\n<script>x</script> **đậm**\n\n- a\n- b\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    )
    assert "<h2>Tiêu đề</h2>" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "<strong>đậm</strong>" in html
    assert "<ul><li>a</li><li>b</li></ul>" in html
    assert "<th>A</th>" in html and "<td>2</td>" in html


def test_highlight_spanning_blocks_stays_balanced() -> None:
    text = "## Trang 2\n\nĐoạn một.\n\n| A | B |\n|---|---|\n| x | y |\n"
    marked = place_highlight(text, 0, len(text))
    # Markers are moved off block syntax so the heading/table still render.
    assert marked.startswith("## " + MARK_OPEN)
    html = render_markdown(marked)
    assert html.count('<mark class="citation-highlight">') == html.count("</mark>")
    assert "<h2><mark" in html and "<table>" in html
    assert MARK_OPEN not in html and MARK_CLOSE not in html


def test_find_highlight_span_ignores_whitespace_and_falls_back_to_prefix() -> None:
    text = "Vancomycin   là\nkháng sinh glycopeptid."
    assert find_highlight_span(text, "Vancomycin là kháng sinh") is not None
    long_needle = " ".join(["Vancomycin", "là", "kháng"] + ["khác"] * 70)
    assert find_highlight_span(text, long_needle) is None
    assert find_highlight_span(text, "") is None


def test_preview_highlights_chunk_across_page_range(docs_dir: Path) -> None:
    chunk = (
        "Vancomycin là kháng sinh glycopeptid.\n\n| Thuốc | Liều |\n|---|---|\n"
        "| Vancomycin | 15 mg/kg |\n\n## Trang 3\n\nTheo dõi"
    )
    data = build_preview(
        docs_dir, "sach.md", 2, end_page=3, chunk_id="c1", chunk_lookup=lambda _: chunk
    )
    assert data["highlighted"] is True
    assert (data["page"], data["end_page"]) == (2, 3)
    assert "<mark" in data["html"] and "Theo dõi" in data["html"]


def test_preview_falls_back_to_page_containing_snippet(docs_dir: Path) -> None:
    data = build_preview(docs_dir, "sach.md", 1, snippet="Theo dõi nồng độ đáy…")
    assert data["highlighted"] is True
    assert data["page"] == 3 and data["end_page"] is None


def test_preview_without_match_shows_cited_page(docs_dir: Path) -> None:
    data = build_preview(docs_dir, "sach.md", 1, snippet="không tồn tại")
    assert data["highlighted"] is False
    assert data["page"] == 1 and "Giới thiệu" in data["html"]


def test_preview_rejects_traversal_unsupported_and_missing(docs_dir: Path) -> None:
    with pytest.raises(ValueError):
        build_preview(docs_dir, "../secret.md")
    with pytest.raises(ValueError):
        build_preview(docs_dir, "note.txt")
    with pytest.raises(FileNotFoundError):
        build_preview(docs_dir, "missing.md")
