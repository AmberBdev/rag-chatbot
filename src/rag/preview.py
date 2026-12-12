"""Document preview for citations: render one page/segment as HTML with the
cited chunk highlighted (``<mark class="citation-highlight">``).

Markdown (.md) files are rendered from their raw source segment for the cited
page with a small, escape-first renderer (no third-party Markdown dependency);
PDFs are previewed from their extracted page text. The exact cited text is
resolved by ``chunk_id`` from the BM25 corpus when available, falling back to
the citation snippet.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.ingestion import load_bm25_documents, load_pdf_documents

_MARK_OPEN = "\x01"
_MARK_CLOSE = "\x02"

_MD_PAGE_HEADING_RE = re.compile(r"^##\s+Trang\s+(\d+)\s*$", re.IGNORECASE)
_MD_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_SUPPORTED_SUFFIXES = {".md", ".pdf"}


# --------------------------------------------------------------------------
# highlight location
# --------------------------------------------------------------------------


def find_highlight_span(text: str, needle: str) -> tuple[int, int] | None:
    """Find ``needle`` in ``text`` ignoring whitespace differences.

    Tries the full needle first, then progressively shorter word prefixes
    (citation snippets are truncated). Returns the (start, end) span in the
    original text, or None.
    """
    words = needle.split()
    if not words:
        return None
    for count in dict.fromkeys([len(words), 60, 30, 12]):
        if count <= 0 or count > len(words):
            continue
        pattern = r"\s+".join(re.escape(w) for w in words[:count])
        match = re.search(pattern, text)
        if match:
            return match.span()
    return None


# --------------------------------------------------------------------------
# minimal, escape-first Markdown renderer (headings, lists, tables, quotes,
# code, paragraphs; inline code/bold/italic/links). Highlight markers
# (\x01/\x02) survive rendering and are restored to <mark> at the end.
# --------------------------------------------------------------------------


def _inline(text: str) -> str:
    out = html.escape(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+|#[^\s)]*)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        out,
    )
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", out)
    return out


def _is_block_start(stripped: str) -> bool:
    return bool(
        re.match(r"#{1,6}\s", stripped)
        or stripped.startswith(("```", ">"))
        or re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped)
        or re.match(r"\s*[-*+]\s+", stripped)
        or re.match(r"\s*\d+\.\s+", stripped)
        or (stripped.startswith("|") and stripped.count("|") >= 2)
    )


def _render_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    sep_idx = next(
        (i for i, r in enumerate(rows) if r and all(re.fullmatch(r":?-{3,}:?", c) for c in r)),
        None,
    )
    if sep_idx == 0:
        header, body = [], rows[1:]
    elif sep_idx is not None:
        header, body = rows[0], rows[sep_idx + 1 :]
    else:
        header, body = rows[0], rows[1:]
    parts = ["<table>"]
    if header:
        parts.append("<thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in header) + "</tr></thead>")
    if body:
        parts.append("<tbody>")
        for row in body:
            parts.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>")
        parts.append("</tbody>")
    parts.append("</table>")
    return "".join(parts)


def render_markdown(text: str) -> str:
    """Render a Markdown subset to safe HTML, restoring highlight markers."""
    lines = text.splitlines()
    parts: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            i += 1
            buf: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1  # closing fence (or EOF)
            parts.append(f"<pre><code>{html.escape(chr(10).join(buf))}</code></pre>")
            continue
        heading = re.match(r"(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            parts.append(f"<h{level}>{_inline(heading.group(2).strip())}</h{level}>")
            i += 1
            continue
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            parts.append("<hr />")
            i += 1
            continue
        if stripped.startswith("|") and stripped.count("|") >= 2:
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            parts.append(_render_table(rows))
            continue
        if stripped.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            parts.append(f"<blockquote><p>{_inline(' '.join(buf))}</p></blockquote>")
            continue
        unordered = re.match(r"\s*[-*+]\s+(.*)$", lines[i])
        ordered = re.match(r"\s*\d+\.\s+(.*)$", lines[i])
        if unordered or ordered:
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < len(lines):
                m = re.match(r"\s*(?:[-*+]|\d+\.)\s+(.*)$", lines[i])
                if not m:
                    break
                items.append(f"<li>{_inline(m.group(1).strip())}</li>")
                i += 1
            parts.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        buf = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not _is_block_start(lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        parts.append(f"<p>{_inline(' '.join(buf))}</p>")

    rendered = "\n".join(parts)
    return rendered.replace(_MARK_OPEN, '<mark class="citation-highlight">').replace(
        _MARK_CLOSE, "</mark>"
    )


# --------------------------------------------------------------------------
# page segment extraction + preview assembly
# --------------------------------------------------------------------------


def _md_page_segments(raw: str) -> list[tuple[int, str]]:
    """Split raw Markdown into (page_number, raw_segment_text) like the loader."""
    segments: list[tuple[str, list[str]]] = []
    heading = ""
    lines: list[str] = []
    for line in raw.splitlines():
        match = _MD_H2_RE.match(line)
        if match:
            segments.append((heading, lines))
            heading = match.group(1)
            lines = []
        else:
            lines.append(line)
    segments.append((heading, lines))

    result: list[tuple[int, str]] = []
    seq_page = 0
    for seg_heading, seg_lines in segments:
        page_match = _MD_PAGE_HEADING_RE.match(f"## {seg_heading}")
        if page_match:
            page_num = int(page_match.group(1))
        else:
            seq_page += 1
            page_num = seq_page
        seg_text_lines = ([f"## {seg_heading}"] if seg_heading else []) + seg_lines
        result.append((page_num, "\n".join(seg_text_lines)))
    return result


def _resolve_cited_text(
    settings: Settings, chunk_id: str | None, snippet: str | None
) -> str | None:
    """Exact cited chunk text by chunk_id (BM25 corpus), else the snippet."""
    if chunk_id:
        for doc in load_bm25_documents(settings):
            if str(doc.metadata.get("chunk_id", "")) == chunk_id:
                return doc.page_content
    if snippet and snippet.strip():
        return snippet.strip().rstrip("…").strip()
    return None


def build_preview(
    settings: Settings,
    rel_path: str,
    page: int = 1,
    *,
    chunk_id: str | None = None,
    snippet: str | None = None,
) -> dict[str, Any]:
    """Build the highlighted preview HTML for one cited page of one document.

    Raises ValueError for paths escaping ``pdf_dir``/unsupported types and
    FileNotFoundError when the document does not exist.
    """
    base = Path(settings.pdf_dir).resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Đường dẫn tài liệu không hợp lệ.")
    if not target.is_file():
        raise FileNotFoundError(f"Không tìm thấy tài liệu: {rel_path}")
    suffix = target.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError(f"Định dạng tài liệu chưa hỗ trợ xem trước: {suffix}")

    cited_text = _resolve_cited_text(settings, chunk_id, snippet)

    if suffix == ".pdf":
        page_docs, _, _ = load_pdf_documents(target, base)
        segments = [(int(d.metadata.get("page", 1)), d.page_content) for d in page_docs]
    else:
        raw = target.read_text(encoding="utf-8", errors="replace")
        segments = _md_page_segments(raw)

    # Prefer the segment for the cited page that actually contains the cited
    # text; fall back to any segment containing it, then the cited page.
    chosen_page = page
    ordered = [s for s in segments if s[0] == page] + [s for s in segments if s[0] != page]
    segment_text = next((text for _, text in ordered[:1]), "")
    span: tuple[int, int] | None = None
    if cited_text:
        for seg_page, text in ordered:
            span = find_highlight_span(text, cited_text)
            if span:
                segment_text = text
                chosen_page = seg_page
                break

    highlighted = span is not None
    if span:
        start, end = span
        marked = segment_text[:start] + _MARK_OPEN + segment_text[start:end] + _MARK_CLOSE + segment_text[end:]
    else:
        marked = segment_text

    return {
        "source": target.name,
        "rel_path": str(target.relative_to(base)),
        "page": chosen_page,
        "format": suffix.lstrip("."),
        "html": render_markdown(marked),
        "highlighted": highlighted,
    }
