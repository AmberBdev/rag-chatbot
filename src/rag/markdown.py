"""Minimal, escape-first Markdown renderer with citation highlighting.

Supports headings, lists, tables, block quotes, fenced code, horizontal rules
and paragraphs, plus inline code/bold/italic/links. All text is HTML-escaped
before markup is added, so OCR content cannot inject HTML.

A highlighted range is marked in the source with :data:`MARK_OPEN` /
:data:`MARK_CLOSE`. The range may cross block boundaries (paragraph -> table
-> heading); the renderer keeps ``<mark>`` tags balanced inside every block.
"""

from __future__ import annotations

import html
import re

MARK_OPEN = "\x01"
MARK_CLOSE = "\x02"
_OPEN_TAG = '<mark class="citation-highlight">'
_CLOSE_TAG = "</mark>"

_HEADING_RE = re.compile(r"(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"(-{3,}|\*{3,}|_{3,})")
_UL_RE = re.compile(r"\s*[-*+]\s+")
_OL_RE = re.compile(r"\s*\d+\.\s+")
_LIST_ITEM_RE = re.compile(r"\s*(?:[-*+]|\d+\.)\s+(.*)$")
_TABLE_SEP_CELL_RE = re.compile(r":?-{3,}:?")
# Block syntax at the start of a line that a highlight marker must not precede.
_BLOCK_PREFIX_RE = re.compile(r"[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|[-*+][ \t]+|\d+\.[ \t]+|\|[ \t]*)?")


def _inline_markup(escaped: str) -> str:
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    out = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+|#[^\s)]*)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        out,
    )
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", out)


def _is_table_row(stripped: str) -> bool:
    return stripped.startswith("|") and stripped.count("|") >= 2


def _is_block_start(stripped: str) -> bool:
    return bool(
        _HEADING_RE.match(stripped)
        or stripped.startswith(("```", ">"))
        or _HR_RE.fullmatch(stripped)
        or _UL_RE.match(stripped)
        or _OL_RE.match(stripped)
        or _is_table_row(stripped)
    )


def place_highlight(text: str, start: int, end: int) -> str:
    """Insert highlight markers around ``text[start:end]``.

    Markers are moved off block syntax (``## ``, ``| ``, list bullets) and
    trailing whitespace/table pipes so block detection still works.
    """
    line_start = text.rfind("\n", 0, start) + 1
    if start == line_start or not text[line_start:start].strip():
        prefix = _BLOCK_PREFIX_RE.match(text, line_start)
        if prefix is not None:
            start = max(start, prefix.end())
    while end > start and text[end - 1] in " \t\r\n|":
        end -= 1
    if end <= start:
        return text
    return text[:start] + MARK_OPEN + text[start:end] + MARK_CLOSE + text[end:]


class _Renderer:
    """Stateful renderer: tracks whether the highlight is open across blocks."""

    def __init__(self) -> None:
        self.inside = False

    def inline(self, text: str, *, markup: bool = True) -> str:
        parts = re.split(f"([{MARK_OPEN}{MARK_CLOSE}])", text)
        out = [_OPEN_TAG] if self.inside else []
        for part in parts:
            if part == MARK_OPEN:
                if not self.inside:
                    out.append(_OPEN_TAG)
                    self.inside = True
            elif part == MARK_CLOSE:
                if self.inside:
                    out.append(_CLOSE_TAG)
                    self.inside = False
            elif part:
                escaped = html.escape(part)
                out.append(_inline_markup(escaped) if markup else escaped)
        if self.inside:
            out.append(_CLOSE_TAG)
        return "".join(out)

    def table(self, rows: list[list[str]]) -> str:
        sep_idx = next(
            (
                i
                for i, row in enumerate(rows)
                if row
                and all(_TABLE_SEP_CELL_RE.fullmatch(c.strip(MARK_OPEN + MARK_CLOSE)) for c in row)
            ),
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
            cells = "".join(f"<th>{self.inline(c)}</th>" for c in header)
            parts.append(f"<thead><tr>{cells}</tr></thead>")
        if body:
            parts.append("<tbody>")
            for row in body:
                parts.append("<tr>" + "".join(f"<td>{self.inline(c)}</td>" for c in row) + "</tr>")
            parts.append("</tbody>")
        parts.append("</table>")
        return "".join(parts)

    def render(self, text: str) -> str:
        lines = text.splitlines()
        parts: list[str] = []
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped.strip(MARK_OPEN + MARK_CLOSE):
                # Keep markers that sit on otherwise blank lines.
                self.inline(stripped)
                i += 1
                continue
            if stripped.startswith("```"):
                i += 1
                buf: list[str] = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    buf.append(lines[i])
                    i += 1
                i += 1  # closing fence (or EOF)
                parts.append(
                    f"<pre><code>{self.inline(chr(10).join(buf), markup=False)}</code></pre>"
                )
                continue
            heading = _HEADING_RE.match(stripped)
            if heading:
                level = len(heading.group(1))
                parts.append(f"<h{level}>{self.inline(heading.group(2).strip())}</h{level}>")
                i += 1
                continue
            if _HR_RE.fullmatch(stripped):
                parts.append("<hr />")
                i += 1
                continue
            if _is_table_row(stripped):
                rows: list[list[str]] = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                    i += 1
                parts.append(self.table(rows))
                continue
            if stripped.startswith(">"):
                buf = []
                while i < len(lines) and lines[i].strip().startswith(">"):
                    buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                    i += 1
                parts.append(f"<blockquote><p>{self.inline(' '.join(buf))}</p></blockquote>")
                continue
            if _UL_RE.match(lines[i]) or _OL_RE.match(lines[i]):
                tag = "ol" if _OL_RE.match(lines[i]) else "ul"
                items: list[str] = []
                while i < len(lines):
                    match = _LIST_ITEM_RE.match(lines[i])
                    if not match:
                        break
                    items.append(f"<li>{self.inline(match.group(1).strip())}</li>")
                    i += 1
                parts.append(f"<{tag}>{''.join(items)}</{tag}>")
                continue
            buf = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip() and not _is_block_start(lines[i].strip()):
                buf.append(lines[i].strip())
                i += 1
            parts.append(f"<p>{self.inline(' '.join(buf))}</p>")
        return "\n".join(parts)


def render_markdown(text: str) -> str:
    """Render a Markdown subset to safe HTML, turning markers into ``<mark>``."""
    return _Renderer().render(text)
