"""PDF loading: turn a PDF into title lines + numbered sections with page numbers.

Layout-aware: headings are recognised from font size/weight relative to the body text,
so the loader does not depend on one specific template. Numbered headings ("3. Customer
Communication") are preferred when present.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from rag.models import Paragraph, ParsedDocument, Section

logger = logging.getLogger(__name__)

PARSER_VERSION = "pdf-layout-1"

_NUMBERED_HEADING = re.compile(r"^(?P<num>\d{1,2})[.)]\s+(?P<title>\S.{0,120})$")
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,4}(\s+of\s+\d{1,4})?$", re.IGNORECASE)
_MAX_HEADING_WORDS = 14


class PdfParseError(ValueError):
    """The file could not be read as a text PDF."""


@dataclass(frozen=True)
class _Line:
    text: str
    size: float
    bold: bool
    page: int
    block: int


def parse_pdf(path: Path) -> ParsedDocument:
    """Parse a text-based PDF into a :class:`ParsedDocument`."""
    try:
        doc = pymupdf.open(path)  # type: ignore[no-untyped-call]
    except Exception as exc:  # pymupdf raises a variety of internal errors
        raise PdfParseError(f"cannot open {path.name}: {exc}") from exc

    with doc:
        if doc.is_encrypted:
            raise PdfParseError(f"{path.name} is encrypted")
        lines = list(_iter_lines(doc))
        page_count = doc.page_count
        metadata = {k: str(v) for k, v in (doc.metadata or {}).items() if v}

    if not lines:
        # Scanned PDFs have no text layer; OCR is a planned fallback.
        raise PdfParseError(f"{path.name} has no extractable text (scanned PDF? OCR not enabled)")

    title_lines, sections = _structure(lines)
    logger.debug("parsed %s: %d pages, %d sections", path.name, page_count, len(sections))
    return ParsedDocument(
        title_lines=tuple(title_lines),
        sections=tuple(sections),
        page_count=page_count,
        pdf_metadata=metadata,
    )


def _iter_lines(doc: Any) -> list[_Line]:
    out: list[_Line] = []
    page: Any
    for page_index, page in enumerate(doc):
        blocks = page.get_text("dict", sort=True)["blocks"]
        for block_index, block in enumerate(blocks):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join("".join(s["text"] for s in spans).split())
                if _PAGE_NUMBER.match(text):
                    continue
                size = max(s["size"] for s in spans)
                bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
                out.append(_Line(text, round(size, 1), bold, page_index + 1, block_index))
    return out


def _is_heading_candidate(line: _Line, body_size: float) -> bool:
    if len(line.text.split()) > _MAX_HEADING_WORDS:
        return False
    return line.size >= body_size + 1.0 or (line.bold and line.size >= body_size)


def _structure(lines: list[_Line]) -> tuple[list[str], list[Section]]:
    size_weights: Counter[float] = Counter()
    for ln in lines:
        size_weights[ln.size] += len(ln.text)
    body_size = size_weights.most_common(1)[0][0]

    candidates = [ln for ln in lines if _is_heading_candidate(ln, body_size)]
    candidate_ids = {id(ln) for ln in candidates}
    numbered = {id(ln) for ln in candidates if _NUMBERED_HEADING.match(ln.text)}
    if numbered:
        is_section_heading = {id(ln) for ln in candidates if id(ln) in numbered}
    else:
        # Fall back to the most common heading size as the section level.
        sizes = Counter(ln.size for ln in candidates)
        level = sizes.most_common(1)[0][0] if sizes else None
        is_section_heading = {id(ln) for ln in candidates if ln.size == level}

    title_lines: list[str] = []
    sections: list[Section] = []
    current_heading: _Line | None = None
    paragraphs: list[Paragraph] = []
    buffer: list[str] = []
    buffer_page = 0
    buffer_block: tuple[int, int] | None = None

    def flush_paragraph() -> None:
        nonlocal buffer, buffer_block
        if buffer:
            paragraphs.append(Paragraph(_join_lines(buffer), buffer_page))
        buffer = []
        buffer_block = None

    def flush_section() -> None:
        nonlocal paragraphs
        flush_paragraph()
        if current_heading is not None:
            num, title = _split_heading(current_heading.text)
            sections.append(Section(num, title, tuple(paragraphs)))
        elif paragraphs:
            # Body text before the first heading (preamble) becomes its own section.
            sections.append(Section(None, "Introduction", tuple(paragraphs)))
        paragraphs = []

    for ln in lines:
        if id(ln) in is_section_heading:
            flush_section()
            current_heading = ln
            continue
        if current_heading is None and not sections and id(ln) in candidate_ids:
            title_lines.append(ln.text)
            continue
        block_key = (ln.page, ln.block)
        if buffer_block is not None and block_key != buffer_block:
            flush_paragraph()
        if not buffer:
            buffer_page = ln.page
        buffer.append(ln.text)
        buffer_block = block_key
    flush_section()
    return title_lines, sections


def _split_heading(text: str) -> tuple[int | None, str]:
    m = _NUMBERED_HEADING.match(text.strip())
    if m:
        return int(m.group("num")), m.group("title").strip()
    return None, text.strip()


def _join_lines(lines: list[str]) -> str:
    """Join wrapped lines; keep compound-word hyphens ("cross-" + "store" -> "cross-store")."""
    text = ""
    for line in lines:
        if not text:
            text = line
        elif text.endswith("-"):
            text += line
        else:
            text += " " + line
    return text
