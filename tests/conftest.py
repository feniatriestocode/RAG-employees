"""Shared test helpers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pymupdf
import pytest

from rag.models import DocumentVersion, VersionStatus

# (kind, text): kind is "org" | "title" | "heading" | "body" | "pagebreak"
PdfSpec = list[tuple[str, str]]

_STYLE = {
    "org": (18, "Times-Bold"),
    "title": (14, "Times-Bold"),
    "heading": (14, "Helvetica-Bold"),
    "body": (11, "Helvetica"),
}


def write_pdf(path: Path, spec: PdfSpec) -> Path:
    """Write a simple text PDF whose font sizes mimic the real policy documents."""
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72.0
    for kind, text in spec:
        if kind == "pagebreak":
            page, y = doc.new_page(), 72.0
            continue
        size, font = _STYLE[kind]
        rect = pymupdf.Rect(72, y, 523, 770)
        used = page.insert_textbox(rect, text, fontsize=size, fontname=font)
        assert used >= 0, f"text did not fit on the page: {text[:40]}"
        height = rect.height - used
        y += height + size
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[[str, PdfSpec], Path]:
    def _make(name: str, spec: PdfSpec) -> Path:
        return write_pdf(tmp_path / name, spec)

    return _make


def version(
    label: str,
    start: date,
    end: date | None,
    *,
    family: str = "customer-management-guidelines",
    year: int | None = None,
) -> DocumentVersion:
    return DocumentVersion(
        version_id=f"{family}-{label}",
        family_id=family,
        family_name=family.replace("-", " ").title(),
        title=f"{family} - {label}",
        version_label=label,
        year=year or start.year,
        effective_from=start,
        effective_to=end,
        status=VersionStatus.INDEXED,
        source_uri=f"/data/{label}.pdf",
        sha256=label * 4,
        page_count=4,
    )
