from pathlib import Path

import pytest

from rag.ingestion.loaders import PdfParseError, parse_pdf

BODY = "Refunds are permitted within 7 days. A paper receipt is required."


def test_parses_title_sections_and_pages(make_pdf):
    pdf = make_pdf(
        "policy.pdf",
        [
            ("org", "ApexNova Commerce Group"),
            ("title", "Customer Management Guidelines - 2020"),
            ("heading", "1. Refund Policy"),
            ("body", BODY),
            ("pagebreak", ""),
            ("heading", "2. Theft & Incident Handling"),
            ("body", "Observe from a safe distance and report to the duty manager."),
        ],
    )
    doc = parse_pdf(pdf)

    assert doc.title_lines == ("ApexNova Commerce Group", "Customer Management Guidelines - 2020")
    assert [(s.number, s.title) for s in doc.sections] == [
        (1, "Refund Policy"),
        (2, "Theft & Incident Handling"),
    ]
    assert doc.sections[0].page_start == 1
    assert doc.sections[1].page_start == 2
    assert "7 days" in doc.sections[0].paragraphs[0].text
    assert doc.page_count == 2


def test_section_spanning_pages_keeps_both_pages(make_pdf):
    pdf = make_pdf(
        "span.pdf",
        [
            ("heading", "1. Refund Policy"),
            ("body", BODY),
            ("pagebreak", ""),
            ("body", BODY),
        ],
    )
    (section,) = parse_pdf(pdf).sections
    assert (section.page_start, section.page_end) == (1, 2)


def test_rejects_non_pdf(tmp_path: Path):
    bad = tmp_path / "x.pdf"
    bad.write_text("not a pdf")
    with pytest.raises(PdfParseError):
        parse_pdf(bad)


def test_rejects_pdf_without_text(make_pdf):
    with pytest.raises(PdfParseError, match="no extractable text"):
        parse_pdf(make_pdf("blank.pdf", []))
