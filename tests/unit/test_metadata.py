from datetime import date
from pathlib import Path

import pytest

from rag.ingestion.metadata import MetadataError, MetadataOverrides, extract_metadata
from rag.models import ParsedDocument


def _doc(*title_lines: str) -> ParsedDocument:
    return ParsedDocument(title_lines=title_lines, sections=(), page_count=1)


@pytest.mark.parametrize(
    "title",
    [
        "Customer Management Guidelines - 2020",
        "Customer Management Guidelines 2020",
        "Customer Management Guidelines (2020)",
        "Customer Management Guidelines, v2020",
    ],
)
def test_title_variants(title):
    meta = extract_metadata(_doc("ApexNova Commerce Group", title), Path("x.pdf"))
    assert meta.family_name == "Customer Management Guidelines"
    assert meta.year == 2020
    assert meta.organization == "ApexNova Commerce Group"
    assert meta.version_id == "customer-management-guidelines-2020"
    assert meta.effective_from == date(2020, 1, 1)


def test_falls_back_to_filename():
    meta = extract_metadata(_doc("No year here"), Path("Enhanced_Customer_Guidelines_2022.pdf"))
    assert meta.year == 2022
    assert meta.family_name == "Enhanced Customer Guidelines"


def test_overrides_win():
    meta = extract_metadata(
        _doc("Customer Management Guidelines - 2020"),
        Path("x.pdf"),
        MetadataOverrides(year=2021, version_label="2021-rev2", effective_from=date(2021, 6, 1)),
    )
    assert (meta.year, meta.version_label, meta.effective_from) == (
        2021,
        "2021-rev2",
        date(2021, 6, 1),
    )
    assert meta.version_id == "customer-management-guidelines-2021-rev2"


def test_missing_year_is_an_error():
    with pytest.raises(MetadataError):
        extract_metadata(_doc("Guidelines"), Path("guidelines.pdf"))


def test_non_latin_titles_get_a_real_id():
    from rag.models import slugify

    assert slugify("Πολιτική Επιστροφών") == "πολιτική-επιστροφών"
    assert slugify("Customer Management Guidelines") == "customer-management-guidelines"


def test_start_date_far_from_the_edition_year_is_rejected():
    parsed = _doc("Customer Management Guidelines - 2010")
    with pytest.raises(MetadataError, match="can't take effect"):
        extract_metadata(parsed, Path("x.pdf"), MetadataOverrides(effective_from=date(2026, 12, 7)))
    late_2009 = MetadataOverrides(effective_from=date(2009, 12, 1))
    assert extract_metadata(parsed, Path("x.pdf"), late_2009).effective_from == date(2009, 12, 1)
