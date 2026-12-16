"""Resolve the business metadata (family, year, version, effective date) of a document.

Precedence: explicit overrides from the uploader > values found in the document's title
lines > the file name. If the year cannot be determined, ingestion fails loudly instead
of guessing, because a wrong year would make version-aware answers wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rag.models import DocumentMetadata, ParsedDocument, slugify

_TRIM = " -:,\u2013\u2014"  # hyphen, en dash, em dash
_YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20\d\d)(?!\d)")
_TITLE_WITH_YEAR = re.compile(
    r"^(?P<name>.+?)\s*(?:[-\u2013\u2014:,(]\s*)?(?:v(?:ersion)?\.?\s*)?(?P<year>(?:19|20)\d\d)\)?\s*$",
    re.IGNORECASE,
)


class MetadataError(ValueError):
    """Required metadata could not be determined."""


@dataclass(frozen=True)
class MetadataOverrides:
    """Values supplied by the uploader; any field left as None is extracted."""

    family_name: str | None = None
    year: int | None = None
    version_label: str | None = None
    effective_from: date | None = None
    organization: str | None = None


def extract_metadata(
    parsed: ParsedDocument, source: Path, overrides: MetadataOverrides | None = None
) -> DocumentMetadata:
    ov = overrides or MetadataOverrides()

    found_name, found_year = _from_title(parsed.title_lines)
    if found_year is None:
        found_year = _year_from_filename(source)

    year = ov.year or found_year
    if year is None:
        raise MetadataError(
            f"cannot determine the policy year of {source.name}; pass it explicitly (--year)"
        )

    family_name = ov.family_name or found_name or _family_from_filename(source)
    organization = ov.organization or _organization(parsed.title_lines, found_name)
    # Assumption (documented): a yearly edition takes effect on 1 January of its year.
    effective_from = ov.effective_from or date(year, 1, 1)
    if effective_from.year not in (year - 1, year):
        # An edition can take effect late in the year before (e.g. 1 Dec 2023 for 2024),
        # but a 2010 edition taking effect in 2026 is a typo or not a policy edition.
        raise MetadataError(
            f"{source.name}: the {year} edition can't take effect on "
            f"{effective_from.isoformat()}; check the year and the start date"
        )

    meta = DocumentMetadata(
        organization=organization,
        family_name=family_name,
        year=year,
        version_label=ov.version_label or str(year),
        effective_from=effective_from,
    )
    if not meta.family_id or not slugify(meta.version_label):
        raise MetadataError(f"{source.name}: cannot make a document id from {family_name!r}")
    return meta


def _from_title(title_lines: tuple[str, ...]) -> tuple[str | None, int | None]:
    for line in title_lines:
        m = _TITLE_WITH_YEAR.match(line.strip())
        if m:
            return m.group("name").strip(_TRIM), int(m.group("year"))
    return None, None


def _organization(title_lines: tuple[str, ...], family_name: str | None) -> str | None:
    for line in title_lines:
        if family_name and family_name in line:
            continue
        if not _YEAR.search(line):
            return line.strip()
    return None


def _year_from_filename(path: Path) -> int | None:
    years = _YEAR.findall(path.stem)
    return int(years[-1]) if years else None


def _family_from_filename(path: Path) -> str:
    stem = _YEAR.sub("", path.stem)
    words = [w for w in re.split(r"[_\-\s]+", stem) if w]
    return " ".join(words).title() or path.stem
