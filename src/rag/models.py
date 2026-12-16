"""Domain models shared across ingestion, storage and retrieval.

Plain frozen dataclasses: no I/O, easy to construct in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum


class VersionStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"
    WITHDRAWN = "withdrawn"  # taken out of service: never retrieved, kept for the audit trail


# ---------- Parsing ----------


@dataclass(frozen=True)
class Paragraph:
    """A run of body text on one page."""

    text: str
    page: int  # 1-based


@dataclass(frozen=True)
class Section:
    """A top-level section of a policy document (e.g. "1. Refund Policy")."""

    number: int | None
    title: str
    paragraphs: tuple[Paragraph, ...]

    @property
    def page_start(self) -> int:
        return self.paragraphs[0].page if self.paragraphs else 0

    @property
    def page_end(self) -> int:
        return self.paragraphs[-1].page if self.paragraphs else 0


@dataclass(frozen=True)
class ParsedDocument:
    """Text structure extracted from a PDF, before any metadata interpretation."""

    title_lines: tuple[str, ...]
    sections: tuple[Section, ...]
    page_count: int
    pdf_metadata: dict[str, str] = field(default_factory=dict)


# ---------- Metadata ----------


@dataclass(frozen=True)
class DocumentMetadata:
    """Business metadata of one document version."""

    organization: str | None
    family_name: str  # e.g. "Customer Management Guidelines"
    year: int
    version_label: str  # e.g. "2020"
    effective_from: date

    @property
    def family_id(self) -> str:
        return slugify(self.family_name)

    @property
    def version_id(self) -> str:
        return f"{self.family_id}-{slugify(self.version_label)}"

    @property
    def title(self) -> str:
        return f"{self.family_name} - {self.version_label}"


# ---------- Storage / retrieval ----------


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    version_id: str
    section_number: int | None
    section_title: str
    ordinal: int  # position within the section, 0-based
    page_start: int
    page_end: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class DocumentVersion:
    version_id: str
    family_id: str
    family_name: str
    title: str
    version_label: str
    year: int
    effective_from: date
    effective_to: date | None  # exclusive; None = currently in effect
    status: VersionStatus
    source_uri: str
    sha256: str
    page_count: int

    def is_effective_on(self, day: date) -> bool:
        return self.effective_from <= day and (self.effective_to is None or day < self.effective_to)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by retrieval, with the scores that got it there."""

    chunk: Chunk
    version_title: str
    score: float  # final score used for ordering (rerank score if reranked, else RRF)
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None

    @property
    def citation(self) -> str:
        c = self.chunk
        pages = (
            f"p. {c.page_start}"
            if c.page_start == c.page_end
            else f"pp. {c.page_start}-{c.page_end}"
        )
        section = f"§{c.section_number} {c.section_title}" if c.section_number else c.section_title
        return f"{self.version_title}, {section}, {pages}"


def slugify(value: str) -> str:
    """Lower-case, hyphen-separated identifier.

    Letters and digits of any script are kept, so a Greek title gives a Greek id instead
    of an empty one (which would make unrelated documents collide).
    """
    out: list[str] = []
    prev_dash = False
    for ch in value.lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-")
