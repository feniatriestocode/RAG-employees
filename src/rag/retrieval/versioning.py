"""Deterministic resolution of "which policy version applies?".

The LLM only *extracts* the user's temporal intent ("2020", "current", "March 2022");
mapping that intent to a concrete document version is done here, in plain code that is
unit-tested, so the assistant cannot answer from the wrong year.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from rag.models import DocumentVersion


class ScopeKind(StrEnum):
    CURRENT = "current"  # the version in effect today (default when nothing is specified)
    YEAR = "year"  # "the 2020 policy"
    DATE = "date"  # "the policy that applied on 3 March 2022"
    VERSION = "version"  # an explicit version label


@dataclass(frozen=True)
class TemporalScope:
    kind: ScopeKind = ScopeKind.CURRENT
    year: int | None = None
    on_date: date | None = None
    version_label: str | None = None

    def __post_init__(self) -> None:
        required = {
            ScopeKind.YEAR: self.year,
            ScopeKind.DATE: self.on_date,
            ScopeKind.VERSION: self.version_label,
        }
        if self.kind in required and required[self.kind] is None:
            raise ValueError(f"scope kind {self.kind} needs a value")

    @classmethod
    def current(cls) -> TemporalScope:
        return cls(ScopeKind.CURRENT)

    @classmethod
    def for_year(cls, year: int) -> TemporalScope:
        return cls(ScopeKind.YEAR, year=year)

    @classmethod
    def for_date(cls, on_date: date) -> TemporalScope:
        return cls(ScopeKind.DATE, on_date=on_date)

    @classmethod
    def for_version(cls, label: str) -> TemporalScope:
        return cls(ScopeKind.VERSION, version_label=label)


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolving a scope for one policy family."""

    family_id: str
    scope: TemporalScope
    version: DocumentVersion | None
    exact: bool  # False when we had to fall back (e.g. no 2023 edition -> 2022 in effect)
    note: str  # human-readable explanation, shown to the user / used by the agent
    available: tuple[DocumentVersion, ...] = field(default_factory=tuple)

    @property
    def found(self) -> bool:
        return self.version is not None


def resolve_versions(
    versions: Sequence[DocumentVersion],
    scope: TemporalScope,
    *,
    today: date,
    family_id: str | None = None,
) -> list[Resolution]:
    """Resolve `scope` for each policy family (or only `family_id`).

    `versions` must be the indexed versions; validity windows come from the database.
    """
    by_family: dict[str, list[DocumentVersion]] = defaultdict(list)
    for v in versions:
        if family_id is None or v.family_id == family_id:
            by_family[v.family_id].append(v)
    results = []
    for fam, fam_versions in sorted(by_family.items()):
        fam_versions.sort(key=lambda v: v.effective_from)
        results.append(_resolve_family(fam, fam_versions, scope, today))
    return results


def _resolve_family(
    family_id: str, versions: list[DocumentVersion], scope: TemporalScope, today: date
) -> Resolution:
    avail = tuple(versions)

    def result(v: DocumentVersion | None, exact: bool, note: str) -> Resolution:
        return Resolution(family_id, scope, v, exact, note, avail)

    labels = ", ".join(v.version_label for v in versions)

    if scope.kind is ScopeKind.CURRENT:
        v = _effective_on(versions, today)
        if v is None:
            return result(None, False, f"No version is in effect today. Available: {labels}.")
        return result(v, True, f"Using the version currently in effect: {v.title}.")

    if scope.kind is ScopeKind.DATE:
        assert scope.on_date is not None
        v = _effective_on(versions, scope.on_date)
        if v is None:
            return result(
                None,
                False,
                f"No version was in effect on {scope.on_date:%d %B %Y}. Available: {labels}.",
            )
        return result(v, True, f"{v.title} was in effect on {scope.on_date:%d %B %Y}.")

    if scope.kind is ScopeKind.VERSION:
        assert scope.version_label is not None
        wanted = scope.version_label.strip().lower()
        for v in versions:
            if v.version_label.lower() == wanted:
                return result(v, True, f"Using {v.title}.")
        return result(
            None, False, f"There is no version '{scope.version_label}'. Available: {labels}."
        )

    # YEAR
    assert scope.year is not None
    year = scope.year
    editions = [v for v in versions if v.year == year]
    if editions:
        v = editions[-1]  # if several editions in one year, the latest of them
        return result(v, True, f"Using the {year} edition: {v.title}.")
    v = _effective_on(versions, date(year, 1, 1))
    if v is None:
        return result(None, False, f"No version was in effect in {year}. Available: {labels}.")
    return result(
        v, False, f"There is no {year} edition; {v.title} was the version in effect during {year}."
    )


def _effective_on(versions: Sequence[DocumentVersion], day: date) -> DocumentVersion | None:
    matches = [v for v in versions if v.is_effective_on(day)]
    return max(matches, key=lambda v: v.effective_from) if matches else None
