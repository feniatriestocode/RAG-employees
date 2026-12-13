from datetime import date

import pytest

from rag.retrieval.versioning import ScopeKind, TemporalScope, resolve_versions
from tests.conftest import version

VERSIONS = [
    version("2020", date(2020, 1, 1), date(2021, 1, 1)),
    version("2021", date(2021, 1, 1), date(2022, 1, 1)),
    version("2022", date(2022, 1, 1), date(2024, 1, 1)),
    version("2024", date(2024, 1, 1), None),
]
TODAY = date(2026, 12, 14)


def _resolve(scope: TemporalScope):
    (res,) = resolve_versions(VERSIONS, scope, today=TODAY)
    return res


@pytest.mark.parametrize("year", [2020, 2021, 2022, 2024])
def test_exact_year_edition(year):
    res = _resolve(TemporalScope.for_year(year))
    assert res.version.version_label == str(year)
    assert res.exact


def test_year_without_edition_uses_version_in_effect():
    res = _resolve(TemporalScope.for_year(2023))
    assert res.version.version_label == "2022"
    assert not res.exact
    assert "no 2023 edition" in res.note


def test_year_before_first_version():
    res = _resolve(TemporalScope.for_year(2019))
    assert res.version is None
    assert "2020, 2021, 2022, 2024" in res.note


def test_current_and_date():
    assert _resolve(TemporalScope.current()).version.version_label == "2024"
    assert _resolve(TemporalScope.for_date(date(2023, 3, 3))).version.version_label == "2022"
    assert _resolve(TemporalScope.for_date(date(2021, 12, 31))).version.version_label == "2021"


def test_version_label():
    assert _resolve(TemporalScope.for_version("2021")).version.version_label == "2021"
    assert _resolve(TemporalScope.for_version("v9")).version is None


def test_resolves_each_family_separately():
    other = version("2023", date(2023, 1, 1), None, family="data-privacy-policy")
    results = resolve_versions([*VERSIONS, other], TemporalScope.for_year(2023), today=TODAY)
    assert {r.family_id: r.version.version_label for r in results} == {
        "customer-management-guidelines": "2022",
        "data-privacy-policy": "2023",
    }
    only = resolve_versions(
        [*VERSIONS, other], TemporalScope.current(), today=TODAY, family_id="data-privacy-policy"
    )
    assert [r.family_id for r in only] == ["data-privacy-policy"]


def test_scope_requires_value():
    with pytest.raises(ValueError):
        TemporalScope(ScopeKind.YEAR)
