"""End-to-end checks against a real Postgres and the provided policy PDFs.

Run with: docker compose up -d db && pytest -m integration
"""

import itertools
from datetime import date
from pathlib import Path

import pytest

from rag.config import Settings
from rag.retrieval.versioning import TemporalScope, resolve_versions
from rag.services import Services

PDF_DIR = Path(__file__).parents[2] / "data" / "raw" / "PDF"
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def services():
    if not any(PDF_DIR.glob("*.pdf")):
        pytest.skip("policy PDFs not present in data/raw/PDF")
    svc = Services(Settings())
    try:
        _ = svc.pool
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"database not reachable: {exc}")
    svc.ingestion.ingest_directory(PDF_DIR)  # idempotent
    yield svc
    svc.close()


def _version_ids(services, scope):
    res = resolve_versions(services.repository.list_versions(), scope, today=date.today())
    return [r.version.version_id for r in res if r.version]


def test_validity_windows_are_contiguous(services):
    versions = services.repository.list_versions("customer-management-guidelines")
    assert [v.year for v in versions] == [2020, 2021, 2022, 2024]
    for prev, nxt in itertools.pairwise(versions):
        assert prev.effective_to == nxt.effective_from
    assert versions[-1].effective_to is None


def test_2020_refund_question_retrieves_2020_refund_section(services):
    ids = _version_ids(services, TemporalScope.for_year(2020))
    hits = services.retriever.search(
        "customer wants a refund after 10 days without a receipt", ids, top_k=3
    )
    assert hits[0].chunk.version_id == "customer-management-guidelines-2020"
    assert hits[0].chunk.section_title == "Refund Policy"
    assert "7-day" in hits[0].chunk.text
    assert all(h.chunk.version_id in ids for h in hits)


def test_2022_bank_statement_rule_is_found(services):
    ids = _version_ids(services, TemporalScope.for_year(2022))
    hits = services.retriever.search("can a bank statement be used as proof of purchase", ids)
    assert any("bank or card statement" in h.chunk.text for h in hits[:2])
