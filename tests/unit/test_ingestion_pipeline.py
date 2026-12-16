from pathlib import Path

import numpy as np

from rag.config import Settings
from rag.ingestion.pipeline import IngestionService, IngestStatus
from tests.conftest import version

SPEC = [
    ("org", "ApexNova Commerce Group"),
    ("title", "Customer Management Guidelines - 2020"),
    ("heading", "1. Refund Policy"),
    ("body", "Refunds are permitted within 7 days. A paper receipt is required."),
]


class FakeRepo:
    def __init__(self, existing=None):
        self.existing = existing
        self.saved = None

    def find_version_by_sha256(self, sha256):
        return self.existing

    def save_indexed_version(self, meta, **kwargs):
        self.saved = (meta, kwargs)

    def reinstate_version(self, version_id):
        self.reinstated = version_id

    def purge_version(self, version_id):
        return self.existing


class FakeEmbedder:
    model_name, dimension = "fake", 4

    def embed_documents(self, texts):
        return [np.ones(4, dtype=np.float32) for _ in texts]


def _service(repo):
    return IngestionService(repo, FakeEmbedder(), Settings(_env_file=None))  # type: ignore[arg-type]


def test_indexes_new_pdf(make_pdf):
    repo = FakeRepo()
    result = _service(repo).ingest_file(make_pdf("g2020.pdf", SPEC))
    assert result.status is IngestStatus.INDEXED
    assert result.version_id == "customer-management-guidelines-2020"
    meta, kwargs = repo.saved
    assert meta.year == 2020
    assert len(kwargs["chunks"]) == len(kwargs["embeddings"]) == result.chunks == 1
    assert kwargs["chunks"][0].section_title == "Refund Policy"


def test_skips_identical_file(make_pdf):
    from datetime import date

    repo = FakeRepo(existing=version("2020", date(2020, 1, 1), None))
    result = _service(repo).ingest_file(make_pdf("g2020.pdf", SPEC))
    assert result.status is IngestStatus.SKIPPED_DUPLICATE
    assert repo.saved is None


def test_rejects_non_pdf(tmp_path: Path):
    fake = tmp_path / "notes.pdf"
    fake.write_text("hello")
    result = _service(FakeRepo()).ingest_file(fake)
    assert result.status is IngestStatus.FAILED
    assert "not a PDF" in result.error


def test_directory_only_picks_pdfs(make_pdf, tmp_path: Path):
    make_pdf("g2020.pdf", SPEC)
    (tmp_path / "readme.txt").write_text("ignore me")
    results = _service(FakeRepo()).ingest_directory(tmp_path)
    assert [Path(r.source).name for r in results] == ["g2020.pdf"]


def test_same_file_as_a_withdrawn_version_restores_it(make_pdf):
    from dataclasses import replace
    from datetime import date

    from rag.models import VersionStatus

    withdrawn = replace(version("2020", date(2020, 1, 1), None), status=VersionStatus.WITHDRAWN)
    repo = FakeRepo(existing=withdrawn)
    result = _service(repo).ingest_file(make_pdf("g2020.pdf", SPEC))
    assert result.status is IngestStatus.RESTORED
    assert repo.reinstated == withdrawn.version_id
    assert repo.saved is None  # nothing re-parsed or re-embedded


def test_purge_deletes_only_our_own_uploads(tmp_path: Path):
    from dataclasses import replace
    from datetime import date

    uploads, elsewhere = tmp_path / "uploads", tmp_path / "raw"
    uploads.mkdir()
    elsewhere.mkdir()
    service = IngestionService(
        FakeRepo(), FakeEmbedder(), Settings(_env_file=None, upload_dir=uploads)
    )  # type: ignore[arg-type]
    for folder, deleted in ((uploads, True), (elsewhere, False)):
        pdf = folder / "p.pdf"
        pdf.write_bytes(b"%PDF-1.7")
        service._repo = FakeRepo(
            existing=replace(version("2020", date(2020, 1, 1), None), source_uri=str(pdf))
        )
        _, removed = service.purge("customer-management-guidelines-2020")
        assert removed is deleted
        assert pdf.exists() is not deleted
