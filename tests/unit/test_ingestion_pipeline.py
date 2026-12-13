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
