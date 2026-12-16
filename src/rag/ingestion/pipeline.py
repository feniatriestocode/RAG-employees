"""Ingestion pipeline: PDF -> parse -> metadata -> chunks -> embeddings -> atomic store.

Idempotent: a file whose SHA-256 is already indexed is skipped, so re-running ingestion
over a folder (or retrying a failed job) is always safe.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rag.config import Settings
from rag.embeddings.encoder import Embedder
from rag.ingestion.chunking import chunk_section, embedding_text
from rag.ingestion.loaders import PARSER_VERSION, PdfParseError, parse_pdf
from rag.ingestion.metadata import MetadataError, MetadataOverrides, extract_metadata
from rag.models import Chunk, DocumentVersion, VersionStatus
from rag.vectorstore.repository import PolicyRepository

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 200 * 1024 * 1024  # guard against accidental huge uploads
_PDF_MAGIC = b"%PDF-"


class IngestStatus(StrEnum):
    INDEXED = "indexed"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    RESTORED = "restored"  # the same file had been withdrawn: it is back in service
    FAILED = "failed"


@dataclass(frozen=True)
class IngestResult:
    source: str
    status: IngestStatus
    version_id: str | None = None
    chunks: int = 0
    seconds: float = 0.0
    error: str | None = None


class IngestionError(Exception):
    """A document was rejected; the message is safe to show to the uploader."""


class IngestionService:
    def __init__(self, repo: PolicyRepository, embedder: Embedder, settings: Settings) -> None:
        self._repo = repo
        self._embedder = embedder
        self._settings = settings

    def ingest_file(self, path: Path, overrides: MetadataOverrides | None = None) -> IngestResult:
        started = time.perf_counter()
        try:
            return self._ingest(path, overrides, started)
        except (IngestionError, PdfParseError, MetadataError) as exc:
            logger.warning("rejected %s: %s", path.name, exc)
            return IngestResult(
                str(path),
                IngestStatus.FAILED,
                error=str(exc),
                seconds=time.perf_counter() - started,
            )

    def withdraw(self, version_id: str) -> DocumentVersion | None:
        """Stop answering from a version (reversible: upload the same file to restore it)."""
        return self._repo.withdraw_version(version_id)

    def purge(self, version_id: str) -> tuple[DocumentVersion | None, bool]:
        """Delete a version, its chunks and embeddings for good.

        The stored PDF is deleted too, but only if it is one of our uploads (inside
        UPLOAD_DIR): source files elsewhere belong to someone else. Returns the deleted
        version (None if unknown) and whether a file was removed.
        """
        version = self._repo.purge_version(version_id)
        if version is None:
            return None, False
        source = Path(version.source_uri).resolve()
        uploads = self._settings.upload_dir.resolve()
        if source.is_relative_to(uploads) and source.is_file():
            source.unlink()
            return version, True
        return version, False

    def ingest_directory(self, directory: Path) -> list[IngestResult]:
        files = sorted(p for p in directory.rglob("*") if p.suffix.lower() == ".pdf")
        if not files:
            logger.warning("no PDF files found under %s", directory)
        return [self.ingest_file(p) for p in files]

    def _ingest(
        self, path: Path, overrides: MetadataOverrides | None, started: float
    ) -> IngestResult:
        sha256 = _validate_and_hash(path)

        existing = self._repo.find_version_by_sha256(sha256)
        if existing is not None and existing.status is VersionStatus.WITHDRAWN:
            self._repo.reinstate_version(existing.version_id)
            logger.info("restored %s: identical to withdrawn %s", path.name, existing.version_id)
            return IngestResult(
                str(path),
                IngestStatus.RESTORED,
                version_id=existing.version_id,
                seconds=time.perf_counter() - started,
            )
        if existing is not None:
            logger.info(
                "skip %s: identical file already indexed as %s", path.name, existing.version_id
            )
            return IngestResult(
                str(path),
                IngestStatus.SKIPPED_DUPLICATE,
                version_id=existing.version_id,
                seconds=time.perf_counter() - started,
            )

        parsed = parse_pdf(path)
        meta = extract_metadata(parsed, path, overrides)
        if not parsed.sections:
            raise IngestionError(f"{path.name}: no text sections found")

        s = self._settings
        chunks: list[Chunk] = []
        for section in parsed.sections:
            chunks.extend(
                chunk_section(
                    section,
                    meta.version_id,
                    target_words=s.chunk_target_words,
                    max_words=s.chunk_max_words,
                    overlap_sentences=s.chunk_overlap_sentences,
                )
            )
        embeddings = self._embedder.embed_documents([embedding_text(c, meta.title) for c in chunks])

        self._repo.save_indexed_version(
            meta,
            source_uri=str(path.resolve()),
            sha256=sha256,
            page_count=parsed.page_count,
            parser_version=PARSER_VERSION,
            embedding_model=self._embedder.model_name,
            chunks=chunks,
            embeddings=embeddings,
        )
        seconds = time.perf_counter() - started
        logger.info(
            "indexed %s as %s: %d sections, %d chunks in %.1fs",
            path.name,
            meta.version_id,
            len(parsed.sections),
            len(chunks),
            seconds,
        )
        return IngestResult(
            str(path),
            IngestStatus.INDEXED,
            version_id=meta.version_id,
            chunks=len(chunks),
            seconds=seconds,
        )


def _validate_and_hash(path: Path) -> str:
    """Check the file is a plausible PDF and return its SHA-256 (streamed, constant memory)."""
    if not path.is_file():
        raise IngestionError(f"{path} is not a file")
    size = path.stat().st_size
    if size == 0:
        raise IngestionError(f"{path.name} is empty")
    if size > MAX_FILE_BYTES:
        raise IngestionError(f"{path.name} is larger than {MAX_FILE_BYTES // 2**20} MiB")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        head = fh.read(len(_PDF_MAGIC))
        if head != _PDF_MAGIC:
            raise IngestionError(f"{path.name} is not a PDF file")
        digest.update(head)
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
