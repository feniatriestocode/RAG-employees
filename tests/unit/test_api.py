"""REST API tests: the real app and agent graph, with a scripted LLM and fake storage."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rag.api.app import create_app
from rag.config import Settings
from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError
from rag.generation.schemas import DraftAnswer, Judgement, QueryAnalysis
from rag.ingestion.pipeline import IngestResult, IngestStatus
from tests.conftest import version
from tests.unit.test_agent import (
    ALL_SUPPORTED,
    GOOD,
    V2020,
    V2024,
    FakeRepo,
    ScriptedLLM,
    analysis,
    finish,
    make_agent,
)


class FakeIngestion:
    def __init__(self, status: IngestStatus = IngestStatus.INDEXED) -> None:
        self.status = status
        self.calls: list[tuple[Path, Any]] = []

    def ingest_file(self, path: Path, overrides: Any = None) -> IngestResult:
        self.calls.append((path, overrides))
        error = f"{path.name} is not a PDF file" if self.status is IngestStatus.FAILED else None
        version = None if error else "uploaded-2025"
        return IngestResult(str(path), self.status, version, 0 if error else 12, error=error)

    def withdraw(self, version_id: str) -> Any:
        if version_id != "customer-management-guidelines-2024":
            return None
        return version("2024", date(2024, 1, 1), None)


@dataclass
class FakeServices:
    settings: Settings
    agent: Any
    repository: Any = field(default_factory=FakeRepo)
    ingestion: Any = field(default_factory=FakeIngestion)
    db_up: bool = True

    def ping_database(self) -> None:
        if not self.db_up:
            raise ConnectionError("db down")

    def close(self) -> None:
        pass


def answering_llm(turns: int = 1) -> ScriptedLLM:
    return (
        ScriptedLLM()
        .add(QueryAnalysis, *[analysis()] * turns)
        .add("tools", *[finish()] * turns)
        .add(DraftAnswer, *[GOOD] * turns)
        .add(Judgement, *[ALL_SUPPORTED] * turns)
    )


def client_for(llm: ScriptedLLM, tmp_path: Path, **settings: Any) -> tuple[TestClient, Any]:
    s = Settings(
        _env_file=None,
        memory_backend="memory",
        google_api_key=SecretStr("test"),
        upload_dir=tmp_path / "uploads",
        **settings,
    )
    agent, _ = make_agent(llm)
    services = FakeServices(settings=s, agent=agent)
    return TestClient(create_app(services), raise_server_exceptions=False), services


QUESTION = "Based on the 2020 policy, can I refund after 10 days without a receipt?"


def test_chat_returns_structured_cited_answer(tmp_path):
    client, _ = client_for(answering_llm(), tmp_path)
    r = client.post("/v1/chat", json={"message": QUESTION, "session_id": "s-1"})

    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    assert body["session_id"] == "s-1"
    assert body["verification"]["status"] == "passed"
    assert body["decision"]["text"] == "Decline the refund."
    assert body["citations"][0]["document"] == V2020.title
    assert body["policy_versions"][0]["version_id"] == V2020.version_id
    assert r.headers["X-Request-ID"]


def test_follow_up_and_history_use_the_same_session(tmp_path):
    client, _ = client_for(answering_llm(2), tmp_path)
    first = client.post("/v1/chat", json={"message": QUESTION}).json()
    sid = first["session_id"]
    client.post("/v1/chat", json={"message": "And store credit?", "session_id": sid})

    history = client.get(f"/v1/sessions/{sid}/history").json()
    assert [t["role"] for t in history["turns"]] == ["user", "assistant"] * 2
    assert history["turns"][2]["content"] == "And store credit?"
    assert client.get("/v1/sessions/unknown/history").json()["turns"] == []


def test_request_id_is_propagated(tmp_path):
    client, _ = client_for(answering_llm(), tmp_path)
    r = client.post("/v1/chat", json={"message": QUESTION}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    # Values that could pollute logs are replaced.
    r = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["X-Request-ID"] != "bad id\nwith newline"


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "x" * 2001},
        {"message": "ok", "session_id": "../etc/passwd"},
        {},
    ],
)
def test_invalid_requests_get_422_with_error_body(tmp_path, payload):
    client, _ = client_for(ScriptedLLM(), tmp_path)
    r = client.post("/v1/chat", json=payload)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_input"
    assert r.json()["request_id"]


def test_blank_question_is_rejected_by_the_agent(tmp_path):
    client, _ = client_for(ScriptedLLM(), tmp_path)
    r = client.post("/v1/chat", json={"message": "    "})
    assert r.status_code == 422
    assert "empty" in r.json()["detail"]


def test_llm_outage_maps_to_503_with_retry_after(tmp_path):
    llm = ScriptedLLM().add(QueryAnalysis, LLMUnavailableError("all models overloaded"))
    client, _ = client_for(llm, tmp_path)
    r = client.post("/v1/chat", json={"message": QUESTION})
    assert r.status_code == 503
    assert r.json()["error"] == "llm_unavailable"
    assert r.headers["Retry-After"] == "30"


def test_used_up_daily_quota_maps_to_429_until_the_reset(tmp_path):
    llm = ScriptedLLM().add(QueryAnalysis, LLMQuotaExceededError("PerDay quota"))
    client, _ = client_for(llm, tmp_path)
    r = client.post("/v1/chat", json={"message": QUESTION})
    assert r.status_code == 429
    assert r.json()["error"] == "llm_quota_exhausted"
    assert 0 < int(r.headers["Retry-After"]) <= 25 * 3600


def test_unexpected_errors_do_not_leak_details(tmp_path):
    llm = ScriptedLLM().add(QueryAnalysis, RuntimeError("password=hunter2 in stack"))
    client, _ = client_for(llm, tmp_path)
    r = client.post("/v1/chat", json={"message": QUESTION})
    assert r.status_code == 500
    assert "hunter2" not in r.text
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def test_api_key_is_enforced_when_configured(tmp_path):
    client, _ = client_for(answering_llm(), tmp_path, api_key=SecretStr("s3cret"))
    assert client.get("/v1/policies").status_code == 401
    assert client.get("/v1/policies", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/policies", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # probes stay open


def test_lists_policy_versions_with_validity(tmp_path):
    client, _ = client_for(ScriptedLLM(), tmp_path)
    versions = client.get("/v1/policies").json()
    assert [v["year"] for v in versions] == [2020, 2024]
    assert versions[0]["effective_to"] == V2024.effective_from.isoformat()
    assert versions[1]["effective_to"] is None


def _pdf(name: str = "Guidelines 2025.pdf", data: bytes = b"%PDF-1.7 test") -> dict[str, Any]:
    return {"file": (name, io.BytesIO(data), "application/pdf")}


def test_upload_indexes_pdf_with_overrides(tmp_path):
    client, services = client_for(ScriptedLLM(), tmp_path)
    r = client.post("/v1/documents", files=_pdf(), data={"year": "2025", "version_label": "2025"})
    assert r.status_code == 201
    assert r.json() == {
        "filename": "Guidelines 2025.pdf",
        "status": "indexed",
        "version_id": "uploaded-2025",
        "chunks": 12,
        "error": None,
    }
    saved, overrides = services.ingestion.calls[0]
    assert saved.parent == tmp_path / "uploads" and saved.name.startswith("Guidelines_2025-")
    assert overrides.year == 2025 and overrides.version_label == "2025"


def test_upload_duplicate_returns_200(tmp_path):
    client, services = client_for(ScriptedLLM(), tmp_path)
    services.ingestion = FakeIngestion(IngestStatus.SKIPPED_DUPLICATE)
    assert client.post("/v1/documents", files=_pdf()).status_code == 200
    assert list((tmp_path / "uploads").iterdir()) == []  # the stored original is enough


def test_upload_rejections(tmp_path):
    client, services = client_for(ScriptedLLM(), tmp_path, max_upload_mb=1)
    assert client.post("/v1/documents", files=_pdf("notes.txt")).status_code == 422
    big = _pdf(data=b"%PDF-" + b"0" * (1024 * 1024 + 1))
    assert client.post("/v1/documents", files=big).status_code == 413
    services.ingestion = FakeIngestion(IngestStatus.FAILED)
    r = client.post("/v1/documents", files=_pdf())
    assert r.status_code == 422
    assert r.json()["error"] == "Guidelines 2025.pdf is not a PDF file"
    assert list((tmp_path / "uploads").iterdir()) == []  # nothing left behind


def test_health_and_readiness(tmp_path):
    client, services = client_for(ScriptedLLM(), tmp_path)
    assert client.get("/health").json() == {"status": "ok", "checks": {}}
    assert client.get("/ready").status_code == 200
    services.db_up = False
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["database"].startswith("error")


def test_openapi_schema_documents_the_endpoints(tmp_path):
    client, _ = client_for(ScriptedLLM(), tmp_path)
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/v1/chat", "/v1/policies", "/v1/documents", "/health", "/ready"} <= set(paths)


def test_withdraw_document(tmp_path):
    client, _ = client_for(ScriptedLLM(), tmp_path)
    r = client.delete("/v1/documents/customer-management-guidelines-2024")
    assert r.status_code == 200
    assert r.json() == {
        "version_id": "customer-management-guidelines-2024",
        "title": "customer-management-guidelines - 2024",
        "status": "withdrawn",
    }
    missing = client.delete("/v1/documents/nope")
    assert missing.status_code == 404
    assert missing.json()["error"] == "http_error"


def test_withdraw_needs_the_api_key(tmp_path):
    client, _ = client_for(ScriptedLLM(), tmp_path, api_key=SecretStr("k"))
    assert client.delete("/v1/documents/customer-management-guidelines-2024").status_code == 401
