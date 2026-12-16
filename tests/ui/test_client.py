"""The UI's API client turns every failure into an ApiError the pages can act on."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

from policy_ui.client import ApiError, ErrorKind, PolicyApiClient
from policy_ui.config import UISettings


def client_for(handler: httpx.MockTransport, **settings: object) -> PolicyApiClient:
    return PolicyApiClient(UISettings(**settings), transport=handler)  # type: ignore[arg-type]


def error(status: int, code: str, headers: dict[str, str] | None = None) -> httpx.MockTransport:
    body = {"error": code, "detail": f"{code} detail", "request_id": "req-1"}
    return httpx.MockTransport(lambda _: httpx.Response(status, json=body, headers=headers))


def test_chat_sends_message_session_and_api_key() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["key"] = request.headers.get("X-API-Key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"status": "answered"})

    client = client_for(httpx.MockTransport(handler), api_key="secret")
    assert client.chat("Can I refund?", "s-1") == {"status": "answered"}
    assert seen == {
        "path": "/v1/chat",
        "key": "secret",
        "body": {"message": "Can I refund?", "session_id": "s-1"},
    }


@pytest.mark.parametrize(
    ("status", "code", "kind", "retryable"),
    [
        (503, "llm_unavailable", ErrorKind.OVERLOADED, True),
        (429, "llm_quota_exhausted", ErrorKind.QUOTA, False),
        (422, "invalid_input", ErrorKind.INVALID, False),
        (401, "http_error", ErrorKind.UNAUTHORIZED, False),
        (413, "http_error", ErrorKind.TOO_LARGE, False),
        (500, "internal_error", ErrorKind.SERVER, True),
    ],
)
def test_api_errors_are_classified(
    status: int, code: str, kind: ErrorKind, retryable: bool
) -> None:
    with pytest.raises(ApiError) as caught:
        client_for(error(status, code)).chat("q", None)
    assert caught.value.kind is kind
    assert caught.value.retryable is retryable
    assert caught.value.request_id == "req-1"
    assert caught.value.message == f"{code} detail"


def test_quota_error_keeps_retry_after() -> None:
    transport = error(429, "llm_quota_exhausted", {"Retry-After": "3600"})
    with pytest.raises(ApiError) as caught:
        client_for(transport).chat("q", None)
    assert caught.value.retry_after_s == 3600


def test_network_failures() -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    def slow(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiError) as caught:
        client_for(httpx.MockTransport(refuse)).chat("q", None)
    assert caught.value.kind is ErrorKind.UNREACHABLE and caught.value.retryable
    with pytest.raises(ApiError) as caught:
        client_for(httpx.MockTransport(slow)).chat("q", None)
    assert caught.value.kind is ErrorKind.TIMEOUT


def test_failed_ingestion_reports_the_reason() -> None:
    body = {"filename": "x.pdf", "status": "failed", "error": "no year found in x.pdf"}
    transport = httpx.MockTransport(lambda _: httpx.Response(422, json=body))
    with pytest.raises(ApiError) as caught:
        client_for(transport).upload("x.pdf", b"%PDF-1.7")
    assert caught.value.kind is ErrorKind.INVALID
    assert caught.value.message == "no year found in x.pdf"


def test_upload_sends_only_the_overrides_given() -> None:
    seen: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(201, json={"filename": "p.pdf", "status": "indexed", "chunks": 9})

    result = client_for(httpx.MockTransport(handler)).upload(
        "p.pdf", b"%PDF-1.7", year=2025, effective_from=date(2025, 3, 1)
    )
    assert result["status"] == "indexed"
    body = seen["body"]
    assert b'name="year"' in body and b"2025-03-01" in body
    assert b'name="version_label"' not in body


def test_ready_never_raises() -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    status = client_for(httpx.MockTransport(refuse)).ready()
    assert status["checks"] == {"api": "unreachable"}


def test_greeting_names_the_owner_and_company() -> None:
    assert UISettings().greeting == (
        "Hello! I'm Fenia's assistant for employee questions. "
        "Feel free to ask anything about ApexNova Commerce Group's policy!"
    )


def test_withdraw_calls_delete_on_the_version() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["call"] = f"{request.method} {request.url.raw_path.decode()}"
        return httpx.Response(200, json={"version_id": "v 1", "status": "withdrawn"})

    client_for(httpx.MockTransport(handler)).withdraw("v 1")
    assert seen["call"] == "DELETE /v1/documents/v%201"
