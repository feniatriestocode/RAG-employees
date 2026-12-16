"""HTTP client for the Policy Query API.

Every failure becomes an `ApiError` with a `kind` the UI can act on (retry now, retry
tomorrow, fix the input...), so pages never deal with raw HTTP or network exceptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any
from urllib.parse import quote

import httpx

from policy_ui.config import UISettings


class ErrorKind(StrEnum):
    UNREACHABLE = "unreachable"  # API down or wrong URL
    TIMEOUT = "timeout"
    OVERLOADED = "overloaded"  # LLM temporarily unavailable: retrying soon can work
    QUOTA = "quota"  # LLM daily quota used up: retrying today will not work
    INVALID = "invalid"  # the request itself is wrong (fix the input)
    UNAUTHORIZED = "unauthorized"
    TOO_LARGE = "too_large"
    SERVER = "server"  # unexpected error on the API side


RETRYABLE = {ErrorKind.UNREACHABLE, ErrorKind.TIMEOUT, ErrorKind.OVERLOADED, ErrorKind.SERVER}


@dataclass
class ApiError(Exception):
    kind: ErrorKind
    message: str
    status_code: int | None = None
    retry_after_s: int | None = None
    request_id: str | None = None

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE

    def __str__(self) -> str:
        return self.message


_BY_CODE = {
    "llm_unavailable": ErrorKind.OVERLOADED,
    "llm_quota_exhausted": ErrorKind.QUOTA,
    "invalid_input": ErrorKind.INVALID,
    "internal_error": ErrorKind.SERVER,
}
_BY_STATUS = {
    401: ErrorKind.UNAUTHORIZED,
    404: ErrorKind.INVALID,
    403: ErrorKind.UNAUTHORIZED,
    413: ErrorKind.TOO_LARGE,
    415: ErrorKind.INVALID,
    422: ErrorKind.INVALID,
    429: ErrorKind.QUOTA,
    503: ErrorKind.OVERLOADED,
}


def error_from_response(response: httpx.Response) -> ApiError:
    try:
        body: dict[str, Any] = response.json()
    except ValueError:
        body = {}
    if body.get("status") == "failed":  # a document that could not be ingested
        code, detail = "invalid_input", body.get("error")
    else:  # the API's standard error shape: {error: <code>, detail, request_id}
        code, detail = str(body.get("error", "")), body.get("detail")
    kind = _BY_CODE.get(code) or _BY_STATUS.get(response.status_code) or ErrorKind.SERVER
    retry_after = response.headers.get("Retry-After")
    return ApiError(
        kind=kind,
        message=str(detail or response.reason_phrase or "Request failed"),
        status_code=response.status_code,
        retry_after_s=int(retry_after) if retry_after and retry_after.isdigit() else None,
        request_id=body.get("request_id") or response.headers.get("X-Request-ID"),
    )


class PolicyApiClient:
    def __init__(self, settings: UISettings, transport: httpx.BaseTransport | None = None) -> None:
        self._settings = settings
        headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
        self._http = httpx.Client(
            base_url=settings.api_url, headers=headers, timeout=15.0, transport=transport
        )

    # ---- endpoints

    def chat(self, message: str, session_id: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {"message": message}
        if session_id:
            payload["session_id"] = session_id
        return dict(
            self._request("POST", "/v1/chat", json=payload, timeout=self._settings.chat_timeout_s)
        )

    def history(self, session_id: str) -> list[dict[str, str]]:
        body = self._request("GET", f"/v1/sessions/{session_id}/history")
        return list(body.get("turns", []))

    def policies(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/v1/policies"))

    def upload(
        self,
        filename: str,
        content: bytes,
        *,
        year: int | None = None,
        version_label: str | None = None,
        effective_from: date | None = None,
    ) -> dict[str, Any]:
        form = {
            k: str(v)
            for k, v in {
                "year": year,
                "version_label": version_label,
                "effective_from": effective_from.isoformat() if effective_from else None,
            }.items()
            if v not in (None, "")
        }
        return dict(
            self._request(
                "POST",
                "/v1/documents",
                files={"file": (filename, content, "application/pdf")},
                data=form,
                timeout=self._settings.upload_timeout_s,
            )
        )

    def withdraw(self, version_id: str) -> dict[str, Any]:
        return dict(self._request("DELETE", f"/v1/documents/{quote(version_id, safe='')}"))

    def ready(self) -> dict[str, Any]:
        """Readiness checks. Never raises: a down API is reported as a check."""
        try:
            response = self._http.get("/ready", timeout=5.0)
            body = response.json()
            return dict(body) if isinstance(body, dict) else {"status": "unavailable"}
        except (httpx.HTTPError, ValueError):
            return {"status": "unavailable", "checks": {"api": "unreachable"}}

    # ---- plumbing

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError(ErrorKind.TIMEOUT, "The assistant took too long to answer.") from exc
        except httpx.TransportError as exc:
            raise ApiError(
                ErrorKind.UNREACHABLE, f"Can't reach the API at {self._settings.api_url}."
            ) from exc
        if response.is_error:
            raise error_from_response(response)
        return response.json()

    def close(self) -> None:
        self._http.close()
