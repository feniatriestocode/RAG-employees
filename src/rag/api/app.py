"""FastAPI application: the Policy Query REST API.

Run locally:  uvicorn rag.api.app:app --port 8000   (OpenAPI docs at /docs)
"""

from __future__ import annotations

import logging
import re
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Annotated, Any, Protocol
from zoneinfo import ZoneInfo

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from rag.agent.service import InvalidQuestionError, PolicyAgent
from rag.api.middleware import REQUEST_ID_HEADER, RequestContextMiddleware, request_id_var
from rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentIngestOut,
    DocumentWithdrawOut,
    ErrorBody,
    HealthOut,
    PolicyVersionOut,
    SessionHistory,
    TurnOut,
)
from rag.config import Settings, get_settings
from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError
from rag.ingestion.metadata import MetadataOverrides
from rag.ingestion.pipeline import IngestionService, IngestStatus
from rag.logging_config import configure_logging
from rag.vectorstore.repository import PolicyRepository

logger = logging.getLogger(__name__)

SESSION_PATH = r"^[A-Za-z0-9_-]{1,64}$"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_PACIFIC = ZoneInfo("America/Los_Angeles")


class AppServices(Protocol):
    """What the API needs from the composition root (lets tests pass fakes)."""

    settings: Settings

    @property
    def agent(self) -> PolicyAgent: ...

    @property
    def repository(self) -> PolicyRepository: ...

    @property
    def ingestion(self) -> IngestionService: ...

    def ping_database(self) -> None: ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------- dependencies


def get_services(request: Request) -> AppServices:
    services: AppServices = request.app.state.services
    return services


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = get_services(request).settings.api_key
    if expected is None:
        return
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode(), expected.get_secret_value().encode()
    ):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key")


Services = Annotated[AppServices, Depends(get_services)]


# ---------------------------------------------------------------------- routes

v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])
ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorBody},
    422: {"model": ErrorBody},
    503: {"model": ErrorBody, "description": "The language model is temporarily unavailable"},
}


@v1.post("/chat", response_model=ChatResponse, responses=ERRORS, tags=["chat"])
def chat(body: ChatRequest, services: Services) -> ChatResponse:
    """Ask a policy question. Reuse `session_id` for follow-up questions."""
    return services.agent.ask(body.message, body.session_id, request_id=request_id_var.get())


@v1.get("/sessions/{session_id}/history", response_model=SessionHistory, tags=["chat"])
def session_history(session_id: str, services: Services) -> SessionHistory:
    if not re.match(SESSION_PATH, session_id):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid session id")
    turns = [TurnOut(**t) for t in services.agent.history(session_id)]
    return SessionHistory(session_id=session_id, turns=turns)


@v1.get("/policies", response_model=list[PolicyVersionOut], tags=["documents"])
def list_policies(services: Services) -> list[PolicyVersionOut]:
    """Indexed policy versions and the dates each one was in effect."""
    return [
        PolicyVersionOut(
            version_id=v.version_id,
            family_id=v.family_id,
            title=v.title,
            version_label=v.version_label,
            year=v.year,
            effective_from=v.effective_from,
            effective_to=v.effective_to,
            page_count=v.page_count,
        )
        for v in services.repository.list_versions()
    ]


@v1.post(
    "/documents",
    response_model=DocumentIngestOut,
    status_code=status.HTTP_201_CREATED,
    responses={
        **ERRORS,
        200: {"model": DocumentIngestOut, "description": "Already indexed, or restored"},
        413: {"model": ErrorBody},
    },
    tags=["documents"],
)
def upload_document(
    services: Services,
    file: Annotated[UploadFile, File(description="Policy document (PDF)")],
    year: Annotated[int | None, Form(ge=1950, le=2100)] = None,
    version_label: Annotated[str | None, Form(max_length=40)] = None,
    effective_from: Annotated[date | None, Form()] = None,
) -> JSONResponse:
    """Upload a policy PDF and index it immediately so the agent can use it."""
    settings = services.settings
    original = file.filename or "upload.pdf"
    if not original.lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "only PDF files are accepted")
    path = _save_upload(file, settings.upload_dir, settings.max_upload_mb)
    try:
        result = services.ingestion.ingest_file(
            path,
            MetadataOverrides(
                year=year, version_label=version_label, effective_from=effective_from
            ),
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if result.status is not IngestStatus.INDEXED:
        # Keep only files that back an indexed version (duplicates are already stored).
        path.unlink(missing_ok=True)
    body = DocumentIngestOut(
        filename=original,
        status=result.status.value,
        version_id=result.version_id,
        chunks=result.chunks,
        # Report problems against the uploader's file name, not our internal one.
        error=result.error.replace(path.name, original) if result.error else None,
    )
    code = {
        IngestStatus.INDEXED: status.HTTP_201_CREATED,
        IngestStatus.SKIPPED_DUPLICATE: status.HTTP_200_OK,
        IngestStatus.RESTORED: status.HTTP_200_OK,
        IngestStatus.FAILED: status.HTTP_422_UNPROCESSABLE_CONTENT,
    }[result.status]
    return JSONResponse(body.model_dump(mode="json"), status_code=code)


@v1.delete(
    "/documents/{version_id}",
    response_model=DocumentWithdrawOut,
    responses={**ERRORS, 404: {"model": ErrorBody}},
    tags=["documents"],
)
def withdraw_document(version_id: str, services: Services) -> DocumentWithdrawOut:
    """Withdraw a policy version: the assistant stops answering from it right away.

    Nothing is erased, so earlier answers in the audit log stay traceable. Uploading the
    same file again restores it. To erase a version for good, use `rag withdraw --purge`.
    """
    version = services.ingestion.withdraw(version_id)
    if version is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no indexed version {version_id!r}")
    return DocumentWithdrawOut(version_id=version.version_id, title=version.title)


def _save_upload(file: UploadFile, directory: Path, max_mb: int) -> Path:
    """Stream the upload to disk under a unique, sanitised name; enforce the size limit."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = _SAFE_NAME.sub("_", Path(file.filename or "upload").stem)[:80] or "upload"
    path = directory / f"{stem}-{uuid.uuid4().hex[:8]}.pdf"
    limit = max_mb * 1024 * 1024
    written = 0
    with path.open("wb") as out:
        while chunk := file.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                out.close()
                path.unlink(missing_ok=True)
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE, f"file is larger than {max_mb} MB"
                )
            out.write(chunk)
    return path


ops = APIRouter(tags=["operations"])


@ops.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """Liveness: the process is up."""
    return HealthOut(status="ok")


@ops.get("/ready", response_model=HealthOut, responses={503: {"model": HealthOut}})
def ready(services: Services) -> JSONResponse:
    """Readiness: dependencies needed to answer questions are available."""
    checks: dict[str, str] = {}
    try:
        services.ping_database()
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    s = services.settings
    if s.llm_provider == "demo":
        checks["llm"] = "demo"
    else:
        checks["llm"] = "configured" if s.google_api_key else "missing GOOGLE_API_KEY"
    ok = checks["database"] == "ok" and checks["llm"] in ("configured", "demo")
    body = HealthOut(status="ok" if ok else "unavailable", checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


# ---------------------------------------------------------------------- errors


def _error(code: int, error: str, detail: str | None = None) -> JSONResponse:
    request_id = request_id_var.get()
    body = ErrorBody(error=error, detail=detail, request_id=request_id)
    headers = {REQUEST_ID_HEADER: request_id} if request_id else {}
    return JSONResponse(body.model_dump(), status_code=code, headers=headers)


def next_quota_reset(now: datetime | None = None) -> datetime:
    """When the Gemini free tier's daily quota resets: the next midnight, Pacific time."""
    now = now or datetime.now(UTC)
    local = now.astimezone(_PACIFIC)
    midnight = datetime.combine(local.date() + timedelta(days=1), time.min, tzinfo=_PACIFIC)
    return midnight.astimezone(UTC)


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(LLMQuotaExceededError)
    async def llm_quota(_: Request, exc: LLMQuotaExceededError) -> JSONResponse:
        logger.warning("LLM daily quota used up: %s", exc)
        reset = next_quota_reset()
        response = _error(
            429,
            "llm_quota_exhausted",
            "The language model's daily quota is used up. "
            f"It resets at {reset.strftime('%Y-%m-%dT%H:%M:%SZ')}.",
        )
        response.headers["Retry-After"] = str(
            max(1, int((reset - datetime.now(UTC)).total_seconds()))
        )
        return response

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
        logger.warning("LLM unavailable: %s", exc)
        response = _error(
            503,
            "llm_unavailable",
            "The language model is temporarily unavailable. Please retry shortly.",
        )
        response.headers["Retry-After"] = "30"
        return response

    @app.exception_handler(InvalidQuestionError)
    async def invalid_question(_: Request, exc: InvalidQuestionError) -> JSONResponse:
        return _error(422, "invalid_input", str(exc))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()
        )
        return _error(422, "invalid_input", problems)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))


# ---------------------------------------------------------------------- app factory


def create_app(services: AppServices | None = None) -> FastAPI:
    """Build the app. Pass `services` to inject fakes (tests); otherwise built at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is not None:  # injected (tests): the caller owns its lifecycle
            yield
            return
        from rag.services import build_services

        built = build_services()
        if built.settings.warm_up_models:
            # Load models and open pools now, so the first request is not slow.
            _ = built.retriever, built.agent
        app.state.services = built
        logger.info("API ready")
        try:
            yield
        finally:
            built.close()

    settings = services.settings if services is not None else get_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(
        title="Policy Query API",
        version="0.1.0",
        description="Agentic, version-aware answers to employee policy questions, with "
        "citations and verification.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
    if services is not None:
        app.state.services = services
    _install_error_handlers(app)
    app.include_router(v1)
    app.include_router(ops)
    return app


def __getattr__(name: str) -> Any:
    """`rag.api.app:app` for uvicorn, built on first access so imports stay side-effect free."""
    if name == "app":
        globals()["app"] = application = create_app()
        return application
    raise AttributeError(name)
