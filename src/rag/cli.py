"""Command-line interface: `rag --help`."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import typer

from rag.config import get_settings
from rag.generation.llm import LLMQuotaExceededError, LLMUnavailableError
from rag.ingestion.metadata import MetadataOverrides
from rag.ingestion.pipeline import IngestStatus
from rag.logging_config import configure_logging
from rag.retrieval.versioning import TemporalScope, resolve_versions
from rag.services import build_services

app = typer.Typer(help="Policy assistant: ingestion and retrieval tools.", no_args_is_help=True)


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    s = get_settings()
    configure_logging("DEBUG" if verbose else s.log_level, s.log_json)


@app.command("init-db")
def init_db() -> None:
    """Create the database schema (idempotent)."""
    services = build_services()
    try:
        _ = services.pool
        typer.echo("schema ready")
    finally:
        services.close()


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(exists=True, help="A PDF file or a folder of PDFs")],
    year: Annotated[int | None, typer.Option(help="Override the policy year")] = None,
    version: Annotated[str | None, typer.Option(help="Override the version label")] = None,
    family: Annotated[str | None, typer.Option(help="Override the policy family name")] = None,
    effective_from: Annotated[
        str | None, typer.Option(help="Override the effective date (YYYY-MM-DD)")
    ] = None,
) -> None:
    """Ingest one PDF or every PDF under a folder."""
    services = build_services()
    try:
        if path.is_dir():
            if any(v is not None for v in (year, version, family, effective_from)):
                raise typer.BadParameter("metadata overrides apply to a single file only")
            results = services.ingestion.ingest_directory(path)
        else:
            overrides = MetadataOverrides(
                family_name=family,
                year=year,
                version_label=version,
                effective_from=date.fromisoformat(effective_from) if effective_from else None,
            )
            results = [services.ingestion.ingest_file(path, overrides)]
        for r in results:
            detail = r.error or f"{r.version_id} ({r.chunks} chunks, {r.seconds:.1f}s)"
            typer.echo(f"{r.status.value:<18} {Path(r.source).name}: {detail}")
        if any(r.status is IngestStatus.FAILED for r in results):
            raise typer.Exit(code=1)
    finally:
        services.close()


@app.command()
def versions(
    show_all: Annotated[bool, typer.Option("--all", help="Also list withdrawn versions")] = False,
) -> None:
    """List indexed policy versions and their validity windows."""
    services = build_services()
    try:
        for v in services.repository.list_versions(indexed_only=not show_all):
            until = v.effective_to.isoformat() if v.effective_to else "now"
            flag = "" if v.status.value == "indexed" else f"  [{v.status.value}]"
            typer.echo(f"{v.version_id:<45} {v.effective_from} -> {until:<10} {v.title}{flag}")
    finally:
        services.close()


@app.command()
def withdraw(
    version_id: Annotated[str, typer.Argument(help="Version id, as `rag versions` shows it")],
    purge: Annotated[
        bool,
        typer.Option(help="Erase the version, its passages and its uploaded file for good"),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation")] = False,
) -> None:
    """Stop answering from a policy version (upload the same file again to restore it)."""
    services = build_services()
    try:
        if not purge:
            version = services.ingestion.withdraw(version_id)
            if version is None:
                typer.echo(f"No indexed version {version_id!r} (see `rag versions --all`).")
                raise typer.Exit(code=1)
            typer.echo(f"Withdrawn: {version.title}. Upload the same file again to restore it.")
            return
        existing = services.repository.get_version(version_id)
        if existing is None:
            typer.echo(f"No version {version_id!r} (see `rag versions --all`).")
            raise typer.Exit(code=1)
        if not yes:
            typer.confirm(f"Erase {existing.title} for good? This cannot be undone", abort=True)
        _, file_removed = services.ingestion.purge(version_id)
        note = " and its uploaded file" if file_removed else ""
        typer.echo(f"Purged: {existing.title}{note}.")
    finally:
        services.close()


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="The question to search for")],
    year: Annotated[int | None, typer.Option(help="Policy year (default: current)")] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
) -> None:
    """Resolve the policy version, then run hybrid retrieval (no LLM involved)."""
    services = build_services()
    try:
        scope = TemporalScope.for_year(year) if year else TemporalScope.current()
        resolutions = resolve_versions(
            services.repository.list_versions(), scope, today=date.today()
        )
        for res in resolutions:
            typer.echo(f"[{res.family_id}] {res.note}")
        ids = [r.version.version_id for r in resolutions if r.version]
        for i, hit in enumerate(services.retriever.search(query, ids, top_k), start=1):
            typer.echo(
                f"\n#{i} score={hit.score:.3f} (vector rank {hit.vector_rank}, "
                f"keyword rank {hit.keyword_rank})  {hit.citation}"
            )
            typer.echo(f"   {hit.chunk.text[:400]}...")
    finally:
        services.close()


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The employee's question")],
    session: Annotated[str | None, typer.Option(help="Session id (keeps context)")] = None,
    show_json: Annotated[bool, typer.Option("--json", help="Print the full response")] = False,
) -> None:
    """Ask the policy agent one question."""
    services = build_services()
    try:
        try:
            response = services.agent.ask(question, session)
        except LLMQuotaExceededError as exc:
            typer.echo(f"The language model's daily quota is used up, try again tomorrow ({exc}).")
            raise typer.Exit(code=2) from exc
        except LLMUnavailableError as exc:
            typer.echo(f"The language model is unavailable right now, try again shortly ({exc}).")
            raise typer.Exit(code=2) from exc
        if show_json:
            typer.echo(response.model_dump_json(indent=2))
        else:
            typer.echo(f"\n{response.answer}\n")
            typer.echo(
                f"[status={response.status.value} "
                f"verification={response.verification.status.value} "
                f"session={response.session_id}]"
            )
    finally:
        services.close()


@app.command()
def chat(session: Annotated[str | None, typer.Option(help="Resume a session")] = None) -> None:
    """Interactive multi-turn chat with session memory (Ctrl-D to quit)."""
    import uuid

    services = build_services()
    session_id = session or uuid.uuid4().hex
    typer.echo(f"session {session_id}. Ask a policy question (Ctrl-D to quit).")
    try:
        while True:
            try:
                question = input("\n> ").strip()
            except EOFError:
                break
            if question:
                response = services.agent.ask(question, session_id)
                typer.echo(f"\n{response.answer}")
    finally:
        services.close()


@app.command("eval")
def evaluate(
    dataset: Annotated[Path, typer.Option(help="Gold question set")] = Path(
        "data/eval/questions.json"
    ),
    out: Annotated[Path, typer.Option(help="Report directory")] = Path("reports"),
    only: Annotated[
        list[str] | None, typer.Option(help="Case ids or categories to run (repeatable)")
    ] = None,
    pause: Annotated[float, typer.Option(help="Seconds between cases (free-tier limits)")] = 4.0,
    min_pass_rate: Annotated[
        float, typer.Option(help="Exit with code 1 below this pass rate (CI gate)")
    ] = 0.0,
) -> None:
    """Run the gold question set against the agent and write JSON + Markdown reports."""
    from rag.evaluation.dataset import load_eval_set
    from rag.evaluation.runner import run, write_reports
    from rag.generation.prompts import PROMPT_VERSION

    eval_set = load_eval_set(dataset)
    services = build_services()
    try:

        def show(r: Any) -> None:
            mark = "pass" if r.passed else "FAIL"
            typer.echo(
                f"{mark:4} {r.id:32} {r.status:20} {r.facts_found}/{r.facts_total} "
                f"facts {r.latency_s:5.1f}s {r.error or ''}"
            )

        results, summary = run(
            services.agent,
            eval_set,
            only=set(only) if only else None,
            pause_s=pause,
            on_result=show,
        )
        meta = {
            "model": services.settings.llm_model,
            "prompt_version": PROMPT_VERSION,
            "dataset": str(dataset),
            "cases": len(results),
        }
        json_path, md_path = write_reports(results, summary, out, meta)
    finally:
        services.close()
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"reports: {md_path} {json_path}")
    if summary["pass_rate"] < min_pass_rate:
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload on code changes (dev)")] = False,
) -> None:
    """Run the REST API (OpenAPI docs at /docs)."""
    import uvicorn

    uvicorn.run(
        "rag.api.app:create_app", factory=True, host=host, port=port, reload=reload, log_config=None
    )


if __name__ == "__main__":
    app()
