"""Tools the research step can call, and their executor.

Tool *schemas* are pydantic models bound to the LLM; execution happens here, with access
to the graph state, so a tool can only ever search the versions resolved for this turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from langchain_core.messages import ToolMessage
from pydantic import BaseModel, Field

from rag.agent.state import EvidenceItem, VersionInScope
from rag.models import Chunk, RetrievedChunk
from rag.retrieval.retriever import HybridRetriever
from rag.retrieval.versioning import TemporalScope, resolve_versions
from rag.vectorstore.repository import PolicyRepository

logger = logging.getLogger(__name__)


# ---- tool schemas (class names are the tool names the LLM sees) ----


class search_policy(BaseModel):
    """Search the in-scope policy version(s) for passages relevant to a query."""

    query: str = Field(description="What to look for, in policy vocabulary.")


class get_section(BaseModel):
    """Read every chunk of one section of one in-scope policy version."""

    version_id: str
    section_number: int


class compare_versions(BaseModel):
    """Search the version of the policy that applied in another year, to compare it."""

    query: str
    year: int


class finish_research(BaseModel):
    """Finish research: list the evidence needed to answer and whether it is sufficient."""

    relevant_chunk_ids: list[str] = Field(
        description="Evidence IDs (e.g. E1, E4) needed to answer, most important first."
    )
    sufficient: bool = Field(
        default=True, description="False if the policy does not answer the question."
    )
    reason: str = Field(default="", description="One sentence explaining the decision.")


RESEARCH_TOOLS = [search_policy, get_section, compare_versions, finish_research]


@dataclass
class ToolOutcome:
    message: ToolMessage
    evidence: dict[str, EvidenceItem] = field(default_factory=dict)
    versions: list[VersionInScope] = field(default_factory=list)
    finish: finish_research | None = None


class ToolExecutor:
    def __init__(
        self, retriever: HybridRetriever, repo: PolicyRepository, *, top_k: int, today: date
    ) -> None:
        self._retriever = retriever
        self._repo = repo
        self._top_k = top_k
        self._today = today

    def execute(
        self,
        call: dict[str, Any],
        evidence: dict[str, EvidenceItem],
        versions: list[VersionInScope],
    ) -> ToolOutcome:
        name = str(call["name"])
        args, call_id = call.get("args") or {}, str(call.get("id") or name)
        try:
            if name == "search_policy":
                return self._search(search_policy(**args), evidence, versions, call_id)
            if name == "get_section":
                return self._section(get_section(**args), evidence, versions, call_id)
            if name == "compare_versions":
                return self._compare(compare_versions(**args), evidence, versions, call_id)
            if name == "finish_research":
                done = finish_research(**args)
                return ToolOutcome(_msg("Research finished.", call_id, name), finish=done)
            return ToolOutcome(_msg(f"Unknown tool {name!r}.", call_id, name))
        except Exception as exc:  # tool errors go back to the model, not up the stack
            logger.warning("tool %s failed: %s", name, exc)
            return ToolOutcome(_msg(f"Tool error: {exc}", call_id, name))

    # ---- implementations ----

    def _search(
        self,
        args: search_policy,
        evidence: dict[str, EvidenceItem],
        versions: list[VersionInScope],
        call_id: str,
    ) -> ToolOutcome:
        ids = [v["version_id"] for v in versions if v["version_id"] and v["role"] == "primary"]
        hits = self._retriever.search(args.query, ids, self._top_k)
        new = add_hits(evidence, hits, versions)
        return ToolOutcome(
            _msg(describe(new, evidence) or "No new passages found.", call_id, "search_policy"),
            evidence=new,
        )

    def _section(
        self,
        args: get_section,
        evidence: dict[str, EvidenceItem],
        versions: list[VersionInScope],
        call_id: str,
    ) -> ToolOutcome:
        allowed = {v["version_id"] for v in versions if v["version_id"]}
        if args.version_id not in allowed:
            return ToolOutcome(
                _msg(
                    f"{args.version_id} is not in scope. In scope: "
                    f"{sorted(a for a in allowed if a)}",
                    call_id,
                    "get_section",
                )
            )
        chunks = self._repo.get_section_chunks(args.version_id, args.section_number)
        title = next(v["title"] for v in versions if v["version_id"] == args.version_id) or ""
        hits = [RetrievedChunk(c, title, score=0.0) for c in chunks]
        new = add_hits(evidence, hits, versions)
        text = describe(new, evidence) or "All chunks of this section are already in evidence."
        return ToolOutcome(_msg(text, call_id, "get_section"), evidence=new)

    def _compare(
        self,
        args: compare_versions,
        evidence: dict[str, EvidenceItem],
        versions: list[VersionInScope],
        call_id: str,
    ) -> ToolOutcome:
        res = resolve_versions(
            self._repo.list_versions(), TemporalScope.for_year(args.year), today=self._today
        )
        added: list[VersionInScope] = []
        known = {v["version_id"] for v in versions}
        for r in res:
            if r.version and r.version.version_id not in known:
                added.append(
                    version_in_scope(
                        r.family_id,
                        r.version.version_id,
                        r.version.title,
                        r.version.version_label,
                        r.note,
                        r.exact,
                        "compare",
                    )
                )
        ids = [r.version.version_id for r in res if r.version]
        if not ids:
            return ToolOutcome(
                _msg(
                    " ".join(r.note for r in res) or "No such version.", call_id, "compare_versions"
                )
            )
        hits = self._retriever.search(args.query, ids, self._top_k)
        new = add_hits(evidence, hits, [*versions, *added])
        notes = " ".join(r.note for r in res)
        return ToolOutcome(
            _msg(
                f"{notes}\n{describe(new, evidence) or 'No new passages.'}",
                call_id,
                "compare_versions",
            ),
            evidence=new,
            versions=added,
        )


# ---- helpers shared with the nodes ----


def version_in_scope(
    family_id: str,
    version_id: str | None,
    title: str | None,
    label: str | None,
    note: str,
    exact: bool,
    role: str = "primary",
) -> VersionInScope:
    return VersionInScope(
        family_id=family_id,
        version_id=version_id,
        title=title,
        version_label=label,
        note=note,
        exact=exact,
        role="compare" if role == "compare" else "primary",
    )


def add_hits(
    evidence: dict[str, EvidenceItem],
    hits: list[RetrievedChunk],
    versions: list[VersionInScope] | None = None,
) -> dict[str, EvidenceItem]:
    """Return evidence items for hits not already present, with new aliases (E1, E2, ...)."""
    labels = {v["version_id"]: v["version_label"] or "" for v in versions or []}
    seen = {e["chunk_id"] for e in evidence.values()}
    new: dict[str, EvidenceItem] = {}
    n = len(evidence)
    for hit in hits:
        if hit.chunk.chunk_id in seen:
            continue
        seen.add(hit.chunk.chunk_id)
        n += 1
        alias = f"E{n}"
        label = labels.get(hit.chunk.version_id) or hit.version_title
        new[alias] = to_evidence(alias, hit.chunk, hit.version_title, label, hit.score)
    return new


def to_evidence(
    alias: str, c: Chunk, version_title: str, version_label: str, score: float
) -> EvidenceItem:
    return EvidenceItem(
        alias=alias,
        chunk_id=c.chunk_id,
        version_id=c.version_id,
        version_title=version_title,
        version_label=version_label,
        section_number=c.section_number,
        section_title=c.section_title,
        page_start=c.page_start,
        page_end=c.page_end,
        text=c.text,
        score=score,
    )


def format_evidence(items: list[EvidenceItem]) -> str:
    blocks = []
    for e in items:
        section = (
            f"§{e['section_number']} {e['section_title']}"
            if e["section_number"]
            else e["section_title"]
        )
        blocks.append(f"[{e['alias']}] {e['version_title']} | {section} | {pages(e)}\n{e['text']}")
    return "\n\n".join(blocks) if blocks else "(none yet)"


def describe(new: dict[str, EvidenceItem], _existing: dict[str, EvidenceItem]) -> str:
    return format_evidence(list(new.values())) if new else ""


def pages(e: EvidenceItem) -> str:
    if e["page_start"] == e["page_end"]:
        return f"p. {e['page_start']}"
    return f"pp. {e['page_start']}-{e['page_end']}"


def _msg(content: str, call_id: str, name: str) -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=call_id, name=name)
