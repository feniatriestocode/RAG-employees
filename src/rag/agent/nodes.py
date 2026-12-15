"""Graph nodes. Each node takes the state and returns a partial state update.

LLM nodes: understand, research, generate, judge (inside verify).
Deterministic nodes: start_turn, resolve_versions, retrieve, tools, check_evidence,
verify (code checks), and the respond_* / finalize nodes that build the response.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from rag.agent.schemas import (
    AgentResponse,
    AnswerItem,
    Citation,
    PolicyVersionUsed,
    ResponseStatus,
    Verification,
    VerificationStatus,
)
from rag.agent.state import AgentState, EvidenceItem, ScopeRecord, Turn, VersionInScope
from rag.agent.tools import (
    RESEARCH_TOOLS,
    ToolExecutor,
    add_hits,
    format_evidence,
    pages,
    version_in_scope,
)
from rag.agent.verification import check_draft, points, quote_in_text
from rag.config import Settings
from rag.generation import prompts
from rag.generation.llm import LLM, LLMUnavailableError
from rag.generation.schemas import DraftAnswer, Judgement, QueryAnalysis
from rag.models import DocumentVersion, RetrievedChunk
from rag.retrieval.retriever import HybridRetriever
from rag.retrieval.versioning import TemporalScope, resolve_versions
from rag.vectorstore.repository import PolicyRepository

logger = logging.getLogger(__name__)

Update = dict[str, Any]


class AgentNodes:
    def __init__(
        self,
        llm: LLM,
        retriever: HybridRetriever,
        repo: PolicyRepository,
        settings: Settings,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._repo = repo
        self._s = settings
        self._today = today

    # ------------------------------------------------------------------ turn setup

    def start_turn(self, state: AgentState) -> Update:
        """Reset per-turn keys; session memory (history, last_scope) is kept."""
        return {
            "analysis": None,
            "versions": [],
            "evidence": {},
            "research_messages": [],
            "research_steps": 0,
            "selected": [],
            "research_finished": False,
            "research_sufficient": False,
            "research_reason": "",
            "draft": None,
            "attempts": 0,
            "feedback": None,
            "verification": None,
            "response": None,
        }

    def understand(self, state: AgentState) -> Update:
        catalog = self._catalog()
        history = state.get("history") or []
        recent = history[-self._s.memory_prompt_turns * 2 :] if self._s.memory_prompt_turns else []
        system = prompts.UNDERSTAND_SYSTEM.format(
            today=self._today().isoformat(),
            catalog=catalog or "(no documents indexed)",
            last_scope=_describe_scope(state.get("last_scope")),
            history="\n".join(f"{t['role']}: {t['content'][:600]}" for t in recent) or "(none)",
        )
        analysis = self._llm.structured(
            QueryAnalysis, [SystemMessage(system), HumanMessage(state["question"])]
        )
        if not analysis.search_queries:
            analysis.search_queries = [analysis.standalone_question]
        analysis.search_queries = analysis.search_queries[:3]
        logger.info(
            "understood: intent=%s scope=%s years=%s queries=%s",
            analysis.intent,
            analysis.scope_kind,
            analysis.years,
            analysis.search_queries,
        )
        return {"analysis": analysis.model_dump()}

    # ------------------------------------------------------------------ versions

    def resolve(self, state: AgentState) -> Update:
        analysis = QueryAnalysis.model_validate(state["analysis"])
        scope_record = self._scope_record(analysis, state.get("last_scope"))
        versions = self._repo.list_versions()
        today = self._today()
        in_scope: list[VersionInScope] = []
        for i, scope in enumerate(_scopes(scope_record)):
            for r in resolve_versions(versions, scope, today=today):
                v = r.version
                in_scope.append(
                    version_in_scope(
                        r.family_id,
                        v.version_id if v else None,
                        v.title if v else None,
                        v.version_label if v else None,
                        r.note,
                        r.exact,
                        "primary" if i == 0 or scope_record["kind"] == "compare" else "compare",
                    )
                )
        return {"versions": _dedupe(in_scope), "last_scope": scope_record}

    # ------------------------------------------------------------------ evidence

    def retrieve(self, state: AgentState) -> Update:
        """Seed evidence with the planned queries before the agent decides what else it needs."""
        analysis = QueryAnalysis.model_validate(state["analysis"])
        versions = state["versions"]
        ids = [v["version_id"] for v in versions if v["version_id"]]
        evidence: dict[str, EvidenceItem] = dict(state.get("evidence") or {})
        for query in analysis.search_queries:
            evidence.update(add_hits(evidence, self._retriever.search(query, ids), versions))
        return {"evidence": evidence}

    def research(self, state: AgentState) -> Update:
        analysis = QueryAnalysis.model_validate(state["analysis"])
        system = prompts.RESEARCH_SYSTEM.format(
            versions=_format_versions(state["versions"], with_ids=True),
            evidence=format_evidence(list(state["evidence"].values())),
            shared_rules=prompts.shared_rules(),
        )
        messages: list[BaseMessage] = [
            SystemMessage(system),
            HumanMessage(analysis.standalone_question),
            *state.get("research_messages", []),
        ]
        reply = self._llm.with_tools(RESEARCH_TOOLS, messages)
        return {
            "research_messages": [*state.get("research_messages", []), reply],
            "research_steps": state.get("research_steps", 0) + 1,
        }

    def run_tools(self, state: AgentState) -> Update:
        last = state["research_messages"][-1]
        assert isinstance(last, AIMessage)
        executor = ToolExecutor(
            self._retriever, self._repo, top_k=self._s.retrieval_top_k, today=self._today()
        )
        evidence = dict(state["evidence"])
        versions = list(state["versions"])
        tool_messages: list[BaseMessage] = []
        update: Update = {}
        for call in last.tool_calls:
            outcome = executor.execute(dict(call), evidence, versions)
            evidence.update(outcome.evidence)
            versions.extend(outcome.versions)
            tool_messages.append(outcome.message)
            if outcome.finish is not None:
                update.update(
                    research_finished=True,
                    selected=outcome.finish.relevant_chunk_ids,
                    research_sufficient=outcome.finish.sufficient,
                    research_reason=outcome.finish.reason,
                )
        update.update(
            evidence=evidence,
            versions=versions,
            research_messages=[*state["research_messages"], *tool_messages],
        )
        return update

    def check_evidence(self, state: AgentState) -> Update:
        """Deterministic gate between research and answering.

        Also expands the selected chunks to their full sections: a policy section often
        states a rule in one chunk and the handling procedure (e.g. escalation) in the
        next, and the answer needs both.
        """
        evidence = dict(state["evidence"])
        selected = [a for a in state.get("selected", []) if a in evidence]
        finished = bool(state.get("research_finished"))
        if not finished:
            # The model stopped calling tools or ran out of steps: let generation decide,
            # using everything gathered (it can still answer "not covered").
            selected = sorted(evidence, key=lambda a: -evidence[a]["score"])
            sufficient = bool(selected)
        else:
            sufficient = state["research_sufficient"] and bool(selected)
        if sufficient:
            selected = self._expand_sections(selected, evidence, state["versions"])
        return {"selected": selected, "research_sufficient": sufficient, "evidence": evidence}

    def _expand_sections(
        self,
        selected: list[str],
        evidence: dict[str, EvidenceItem],
        versions: list[VersionInScope],
    ) -> list[str]:
        sections: list[tuple[str, int]] = []
        for alias in selected:
            e = evidence[alias]
            key = (e["version_id"], e["section_number"])
            if e["section_number"] is not None and key not in sections:
                sections.append(key)  # type: ignore[arg-type]
        out = list(selected)
        by_chunk = {e["chunk_id"]: a for a, e in evidence.items()}
        for version_id, number in sections[: self._s.agent_max_expanded_sections]:
            title = next((v["title"] for v in versions if v["version_id"] == version_id), "")
            chunks = self._repo.get_section_chunks(version_id, number)
            new = add_hits(
                evidence, [RetrievedChunk(c, title or "", 0.0) for c in chunks], versions
            )
            evidence.update(new)
            by_chunk.update({e["chunk_id"]: a for a, e in new.items()})
            for c in chunks:
                alias = by_chunk[c.chunk_id]
                if alias not in out:
                    out.append(alias)
        return out

    # ------------------------------------------------------------------ answer

    def generate(self, state: AgentState) -> Update:
        evidence = _selected_evidence(state)
        feedback = state.get("feedback")
        system = prompts.ANSWER_SYSTEM.format(
            versions=_format_versions(state["versions"]),
            evidence=format_evidence(evidence),
            shared_rules=prompts.shared_rules(),
            feedback=(
                f"\nA previous draft failed verification. Fix these problems:\n{feedback}"
                if feedback
                else ""
            ),
        )
        analysis = QueryAnalysis.model_validate(state["analysis"])
        draft = self._llm.structured(
            DraftAnswer, [SystemMessage(system), HumanMessage(analysis.standalone_question)]
        )
        return {"draft": draft.model_dump(), "attempts": state.get("attempts", 0) + 1}

    def verify(self, state: AgentState) -> Update:
        """Code checks, then the LLM judge. On the last attempt, unsupported *action* points
        are dropped (never the decision), and what remains is checked again."""
        draft = DraftAnswer.model_validate(state["draft"])
        evidence = {e["alias"]: e for e in state["evidence"].values()}
        allowed = [v["version_id"] for v in state["versions"] if v["version_id"]]
        last_attempt = state.get("attempts", 1) >= self._s.agent_max_answer_attempts
        dropped: list[str] = []

        problems = check_draft(draft, evidence, allowed)
        if problems and last_attempt and 0 not in problems:
            dropped += _drop_actions(draft, problems)
            problems = check_draft(draft, evidence, allowed)

        judged = False
        if not problems and self._s.agent_judge_enabled and draft.answer_type == "answer":
            judge_problems = self._judge(state, draft, evidence)
            judged = judge_problems is not None
            problems = judge_problems or {}
            if problems and last_attempt and 0 not in problems:
                dropped += _drop_actions(draft, problems)
                problems = {}

        if problems:
            status = VerificationStatus.FAILED
            issues = [f"point {i}: {p}" for i, p in sorted(problems.items())]
        elif dropped:
            status = VerificationStatus.PARTIAL
            issues = dropped
        elif not judged and draft.answer_type == "answer" and self._s.agent_judge_enabled:
            status = VerificationStatus.CITATIONS_ONLY
            issues = ["LLM fact check unavailable; citation and quote checks passed"]
        else:
            status = VerificationStatus.PASSED
            issues = []
        logger.info("verification %s %s", status.value, issues)
        return {
            "draft": draft.model_dump(),
            "verification": {"status": status.value, "issues": issues},
            "feedback": "\n".join(f"point {i}: {p}" for i, p in sorted(problems.items())) or None,
        }

    def _judge(
        self, state: AgentState, draft: DraftAnswer, evidence: dict[str, EvidenceItem]
    ) -> dict[int, str] | None:
        """LLM fact check. Returns problems, or None if the judge is unavailable."""
        cited = sorted(
            {c for p in points(draft) for c in p.chunk_ids if c in evidence},
            key=lambda a: int(a[1:]) if a[1:].isdigit() else 0,
        )
        statements = "\n".join(
            f"{i}. {p.text} [cites: {', '.join(p.chunk_ids)}]" for i, p in enumerate(points(draft))
        )
        analysis = QueryAnalysis.model_validate(state["analysis"])
        system = prompts.JUDGE_SYSTEM.format(
            question=analysis.standalone_question,
            versions=_format_versions(state["versions"]),
            evidence=format_evidence([evidence[a] for a in cited]),
            statements=statements,
            shared_rules=prompts.shared_rules(),
        )
        try:
            judgement = self._llm.structured(
                Judgement, [SystemMessage(system), HumanMessage("Check every statement.")]
            )
        except LLMUnavailableError as exc:
            # Degrade gracefully: the deterministic citation checks already passed.
            logger.warning("LLM fact check unavailable, relying on citation checks: %s", exc)
            return None
        except ValidationError as exc:
            logger.warning("judge returned invalid output: %s", exc)
            return {0: "fact check could not be completed"}
        return {
            c.index: c.issue or "not supported by the evidence"
            for c in judgement.checks
            if not c.supported
        }

    # ------------------------------------------------------------------ responses

    def finalize(self, state: AgentState) -> Update:
        draft = DraftAnswer.model_validate(state["draft"])
        verification = Verification.model_validate(state["verification"])
        if verification.status is VerificationStatus.FAILED:
            return self._respond(
                state,
                ResponseStatus.UNVERIFIED,
                "I found related policy passages but could not produce an answer that I can "
                "fully verify against them, so I won't guess. Please check the sources below "
                "or ask your manager.",
                verification=verification,
                citations=_citations_for(
                    state, sorted({c for p in points(draft) for c in p.chunk_ids})
                ),
            )
        if draft.answer_type == "not_covered":
            return self._not_covered(state, draft.decision.text, verification)

        evidence = {e["alias"]: e for e in state["evidence"].values()}
        refs: dict[str, int] = {}
        citations: list[Citation] = []
        quotes: dict[str, str] = {}
        for p in points(draft):
            for alias in p.chunk_ids:
                if alias in evidence and alias not in refs:
                    refs[alias] = len(refs) + 1
                    citations.append(_citation(refs[alias], evidence[alias], ""))
            # Attach the quote to the cited chunk that actually contains it.
            source = next(
                (
                    a
                    for a in p.chunk_ids
                    if a in refs and quote_in_text(p.quote, evidence[a]["text"])
                ),
                None,
            )
            if source and source not in quotes:
                quotes[source] = p.quote
        for c in citations:
            alias = next(a for a, r in refs.items() if r == c.ref)
            c.quote = quotes.get(alias, "")

        def item(p: Any) -> AnswerItem:
            return AnswerItem(
                text=p.text, citation_refs=[refs[a] for a in p.chunk_ids if a in refs]
            )

        decision, actions = item(draft.decision), [item(a) for a in draft.actions]
        markdown = _markdown(decision, actions, citations, state["versions"])
        return self._respond(
            state,
            ResponseStatus.ANSWERED,
            markdown,
            decision=decision,
            actions=actions,
            citations=citations,
            verification=verification,
        )

    def abstain(self, state: AgentState) -> Update:
        reason = state.get("research_reason") or "no matching passages were found"
        return self._not_covered(
            state,
            f"The policy does not answer this ({reason}).",
            Verification(status=VerificationStatus.SKIPPED),
        )

    def respond_out_of_scope(self, state: AgentState) -> Update:
        catalog = ", ".join(sorted({v.family_name for v in self._repo.list_versions()}))
        return self._respond(
            state,
            ResponseStatus.OUT_OF_SCOPE,
            "I can only answer questions about internal company policies"
            + (f" (currently: {catalog})" if catalog else "")
            + ". Please ask about a policy topic, for example refunds or incident handling.",
        )

    def respond_clarify(self, state: AgentState) -> Update:
        analysis = QueryAnalysis.model_validate(state["analysis"])
        question = analysis.clarification_question or "Could you give a bit more detail?"
        return self._respond(state, ResponseStatus.CLARIFICATION_NEEDED, question)

    def respond_no_version(self, state: AgentState) -> Update:
        notes = " ".join(dict.fromkeys(v["note"] for v in state["versions"]))
        return self._respond(
            state,
            ResponseStatus.NO_MATCHING_VERSION,
            f"{notes} Which version should I use?".strip(),
        )

    # ------------------------------------------------------------------ helpers

    def _not_covered(self, state: AgentState, text: str, verification: Verification) -> Update:
        versions = ", ".join(v["title"] for v in state["versions"] if v["title"])
        msg = (
            f"{text}\n\nI searched: {versions}. Please check with your manager, who can "
            "escalate questions the written policy does not cover."
        )
        return self._respond(state, ResponseStatus.NOT_COVERED, msg, verification=verification)

    def _respond(
        self,
        state: AgentState,
        status: ResponseStatus,
        answer: str,
        *,
        decision: AnswerItem | None = None,
        actions: list[AnswerItem] | None = None,
        citations: list[Citation] | None = None,
        verification: Verification | None = None,
    ) -> Update:
        analysis = state.get("analysis") or {}
        response = AgentResponse(
            session_id=state.get("session_id", ""),
            status=status,
            answer=answer,
            decision=decision,
            actions=actions or [],
            citations=citations or [],
            policy_versions=[
                PolicyVersionUsed(
                    version_id=v["version_id"], title=v["title"], note=v["note"], exact=v["exact"]
                )
                for v in state.get("versions", [])
            ],
            verification=verification or Verification(status=VerificationStatus.SKIPPED),
            standalone_question=analysis.get("standalone_question"),
        )
        turns: list[Turn] = [
            Turn(role="user", content=state["question"]),
            Turn(role="assistant", content=answer),
        ]
        return {"response": response.model_dump(mode="json"), "history": turns}

    def _catalog(self) -> str:
        versions: list[DocumentVersion] = self._repo.list_versions()
        lines = []
        for v in versions:
            until = f"until {v.effective_to}" if v.effective_to else "currently in effect"
            lines.append(
                f"- {v.title} (version {v.version_label}, from {v.effective_from}, {until})"
            )
        return "\n".join(lines)

    def _scope_record(self, a: QueryAnalysis, last: ScopeRecord | None) -> ScopeRecord:
        if a.scope_kind == "same_as_before":
            return last or _record("current")
        if a.scope_kind == "year" and a.years:
            return _record("year", years=a.years[:1])
        if a.scope_kind == "compare" and (len(a.years) >= 2 or (a.years and a.include_current)):
            return _record("compare", years=a.years[:3], include_current=a.include_current)
        if a.scope_kind == "date" and a.on_date:
            try:
                date.fromisoformat(a.on_date)
                return _record("date", on_date=a.on_date)
            except ValueError:
                logger.warning("ignoring invalid date %r", a.on_date)
        if a.scope_kind == "version" and a.version_label:
            return _record("version", version_label=a.version_label)
        return _record("current")


# ---------------------------------------------------------------------- module helpers


def _record(
    kind: str,
    *,
    years: list[int] | None = None,
    on_date: str | None = None,
    version_label: str | None = None,
    include_current: bool = False,
) -> ScopeRecord:
    return ScopeRecord(
        kind=kind,
        years=years or [],
        on_date=on_date,
        version_label=version_label,
        include_current=include_current,
    )


def _scopes(r: ScopeRecord) -> list[TemporalScope]:
    kind = r["kind"]
    if kind == "year":
        return [TemporalScope.for_year(r["years"][0])]
    if kind == "date" and r["on_date"]:
        return [TemporalScope.for_date(date.fromisoformat(r["on_date"]))]
    if kind == "version" and r["version_label"]:
        return [TemporalScope.for_version(r["version_label"])]
    if kind == "compare":
        scopes = [TemporalScope.for_year(y) for y in r["years"]]
        return [*scopes, TemporalScope.current()] if r["include_current"] else scopes
    return [TemporalScope.current()]


def _describe_scope(r: ScopeRecord | None) -> str:
    if not r:
        return "(none yet)"
    detail = r["years"] or r["on_date"] or r["version_label"] or ""
    return f"{r['kind']} {detail}".strip()


def _dedupe(versions: list[VersionInScope]) -> list[VersionInScope]:
    seen: set[tuple[str, str | None]] = set()
    out = []
    for v in versions:
        key = (v["family_id"], v["version_id"])
        if v["version_id"] is None or key not in seen:
            seen.add(key)
            out.append(v)
    return out


def _drop_actions(draft: DraftAnswer, problems: dict[int, str]) -> list[str]:
    """Remove the action points (1-based in `problems`) that failed; return what was dropped."""
    dropped = [
        f"dropped unsupported point: {a.text} ({problems[i]})"
        for i, a in enumerate(draft.actions, start=1)
        if i in problems
    ]
    draft.actions = [a for i, a in enumerate(draft.actions, start=1) if i not in problems]
    return dropped


def _format_versions(versions: list[VersionInScope], *, with_ids: bool = False) -> str:
    """Versions for a prompt. Ids only where tools need them: elsewhere the model
    mistakes them for evidence ids and cites them."""

    def line(v: VersionInScope) -> str:
        vid = f" [{v['version_id']}]" if with_ids else ""
        return f"- {v['title'] or '(none)'}{vid} ({v['role']}): {v['note']}"

    return "\n".join(line(v) for v in versions) or "(none)"


def _selected_evidence(state: AgentState) -> list[EvidenceItem]:
    evidence = state["evidence"]
    return [evidence[a] for a in state.get("selected", []) if a in evidence]


def _citation(ref: int, e: EvidenceItem, quote: str) -> Citation:
    section = (
        f"§{e['section_number']} {e['section_title']}"
        if e["section_number"]
        else e["section_title"]
    )
    return Citation(
        ref=ref,
        chunk_id=e["chunk_id"],
        document=e["version_title"],
        version_label=e["version_label"],
        section=section,
        pages=pages(e),
        quote=quote,
    )


def _citations_for(state: AgentState, aliases: list[str]) -> list[Citation]:
    evidence = state["evidence"]
    return [
        _citation(i, evidence[a], "")
        for i, a in enumerate((a for a in aliases if a in evidence), start=1)
    ]


def _markdown(
    decision: AnswerItem,
    actions: list[AnswerItem],
    citations: list[Citation],
    versions: list[VersionInScope],
) -> str:
    def refs(item: AnswerItem) -> str:
        return "".join(f" [{r}]" for r in item.citation_refs)

    lines = [f"**{decision.text}**{refs(decision)}"]
    if actions:
        lines += ["", "**Action:**", *[f"- {a.text}{refs(a)}" for a in actions]]
    used = [v for v in versions if v["title"]]
    if used:
        lines += ["", "_Based on: " + "; ".join(v["title"] or "" for v in used) + "._"]
        lines += [f"_Note: {v['note']}_" for v in used if not v["exact"]]
    if citations:
        lines += ["", "**Sources**"]
        lines += [
            f"[{c.ref}] {c.document}, {c.section}, {c.pages}"
            + (f": “{c.quote}”" if c.quote else "")
            for c in citations
        ]
    return "\n".join(lines)
