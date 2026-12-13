"""LangGraph wiring of the policy agent (see docs/diagrams/02-high-level-flow.md §2.2)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag.agent.nodes import AgentNodes
from rag.agent.state import AgentState
from rag.config import Settings


def build_graph(
    nodes: AgentNodes, settings: Settings, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any]:
    g: StateGraph[Any] = StateGraph(AgentState)

    g.add_node("start_turn", nodes.start_turn)
    g.add_node("understand", nodes.understand)
    g.add_node("resolve_versions", nodes.resolve)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("research", nodes.research)
    g.add_node("tools", nodes.run_tools)
    g.add_node("check_evidence", nodes.check_evidence)
    g.add_node("generate", nodes.generate)
    g.add_node("verify", nodes.verify)
    g.add_node("finalize", nodes.finalize)
    g.add_node("abstain", nodes.abstain)
    g.add_node("respond_out_of_scope", nodes.respond_out_of_scope)
    g.add_node("respond_clarify", nodes.respond_clarify)
    g.add_node("respond_no_version", nodes.respond_no_version)

    g.add_edge(START, "start_turn")
    g.add_edge("start_turn", "understand")
    g.add_conditional_edges(
        "understand",
        route_intent,
        {
            "policy_question": "resolve_versions",
            "out_of_scope": "respond_out_of_scope",
            "clarify": "respond_clarify",
        },
    )
    g.add_conditional_edges(
        "resolve_versions", route_versions, {"found": "retrieve", "none": "respond_no_version"}
    )
    g.add_edge("retrieve", "research")
    g.add_conditional_edges(
        "research", route_research, {"tools": "tools", "done": "check_evidence"}
    )
    g.add_conditional_edges(
        "tools",
        lambda s: route_after_tools(s, settings.agent_max_research_steps),
        {"research": "research", "done": "check_evidence"},
    )
    g.add_conditional_edges(
        "check_evidence", route_evidence, {"sufficient": "generate", "insufficient": "abstain"}
    )
    g.add_edge("generate", "verify")
    g.add_conditional_edges(
        "verify",
        lambda s: route_verification(s, settings.agent_max_answer_attempts),
        {"retry": "generate", "done": "finalize"},
    )
    for terminal in (
        "finalize",
        "abstain",
        "respond_out_of_scope",
        "respond_clarify",
        "respond_no_version",
    ):
        g.add_edge(terminal, END)
    return g.compile(checkpointer=checkpointer)


# ---- routing functions (pure, unit-tested) ----


def route_intent(state: AgentState) -> str:
    return str((state.get("analysis") or {}).get("intent", "clarify"))


def route_versions(state: AgentState) -> str:
    return "found" if any(v["version_id"] for v in state.get("versions", [])) else "none"


def route_research(state: AgentState) -> str:
    messages = state.get("research_messages") or []
    last = messages[-1] if messages else None
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "done"


def route_after_tools(state: AgentState, max_steps: int) -> str:
    if state.get("research_finished") or state.get("research_steps", 0) >= max_steps:
        return "done"
    return "research"


def route_evidence(state: AgentState) -> str:
    return "sufficient" if state.get("research_sufficient") else "insufficient"


def route_verification(state: AgentState, max_attempts: int) -> str:
    status = (state.get("verification") or {}).get("status")
    if status == "failed" and state.get("attempts", 0) < max_attempts:
        return "retry"
    return "done"
