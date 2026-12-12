"""Multi-agent LangGraph orchestration with conditional safety short-circuit and bounded revision loop.

Graph Topology:
    START -> triage_agent
    triage_agent --(safety_hazard)--> policy_reviewer   [Safety Short-Circuit]
    triage_agent --(standard)-------> troubleshooting_agent -> policy_reviewer
    policy_reviewer --(NEEDS_REVISION & rev < 1)--> revision_agent -> policy_reviewer
    policy_reviewer --(APPROVED | CORRECTED | ESCALATED)--> END
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.agents.policy_reviewer import run_policy_reviewer_agent
from src.agents.triage_agent import run_triage_agent
from src.agents.troubleshooting_agent import run_revision_agent, run_troubleshooting_agent
from src.models import SupportState
from src.rag.retriever import SupportKnowledgeBase

try:
    from langgraph.graph import END, START, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

MAX_REVISIONS = 1


def route_after_triage(state: SupportState) -> str:
    """Conditional edge: short-circuit critical safety hazards straight to Policy Reviewer escalation."""
    if state.get("is_safety_hazard", False):
        return "escalate"
    return "troubleshoot"


def route_after_review(state: SupportState) -> str:
    """Conditional edge: trigger bounded revision loop on policy violation, else finish."""
    if state.get("review_verdict") == "NEEDS_REVISION" and int(state.get("revision_count", 0)) < MAX_REVISIONS:
        return "revise"
    return "done"


class _FallbackCompiledGraph:
    """LangGraph-compatible state-graph runner supporting conditional edges and bounded loops."""

    def __init__(
        self,
        nodes: Dict[str, Callable[[SupportState], Dict[str, Any]]],
    ):
        self._nodes = nodes

    def invoke(self, initial_state: SupportState) -> SupportState:
        state: Dict[str, Any] = dict(initial_state)

        # 1. Triage Agent
        state.update(self._nodes["triage_agent"](state))

        # 2. Conditional branch after Triage
        if route_after_triage(state) == "troubleshoot":
            state.update(self._nodes["troubleshooting_agent"](state))

        # 3. Policy Reviewer + bounded Revision Loop
        for _ in range(MAX_REVISIONS + 2):
            state.update(self._nodes["policy_reviewer"](state))
            if route_after_review(state) == "revise":
                state.update(self._nodes["revision_agent"](state))
            else:
                break

        return state  # type: ignore[return-value]


def _attach_duration(res: Dict[str, Any], t0: float) -> Dict[str, Any]:
    trace = res.get("agent_trace")
    if trace:
        trace[-1]["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return res


def build_support_graph(kb: SupportKnowledgeBase, api_key: Optional[str] = None):
    """Compile the multi-agent LangGraph workflow with conditional routing."""

    def triage_node(state: SupportState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        return _attach_duration(run_triage_agent(state, api_key=api_key), t0)

    def troubleshooting_node(state: SupportState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        return _attach_duration(run_troubleshooting_agent(state, kb=kb, api_key=api_key), t0)

    def revision_node(state: SupportState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        return _attach_duration(run_revision_agent(state, api_key=api_key), t0)

    def policy_reviewer_node(state: SupportState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        return _attach_duration(run_policy_reviewer_agent(state, kb=kb, api_key=api_key), t0)

    if HAS_LANGGRAPH:
        builder = StateGraph(SupportState)
        builder.add_node("triage_agent", triage_node)
        builder.add_node("troubleshooting_agent", troubleshooting_node)
        builder.add_node("revision_agent", revision_node)
        builder.add_node("policy_reviewer", policy_reviewer_node)

        builder.add_edge(START, "triage_agent")
        builder.add_conditional_edges(
            "triage_agent",
            route_after_triage,
            {"escalate": "policy_reviewer", "troubleshoot": "troubleshooting_agent"},
        )
        builder.add_edge("troubleshooting_agent", "policy_reviewer")
        builder.add_conditional_edges(
            "policy_reviewer",
            route_after_review,
            {"revise": "revision_agent", "done": END},
        )
        builder.add_edge("revision_agent", "policy_reviewer")
        return builder.compile()

    return _FallbackCompiledGraph({
        "triage_agent": triage_node,
        "troubleshooting_agent": troubleshooting_node,
        "revision_agent": revision_node,
        "policy_reviewer": policy_reviewer_node,
    })


def run_support_pipeline(
    user_query: str,
    docs_dir: str | Path = "data/documents",
    kb: Optional[SupportKnowledgeBase] = None,
    simulate_unsupported_promise: bool = False,
    llm_provider: str = "offline",
    api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
) -> SupportState:
    """Execute the full multi-agent RAG support workflow."""
    t0 = time.perf_counter()
    knowledge_base = kb or SupportKnowledgeBase.from_directory(docs_dir)
    graph = build_support_graph(knowledge_base, api_key=api_key)
    initial_state: SupportState = {
        "user_query": user_query,
        "simulate_unsupported_promise": simulate_unsupported_promise,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "ollama_base_url": ollama_base_url,
        "revision_count": 0,
        "llm_warnings": [],
        "agent_trace": [],
    }
    result = graph.invoke(initial_state)
    result["total_duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result
