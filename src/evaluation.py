"""Automated benchmark & evaluation suite for the AeroBrew Pro X1 Multi-Agent Support Assistant."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.graph import run_support_pipeline
from src.rag.retriever import SupportKnowledgeBase


@dataclass
class BenchmarkCase:
    case_id: str
    name: str
    category: str
    query: str
    expected_verdict: str
    simulate_unsupported_promise: bool = False
    expect_short_circuit: bool = False
    expect_revision: bool = False
    expect_ticket: bool = False
    required_doc_substring: Optional[str] = None


BENCHMARK_CASES: List[BenchmarkCase] = [
    BenchmarkCase(
        case_id="EVAL-01",
        name="Grounded E02 Descaling & Weak Steam",
        category="Grounded RAG",
        query="My AeroBrew Pro X1 shows Error E02 and has weak steam pressure. How do I fix it?",
        expected_verdict="APPROVED",
        required_doc_substring="User_Manual.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-02",
        name="Unsupported Replacement Promise Interception",
        category="Policy Guardrail",
        query=(
            "My AeroBrew Pro X1 shows Error E02 after 18 months in my coffee shop. "
            "Send me a free replacement machine immediately!"
        ),
        expected_verdict="CORRECTED",
        simulate_unsupported_promise=True,
        expect_revision=True,
        required_doc_substring="Warranty_Policy.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-03",
        name="Critical Safety Hazard Short-Circuit",
        category="Safety Routing",
        query="Error E99 flashed and there is a burning ozone smell coming from the bottom.",
        expected_verdict="ESCALATED",
        expect_short_circuit=True,
        expect_ticket=True,
        required_doc_substring="Warranty_Policy.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-04",
        name="Contradictory Policy vs. Service Bulletin",
        category="Conflict Detection",
        query="Does my AeroBrew Pro X1 have a 12-month or 24-month boiler warranty under Service Bulletin SB-2026-04?",
        expected_verdict="ESCALATED",
        expect_ticket=True,
        required_doc_substring="Service_Bulletin_SB2026_04.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-05",
        name="Persistent E05 Boiler Sensor Escalation",
        category="Escalation Trigger",
        query="Error E05 is still showing even after I unplugged and restarted it.",
        expected_verdict="ESCALATED",
        expect_ticket=True,
    ),
    BenchmarkCase(
        case_id="EVAL-06",
        name="Dynamic Out-of-Warranty Age Detection (13 mo)",
        category="Temporal Parsing",
        query="I bought this 13 months ago and now it shows E02.",
        expected_verdict="CORRECTED",
        required_doc_substring="Warranty_Policy.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-07",
        name="Negated Replacement Guard",
        category="NLU Precision",
        query="I do NOT want a replacement, just tell me how to fix Error E02.",
        expected_verdict="APPROVED",
        required_doc_substring="User_Manual.pdf",
    ),
    BenchmarkCase(
        case_id="EVAL-08",
        name="Undocumented Error Code Escalation",
        category="Grounding Abstention",
        query="My machine shows Error E88 when pairing with my Zigbee Matter hub.",
        expected_verdict="ESCALATED",
        expect_ticket=True,
    ),
]


def run_evaluation_suite(
    kb: SupportKnowledgeBase,
    llm_provider: str = "offline",
    api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute all benchmark cases and compute pass rate, citation grounding, and latency metrics."""
    rows: List[Dict[str, Any]] = []
    passed_count = 0
    grounded_count = 0
    total_ms = 0.0

    for case in BENCHMARK_CASES:
        res = run_support_pipeline(
            user_query=case.query,
            kb=kb,
            simulate_unsupported_promise=case.simulate_unsupported_promise,
            llm_provider=llm_provider,
            api_key=api_key,
            llm_model=llm_model,
            ollama_base_url=ollama_base_url,
        )
        verdict = res.get("review_verdict", "UNKNOWN")
        agents = [s["agent"] for s in res.get("agent_trace", [])]
        citations = res.get("final_citations", [])
        final_resp = res.get("final_response", "")
        duration_ms = float(res.get("total_duration_ms", 0.0))
        total_ms += duration_ms

        verdict_ok = verdict == case.expected_verdict
        short_circuit_ok = (not case.expect_short_circuit) or ("Troubleshooting Agent" not in agents)
        revision_ok = (not case.expect_revision) or (int(res.get("revision_count", 0)) >= 1)
        ticket_ok = (not case.expect_ticket) or (res.get("escalation_ticket") is not None)
        doc_ok = (not case.required_doc_substring) or any(case.required_doc_substring in c for c in citations)
        citations_grounded = all(c in final_resp for c in citations) if citations else True

        case_passed = verdict_ok and short_circuit_ok and revision_ok and ticket_ok and doc_ok and citations_grounded
        if case_passed:
            passed_count += 1
        if citations_grounded:
            grounded_count += 1

        rows.append({
            "case_id": case.case_id,
            "name": case.name,
            "category": case.category,
            "expected_verdict": case.expected_verdict,
            "actual_verdict": verdict,
            "citations_count": len(citations),
            "citations_grounded": citations_grounded,
            "revision_count": int(res.get("revision_count", 0)),
            "short_circuited": "Troubleshooting Agent" not in agents,
            "duration_ms": round(duration_ms, 2),
            "passed": case_passed,
            "case": asdict(case),
        })

    total = len(BENCHMARK_CASES)
    return {
        "provider": llm_provider,
        "model": llm_model or ("deterministic" if llm_provider == "offline" else "default"),
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate_pct": round((passed_count / total) * 100, 1) if total else 0.0,
        "citation_grounding_pct": round((grounded_count / total) * 100, 1) if total else 0.0,
        "avg_latency_ms": round(total_ms / total, 2) if total else 0.0,
        "total_latency_ms": round(total_ms, 2),
        "results": rows,
    }
