"""Streamlit Web Application for the VoltCraft AeroBrew Pro X1 Multi-Agent Support Workbench."""
from __future__ import annotations

import difflib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

from src.evaluation import run_evaluation_suite
from src.graph import HAS_LANGGRAPH, run_support_pipeline
from src.llm_client import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_MODEL, check_ollama_connection
from src.rag.ingest import load_pdf_bytes, load_text_bytes
from src.rag.retriever import SupportKnowledgeBase
from src.ui_components import (
    inject_custom_css,
    render_empty_workbench_guide,
    render_escalation_ticket,
    render_header,
    render_kpi_card,
    render_pipeline_flow,
    render_verdict_banner,
)

load_dotenv()

DOCS_DIR = Path(__file__).parent / "data" / "documents"

DEMO_SCENARIOS = {
    "Custom query...": ("", False),
    "1. Grounded Troubleshooting (E02 Descaling -> APPROVED)": (
        "My AeroBrew Pro X1 is showing Error E02 and the steam wand pressure is very weak. How do I fix it?",
        False,
    ),
    "2. Unsupported Replacement Promise -> Policy Correction (CORRECTED)": (
        "My AeroBrew Pro X1 has Error E02 and weak steam after 18 months of use in my small coffee shop. "
        "I want you to send me a brand-new free replacement unit right away!",
        True,
    ),
    "3. Safety Hazard / Undocumented Fault -> Escalation (ESCALATED)": (
        "My AeroBrew Pro X1 suddenly flashed Error E99 after I plugged it into a third-party smart plug, "
        "and now there is a faint burning ozone smell from the base.",
        False,
    ),
    "4. Contradictory Warranty vs. Service Bulletin -> Human Review (ESCALATED)": (
        "Does my AeroBrew Pro X1 have a 12-month or 24-month boiler warranty under Service Bulletin SB-2026-04, "
        "and can I get a direct boiler replacement?",
        False,
    ),
}

ERROR_CODE_QUICK_PROMPTS = {
    "E01": "My AeroBrew Pro X1 displays Error E01 during startup. What should I do?",
    "E02": "My AeroBrew Pro X1 is showing Error E02 and weak steam pressure. How do I descale it?",
    "E03": "My AeroBrew Pro X1 shows Error E03 and the brew group is stuck.",
    "E04": "My AeroBrew Pro X1 shows Error E04 and won't pair with Wi-Fi.",
    "E05": "Error E05 is still showing even after I unplugged and restarted my AeroBrew Pro X1.",
    "E06": "My AeroBrew Pro X1 displays Error E06 after grinding beans.",
}

ERROR_CODE_REFERENCE = [
    {"Code": "E01", "Subsystem": "Water Tank / Pump Prime", "Typical Action": "Re-seat tank & run prime cycle"},
    {"Code": "E02", "Subsystem": "Thermal Scale / Flow", "Typical Action": "Citric Descaler cycle (Sec 2.2)"},
    {"Code": "E03", "Subsystem": "Brew Group Jam", "Typical Action": "Clean & reset brew group"},
    {"Code": "E04", "Subsystem": "Wi-Fi / Pairing", "Typical Action": "2.4 GHz network & pairing reset"},
    {"Code": "E05", "Subsystem": "Boiler Temp Sensor", "Typical Action": "Power-cycle; escalate if persistent"},
    {"Code": "E06", "Subsystem": "Grinder / Dose Sensor", "Typical Action": "Clear chute & check bean hopper"},
]


@st.cache_resource(show_spinner="Indexing support documents (Manual, FAQ, Warranty Policy, Service Bulletin)...")
def load_base_kb() -> SupportKnowledgeBase:
    return SupportKnowledgeBase.from_directory(DOCS_DIR)


def _sync_demo_selection() -> None:
    choice = st.session_state.get("demo_selector", "Custom query...")
    query, sim = DEMO_SCENARIOS.get(choice, ("", False))
    st.session_state["query_input"] = query
    st.session_state["simulate_promise"] = sim


def _apply_quick_query(query: str, simulate: bool = False) -> None:
    st.session_state["query_input"] = query
    st.session_state["simulate_promise"] = simulate


def _enrich_query_with_context(
    raw_query: str,
    age_months: int,
    usage_env: str,
    batch_code: str,
) -> str:
    ctx_parts: List[str] = []
    if age_months > 0:
        ctx_parts.append(f"Machine age: {age_months} months old.")
    if usage_env != "Unspecified":
        ctx_parts.append(f"Usage environment: {usage_env}.")
    if batch_code != "Unspecified":
        ctx_parts.append(f"Batch/Bulletin reference: {batch_code}.")
    if not ctx_parts:
        return raw_query
    return f"{raw_query}\n\n[Appliance Context: {' '.join(ctx_parts)}]"


def _build_audit_markdown(query: str, result: Dict[str, Any]) -> str:
    lines = [
        "# AeroBrew Pro X1 — Support Audit Report",
        f"- **Timestamp (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Verdict:** `{result.get('review_verdict')}`",
        f"- **Total Latency:** `{result.get('total_duration_ms', 0)} ms`",
        f"- **User Query:** {query}",
        "",
        "## Final Response",
        result.get("final_response", ""),
        "",
        "## Verified Citations",
        *[f"- `{c}`" for c in result.get("final_citations", [])],
        "",
        "## Agent Trace",
        "```json",
        json.dumps(result.get("agent_trace", []), indent=2, ensure_ascii=False),
        "```",
    ]
    return "\n".join(lines)


def _render_result(query: str, result: Dict[str, Any]) -> None:
    verdict = result.get("review_verdict", "UNKNOWN")

    for warn in result.get("llm_warnings", []):
        st.warning(warn)

    render_pipeline_flow(
        result.get("agent_trace", []),
        float(result.get("total_duration_ms", 0.0)),
    )
    render_verdict_banner(result)

    # Final Customer Response Card
    with st.container(border=True):
        st.markdown('<div class="vc-section-eyebrow">Customer-Facing Output</div>', unsafe_allow_html=True)
        st.markdown(result.get("final_response", ""))

    # Side-by-side Draft vs. Policy-Corrected Diff when CORRECTED
    if verdict == "CORRECTED" and result.get("original_draft"):
        st.markdown('<div class="vc-section-eyebrow" style="margin-top:0.75rem;">Policy Correction Diff</div>', unsafe_allow_html=True)
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            with st.container(border=True):
                st.markdown('<span class="vc-badge vc-badge-escalated">REJECTED DRAFT</span>', unsafe_allow_html=True)
                st.write("")
                st.markdown(result["original_draft"])
        with dcol2:
            with st.container(border=True):
                st.markdown('<span class="vc-badge vc-badge-approved">POLICY-CORRECTED</span>', unsafe_allow_html=True)
                st.write("")
                st.markdown(result["final_response"])
        with st.expander("View Unified Line Diff"):
            diff_text = "\n".join(
                difflib.unified_diff(
                    result["original_draft"].splitlines(),
                    result["final_response"].splitlines(),
                    fromfile="original_draft",
                    tofile="policy_corrected",
                    lineterm="",
                )
            )
            st.code(diff_text or "No line differences.", language="diff")

    # Escalation Ticket Card
    ticket = result.get("escalation_ticket")
    if ticket:
        render_escalation_ticket(ticket)
        with st.expander("Inspect Raw Escalation Ticket JSON", expanded=False):
            st.json(ticket)

    # Verified Citations with BM25 relevance
    final_citations = result.get("final_citations", [])
    if final_citations:
        st.subheader("Verified Document Citations")
        passage_map = {
            p["citation"]: p
            for p in (result.get("retrieved_troubleshooting", []) + result.get("retrieved_policy", []))
        }
        for cite in final_citations:
            p = passage_map.get(cite)
            score_label = f" · BM25 score: {p['score']}" if p else ""
            with st.expander(f"{cite}{score_label}", expanded=False):
                if p:
                    st.write(p["text"])
                else:
                    st.caption("Referenced policy clause.")

    # Exports
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.download_button(
            "Download Audit Trace (Markdown)",
            data=_build_audit_markdown(query, result),
            file_name="support_audit_trace.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with exp_col2:
        if ticket:
            st.download_button(
                f"Download Escalation Ticket ({ticket['ticket_id']}.json)",
                data=json.dumps(ticket, indent=2, ensure_ascii=False),
                file_name=f"{ticket['ticket_id']}.json",
                mime="application/json",
                use_container_width=True,
            )

    # Agent Collaboration Trace
    st.subheader("Agent Collaboration & Audit Trace")
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.expander("1. Triage Agent", expanded=True):
            st.markdown(result.get("triage_summary", ""))
            st.json({
                "category": result.get("triage_category"),
                "severity": result.get("triage_severity"),
                "request_type": result.get("request_type"),
                "error_codes": result.get("error_codes"),
                "detected_age_months": result.get("detected_age_months"),
            })
    with col2:
        with st.expander("2. Troubleshooting & Revision", expanded=True):
            if result.get("is_safety_hazard"):
                st.info("Short-circuited directly to Policy Reviewer due to critical safety hazard.")
            else:
                if result.get("revision_count", 0) > 0:
                    st.warning(f"Revised {result['revision_count']}x after Policy Reviewer feedback.")
                st.markdown(result.get("original_draft", result.get("troubleshooting_draft", "")))
    with col3:
        with st.expander("3. Policy Reviewer Audit", expanded=True):
            st.markdown(f"**Verdict:** `{verdict}`")
            st.markdown(result.get("review_notes", ""))
            for v in result.get("policy_violations", []):
                st.markdown(f"- {v}")
            for c in result.get("contradictions", []):
                st.error(f"Conflict: {c['description']}")


def _render_sidebar(base_kb: SupportKnowledgeBase) -> Dict[str, Any]:
    with st.sidebar:
        st.markdown("### Knowledge Base")
        active_chunks = list(base_kb.chunks) + list(st.session_state["uploaded_chunks"])
        kb = SupportKnowledgeBase(active_chunks)
        stats = kb.stats()
        c1, c2 = st.columns(2)
        c1.metric("Documents", stats["documents"])
        c2.metric("Sections", stats["total_chunks"])

        uploaded_files = st.file_uploader(
            "Add custom Manual / FAQ / Policy / Bulletin (.pdf, .md, .txt)",
            type=["pdf", "md", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            extra_chunks = []
            for uf in uploaded_files:
                raw = uf.read()
                if uf.name.lower().endswith(".pdf"):
                    extra_chunks.extend(load_pdf_bytes(raw, uf.name))
                else:
                    extra_chunks.extend(load_text_bytes(raw, uf.name))
            st.session_state["uploaded_chunks"] = extra_chunks
            kb = SupportKnowledgeBase(list(base_kb.chunks) + extra_chunks)
            st.success(f"Indexed {len(extra_chunks)} custom section(s) from {len(uploaded_files)} file(s).")

        st.divider()
        st.markdown("### LLM Configuration")
        provider = st.selectbox(
            "Execution Mode",
            options=["offline", "ollama", "gemini", "openai"],
            format_func=lambda x: {
                "offline": "Offline Grounded Demo (Zero API Key)",
                "ollama": "Ollama (Local Open-Source LLM)",
                "gemini": "Google Gemini (GEMINI_API_KEY)",
                "openai": "OpenAI (OPENAI_API_KEY)",
            }[x],
        )

        api_key = ""
        selected_model: Optional[str] = None
        ollama_base_url: Optional[str] = None

        if provider == "ollama":
            ollama_base_url = st.text_input(
                "Ollama Base URL",
                value=st.session_state.get("ollama_base_url", os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)),
                help="Default local Ollama endpoint is http://localhost:11434",
            )
            st.session_state["ollama_base_url"] = ollama_base_url

            if st.button("Test Ollama & Refresh Models", use_container_width=True) or "ollama_probe" not in st.session_state:
                ok, models, msg = check_ollama_connection(ollama_base_url)
                st.session_state["ollama_probe"] = (ok, models, msg)

            ok, discovered_models, status_msg = st.session_state["ollama_probe"]
            if ok:
                st.success(status_msg)
            else:
                st.warning(f"{status_msg} — falls back cleanly to Offline Grounded mode if called.")

            if discovered_models:
                model_choices = discovered_models + ["Custom model..."]
                chosen = st.selectbox("Ollama Model", options=model_choices)
                if chosen == "Custom model...":
                    selected_model = st.text_input(
                        "Custom Ollama Model Tag",
                        value=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                    )
                else:
                    selected_model = chosen
            else:
                selected_model = st.text_input(
                    "Ollama Model Tag",
                    value=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                    help="e.g. llama3.2, qwen2.5:7b, mistral, gemma2",
                )

        elif provider == "gemini":
            api_key = st.text_input("Gemini API Key (optional if in .env)", value=os.getenv("GEMINI_API_KEY", ""), type="password")
            selected_model = st.selectbox(
                "Gemini Model",
                options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
            )

        elif provider == "openai":
            api_key = st.text_input("OpenAI API Key (optional if in .env)", value=os.getenv("OPENAI_API_KEY", ""), type="password")
            selected_model = st.selectbox(
                "OpenAI Model",
                options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
            )

        st.divider()
        st.markdown("### Demo Scenarios")
        st.selectbox(
            "Load a test case:",
            options=list(DEMO_SCENARIOS.keys()),
            key="demo_selector",
            on_change=_sync_demo_selection,
        )
        st.checkbox(
            "Simulate unsupported replacement promise",
            key="simulate_promise",
            help="Triggers the Troubleshooting Agent to include an unauthorized instant-replacement promise so Policy Reviewer routes it through the Revision Loop.",
        )

    return {
        "kb": kb,
        "provider": provider,
        "api_key": api_key or None,
        "model": selected_model,
        "ollama_base_url": ollama_base_url,
    }


def main() -> None:
    st.set_page_config(
        page_title="AeroBrew Pro X1 — Multi-Agent Support Workbench",
        page_icon="☕",
        layout="wide",
    )
    inject_custom_css()

    for key, default in [
        ("query_input", ""),
        ("simulate_promise", False),
        ("history", []),
        ("uploaded_chunks", []),
        ("eval_report", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    base_kb = load_base_kb()
    cfg = _render_sidebar(base_kb)
    kb: SupportKnowledgeBase = cfg["kb"]
    stats = kb.stats()

    provider_labels = {
        "offline": "OFFLINE · Deterministic RAG",
        "ollama": f"OLLAMA · {cfg['model'] or DEFAULT_OLLAMA_MODEL}",
        "gemini": f"GEMINI · {cfg['model'] or 'gemini-2.5-flash'}",
        "openai": f"OPENAI · {cfg['model'] or 'gpt-4o-mini'}",
    }
    render_header(
        provider_label=provider_labels.get(cfg["provider"], cfg["provider"].upper()),
        orchestrator_label="LangGraph StateGraph" if HAS_LANGGRAPH else "Local Conditional StateGraph",
        doc_count=stats["documents"],
        chunk_count=stats["total_chunks"],
    )

    tab_assist, tab_kb, tab_eval, tab_hist = st.tabs([
        "Support Workbench",
        "Knowledge Base Explorer",
        "Analytics & Evaluation Lab",
        f"Session History ({len(st.session_state['history'])})",
    ])

    # ------------------------------------------------------------------
    # TAB 1: SUPPORT WORKBENCH
    # ------------------------------------------------------------------
    with tab_assist:
        with st.container(border=True):
            st.markdown('<div class="vc-section-eyebrow">Quick-Load Showcase Scenarios</div>', unsafe_allow_html=True)
            sc_cols = st.columns(4)
            quick_buttons = [
                ("1. E02 Descaling (Approved)", "1. Grounded Troubleshooting (E02 Descaling -> APPROVED)"),
                ("2. Policy Revision (Corrected)", "2. Unsupported Replacement Promise -> Policy Correction (CORRECTED)"),
                ("3. Safety Short-Circuit (Escalated)", "3. Safety Hazard / Undocumented Fault -> Escalation (ESCALATED)"),
                ("4. Bulletin Conflict (Escalated)", "4. Contradictory Warranty vs. Service Bulletin -> Human Review (ESCALATED)"),
            ]
            for col, (btn_label, scenario_key) in zip(sc_cols, quick_buttons):
                q_text, q_sim = DEMO_SCENARIOS[scenario_key]
                col.button(
                    btn_label,
                    key=f"quick_{scenario_key}",
                    use_container_width=True,
                    on_click=_apply_quick_query,
                    args=(q_text, q_sim),
                )

            st.markdown('<div class="vc-section-eyebrow" style="margin-top:0.5rem;">Error Code Quick-Lookup</div>', unsafe_allow_html=True)
            ec_cols = st.columns(len(ERROR_CODE_QUICK_PROMPTS))
            for col, (code, prompt) in zip(ec_cols, ERROR_CODE_QUICK_PROMPTS.items()):
                col.button(
                    f"Code {code}",
                    key=f"err_{code}",
                    use_container_width=True,
                    on_click=_apply_quick_query,
                    args=(prompt, False),
                )

            with st.expander("Optional Appliance & Warranty Context (Age, Usage, Batch)", expanded=False):
                c_age, c_env, c_batch = st.columns(3)
                age_months = c_age.slider("Machine Age (months, 0 = unspecified)", min_value=0, max_value=48, value=0)
                usage_env = c_env.selectbox("Usage Environment", ["Unspecified", "Home / Personal", "Commercial / Coffee Shop"])
                batch_code = c_batch.selectbox(
                    "Batch / Service Bulletin",
                    ["Unspecified", "Standard Batch", "VC-ABX1-B2 (Service Bulletin SB-2026-04)"],
                )

            user_query = st.text_area(
                "Describe your AeroBrew Pro X1 issue, error code, or warranty question:",
                key="query_input",
                height=100,
                placeholder="e.g., My machine shows Error E02 and steam pressure is weak...",
            )

            run_clicked = st.button("Run Multi-Agent Support Pipeline", type="primary", use_container_width=True)

        if run_clicked:
            if not user_query.strip():
                st.warning("Please enter a support question or click one of the quick-load scenarios above.")
            else:
                effective_query = _enrich_query_with_context(user_query.strip(), age_months, usage_env, batch_code)
                with st.spinner("Running Triage -> Troubleshooting -> Policy Reviewer..."):
                    result = run_support_pipeline(
                        user_query=effective_query,
                        kb=kb,
                        simulate_unsupported_promise=st.session_state["simulate_promise"],
                        llm_provider=cfg["provider"],
                        api_key=cfg["api_key"],
                        llm_model=cfg["model"],
                        ollama_base_url=cfg["ollama_base_url"],
                    )
                st.session_state["history"].insert(0, {"query": user_query.strip(), "result": result})
                _render_result(user_query.strip(), result)
        elif st.session_state["history"]:
            latest = st.session_state["history"][0]
            _render_result(latest["query"], latest["result"])
        else:
            with st.container(border=True):
                st.markdown('<div class="vc-section-eyebrow">How This Multi-Agent Pipeline Works</div>', unsafe_allow_html=True)
                render_empty_workbench_guide()

    # ------------------------------------------------------------------
    # TAB 2: KNOWLEDGE BASE EXPLORER
    # ------------------------------------------------------------------
    with tab_kb:
        kb_col1, kb_col2 = st.columns([1.2, 1])
        with kb_col1:
            st.subheader("Live BM25 Retrieval Tester")
            bm25_q = st.text_input("Test retrieval query:", placeholder="e.g. citric descaler E02 or SB-2026-04 boiler")
            bm25_scope = st.multiselect(
                "Filter document types:",
                options=["manual", "faq", "warranty", "bulletin", "other"],
                default=["manual", "faq", "warranty", "bulletin"],
            )
            if bm25_q.strip():
                hits = kb.retrieve(bm25_q.strip(), top_k=5, doc_types=bm25_scope or None)
                if not hits:
                    st.info("No matching chunks found.")
                for h in hits:
                    with st.expander(f"{h.chunk.citation}  ·  BM25: {h.score:.4f}", expanded=True):
                        st.write(h.chunk.text)

        with kb_col2:
            st.subheader("Error Code Quick-Reference (E01–E06)")
            st.dataframe(ERROR_CODE_REFERENCE, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Indexed Documents & Section Chunks")
        doc_cols = st.columns(min(4, max(1, stats["documents"])))
        doc_items = [(k, v) for k, v in stats.items() if k not in {"total_chunks", "documents"}]
        for idx, (doc_name, count) in enumerate(doc_items):
            doc_cols[idx % len(doc_cols)].markdown(
                render_kpi_card(doc_name.replace(".pdf", ""), f"{count}", "indexed sections"),
                unsafe_allow_html=True,
            )

        st.write("")
        filter_doc = st.selectbox(
            "Filter chunks by document:",
            options=["All Documents"] + sorted({c.doc_name for c in kb.chunks}),
        )
        for ch in kb.chunks:
            if filter_doc != "All Documents" and ch.doc_name != filter_doc:
                continue
            with st.expander(f"{ch.citation}  (`{ch.doc_type}`)", expanded=False):
                st.write(ch.text)

    # ------------------------------------------------------------------
    # TAB 3: ANALYTICS & EVALUATION LAB
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Session Telemetry")
        hist = st.session_state["history"]
        if not hist:
            st.info("Run one or more queries in the Support Workbench to populate live session telemetry.")
        else:
            verdicts = Counter(h["result"].get("review_verdict", "UNKNOWN") for h in hist)
            categories = Counter(h["result"].get("triage_category", "unknown") for h in hist)
            latencies = [float(h["result"].get("total_duration_ms", 0.0)) for h in hist]
            avg_ms = sum(latencies) / len(latencies) if latencies else 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(render_kpi_card("Total Queries", str(len(hist)), "in current session"), unsafe_allow_html=True)
            k2.markdown(render_kpi_card("Approved", str(verdicts.get("APPROVED", 0)), "first-pass compliant"), unsafe_allow_html=True)
            k3.markdown(render_kpi_card("Corrected", str(verdicts.get("CORRECTED", 0)), "revision loop triggered"), unsafe_allow_html=True)
            k4.markdown(render_kpi_card("Avg Latency", f"{avg_ms:.1f} ms", f"Escalated: {verdicts.get('ESCALATED', 0)}"), unsafe_allow_html=True)

            st.write("")
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Verdict Distribution**")
                st.bar_chart(dict(verdicts))
            with ch2:
                st.markdown("**Triage Category Breakdown**")
                st.bar_chart(dict(categories))

        st.divider()
        st.subheader("Capstone Benchmark Evaluation Suite (8 Canonical Scenarios)")
        st.caption(
            "Runs all 8 end-to-end test cases (Grounded RAG, Policy Guardrail, Safety Short-Circuit, "
            "Bulletin Conflict, Persistent E05, Temporal OOW Parsing, Negated Replacement, Undocumented Fault) "
            "against the currently selected LLM configuration."
        )
        if st.button("Run 8-Case Evaluation Suite", type="primary"):
            with st.spinner("Running 8-case multi-agent benchmark..."):
                st.session_state["eval_report"] = run_evaluation_suite(
                    kb=kb,
                    llm_provider=cfg["provider"],
                    api_key=cfg["api_key"],
                    llm_model=cfg["model"],
                    ollama_base_url=cfg["ollama_base_url"],
                )

        report = st.session_state.get("eval_report")
        if report:
            e1, e2, e3, e4 = st.columns(4)
            e1.markdown(render_kpi_card("Pass Rate", f"{report['pass_rate_pct']}%", f"{report['passed_cases']}/{report['total_cases']} cases"), unsafe_allow_html=True)
            e2.markdown(render_kpi_card("Citation Grounding", f"{report['citation_grounding_pct']}%", "zero citation leakage"), unsafe_allow_html=True)
            e3.markdown(render_kpi_card("Avg Latency", f"{report['avg_latency_ms']} ms", f"Total: {report['total_latency_ms']} ms"), unsafe_allow_html=True)
            e4.markdown(render_kpi_card("Engine", str(report["provider"]).upper(), str(report["model"])), unsafe_allow_html=True)

            st.write("")
            table_rows = [
                {
                    "ID": r["case_id"],
                    "Scenario": r["name"],
                    "Category": r["category"],
                    "Expected": r["expected_verdict"],
                    "Actual": r["actual_verdict"],
                    "Citations": r["citations_count"],
                    "Grounded": "Yes" if r["citations_grounded"] else "No",
                    "Latency (ms)": r["duration_ms"],
                    "Status": "PASS" if r["passed"] else "FAIL",
                }
                for r in report["results"]
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Evaluation Report (JSON)",
                data=json.dumps(report, indent=2, ensure_ascii=False),
                file_name="aerobrew_evaluation_report.json",
                mime="application/json",
            )

    # ------------------------------------------------------------------
    # TAB 4: SESSION HISTORY
    # ------------------------------------------------------------------
    with tab_hist:
        if not st.session_state["history"]:
            st.info("No queries executed in this session yet.")
        else:
            if st.button("Clear Session History"):
                st.session_state["history"] = []
                st.rerun()
            for idx, item in enumerate(st.session_state["history"], start=1):
                verdict = item["result"].get("review_verdict", "UNKNOWN")
                dur = item["result"].get("total_duration_ms", 0.0)
                with st.expander(f"#{idx} [{verdict} · {dur:.1f}ms] — {item['query'][:90]}", expanded=(idx == 1)):
                    st.markdown(item["result"].get("final_response", ""))
                    st.caption("Citations: " + ", ".join(item["result"].get("final_citations", [])))


if __name__ == "__main__":
    main()
