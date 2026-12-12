"""Custom HTML/CSS UI components for the VoltCraft AeroBrew Pro X1 Support Workbench."""
from __future__ import annotations

import html
from typing import Any, Dict, List


def inject_custom_css() -> None:
    """Inject bespoke espresso-and-steel typography, cards, tabs, buttons, and layout styling."""
    import streamlit as st

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Hide default Streamlit chrome clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: rgba(250, 248, 245, 0.85);
            backdrop-filter: blur(8px);
        }

        /* Main canvas spacing */
        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 3rem !important;
            max-width: 1280px !important;
        }

        /* ---------------- SIDEBAR (ESPRESSO DARK) ---------------- */
        section[data-testid="stSidebar"] {
            background-color: #181512 !important;
            border-right: 1px solid #2C2621;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {
            color: #EDE7DF;
        }
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stTextInput label,
        section[data-testid="stSidebar"] .stFileUploader label,
        section[data-testid="stSidebar"] .stCheckbox label {
            color: #C7BEB4 !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #26211D !important;
            border: 1px solid #3D352E !important;
            color: #FAF8F5 !important;
            border-radius: 8px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: #26211D !important;
            border: 1px dashed #4E443B !important;
            border-radius: 10px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
            color: #D6CFC7 !important;
        }
        section[data-testid="stSidebar"] button {
            background-color: #2B2520 !important;
            border: 1px solid #4E443B !important;
            color: #F5F0E8 !important;
            border-radius: 8px !important;
        }
        section[data-testid="stSidebar"] button:hover {
            border-color: #D97706 !important;
            color: #FCD34D !important;
        }
        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #F59E0B !important;
            font-family: 'JetBrains Mono', monospace !important;
        }
        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
            color: #A8A29E !important;
        }
        section[data-testid="stSidebar"] hr {
            border-color: #2C2621 !important;
        }

        /* ---------------- SEGMENTED TABS ---------------- */
        div[data-baseweb="tab-list"] {
            background: #EFECE6;
            padding: 5px;
            border-radius: 12px;
            border: 1px solid #E2DDD5;
            gap: 4px;
            margin-bottom: 1rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 8px !important;
            padding: 0.45rem 1rem !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            color: #57534E !important;
            border: none !important;
            background: transparent !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: #FFFFFF !important;
            color: #1C1917 !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 4px rgba(28, 25, 23, 0.08) !important;
        }
        div[data-baseweb="tab-highlight"],
        div[data-baseweb="tab-border"] {
            display: none !important;
        }

        /* ---------------- BUTTONS & INPUTS ---------------- */
        div.stButton > button:not([kind="primary"]),
        div.stDownloadButton > button {
            background: #FFFFFF !important;
            border: 1px solid #E2DDD5 !important;
            color: #292524 !important;
            border-radius: 9px !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.75rem !important;
            transition: all 0.15s ease !important;
            box-shadow: 0 1px 2px rgba(28, 25, 23, 0.03) !important;
        }
        div.stButton > button:not([kind="primary"]):hover,
        div.stDownloadButton > button:hover {
            border-color: #D97706 !important;
            background: #FFFBEB !important;
            color: #92400E !important;
            transform: translateY(-1px);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #B45309 0%, #D97706 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 0.65rem 1.25rem !important;
            box-shadow: 0 4px 12px rgba(180, 83, 9, 0.22) !important;
            transition: all 0.15s ease !important;
        }
        div.stButton > button[kind="primary"]:hover {
            filter: brightness(1.06);
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(180, 83, 9, 0.28) !important;
        }

        /* Bordered containers & expanders as crisp elevated cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF !important;
            border: 1px solid #E5DFD6 !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(28, 25, 23, 0.04) !important;
        }
        div[data-testid="stExpander"] {
            background: #FFFFFF !important;
            border: 1px solid #E5DFD6 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 4px rgba(28, 25, 23, 0.03) !important;
        }
        textarea, input[type="text"], input[type="password"] {
            border-radius: 10px !important;
        }

        /* ---------------- HERO HEADER ---------------- */
        .vc-hero {
            background: linear-gradient(135deg, #181512 0%, #29231E 62%, #443122 100%);
            border: 1px solid #3D352E;
            border-radius: 16px;
            padding: 1.3rem 1.65rem;
            margin-bottom: 1.15rem;
            color: #FAF8F5;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            box-shadow: 0 10px 28px -10px rgba(24, 21, 18, 0.32);
        }
        .vc-hero-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #F59E0B;
            margin-bottom: 0.25rem;
        }
        .vc-hero-title {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: #FAF8F5;
        }
        .vc-hero-sub {
            font-size: 0.86rem;
            color: #D6CFC7;
            margin-top: 0.22rem;
        }
        .vc-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }
        .vc-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            padding: 0.34rem 0.72rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: #F5F0E8;
            white-space: nowrap;
        }
        .vc-pill-accent {
            background: rgba(217, 119, 6, 0.22);
            border-color: rgba(245, 158, 11, 0.48);
            color: #FCD34D;
        }

        /* ---------------- PIPELINE STEPPER ---------------- */
        .vc-pipeline {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            background: #FFFFFF;
            border: 1px solid #E5DFD6;
            border-radius: 12px;
            padding: 0.8rem 1.1rem;
            margin: 0.75rem 0;
            box-shadow: 0 2px 6px rgba(28, 25, 23, 0.04);
        }
        .vc-node {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.38rem 0.72rem;
            border-radius: 8px;
            font-size: 0.79rem;
            font-weight: 600;
            border: 1px solid #E5DFD6;
            background: #FAF8F5;
            color: #1C1917;
        }
        .vc-node-ok { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }
        .vc-node-warn { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }
        .vc-node-danger { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
        .vc-node-time {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            opacity: 0.8;
            font-weight: 500;
        }
        .vc-arrow { color: #A8A29E; font-weight: 700; font-size: 0.88rem; }

        /* ---------------- VERDICT BANNER ---------------- */
        .vc-verdict {
            background: #FFFFFF;
            border: 1px solid #E5DFD6;
            border-left-width: 5px;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(28, 25, 23, 0.04);
        }
        .vc-verdict-approved { border-left-color: #059669; }
        .vc-verdict-corrected { border-left-color: #D97706; }
        .vc-verdict-escalated { border-left-color: #DC2626; }
        .vc-verdict-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.4rem;
        }
        .vc-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            padding: 0.24rem 0.62rem;
            border-radius: 6px;
            letter-spacing: 0.04em;
        }
        .vc-badge-approved { background: #D1FAE5; color: #065F46; }
        .vc-badge-corrected { background: #FEF3C7; color: #92400E; }
        .vc-badge-escalated { background: #FEE2E2; color: #991B1B; }
        .vc-meta-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.55rem; }
        .vc-chip {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            background: #F5F0E8;
            color: #44403C;
            padding: 0.2rem 0.55rem;
            border-radius: 5px;
            border: 1px solid #E5DFD6;
        }

        /* ---------------- SECTION LABELS & TICKETS ---------------- */
        .vc-section-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #78716C;
            margin-bottom: 0.35rem;
        }
        .vc-ticket {
            background: #FFFDF9;
            border: 1px solid #FDE68A;
            border-left: 5px solid #DC2626;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }
        .vc-ticket-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .vc-ticket-id {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.92rem;
            color: #1C1917;
        }
        .vc-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E5DFD6;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 2px 6px rgba(28, 25, 23, 0.03);
        }
        .vc-kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #78716C;
        }
        .vc-kpi-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.5rem;
            font-weight: 700;
            color: #1C1917;
            margin-top: 0.18rem;
        }
        .vc-kpi-sub { font-size: 0.75rem; color: #78716C; margin-top: 0.15rem; }

        /* ---------------- ARCHITECTURE EMPTY STATE ---------------- */
        .vc-arch-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.85rem;
            margin-top: 0.75rem;
        }
        .vc-arch-step {
            background: #FAF8F5;
            border: 1px solid #E5DFD6;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .vc-arch-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            color: #B45309;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .vc-arch-name {
            font-size: 0.92rem;
            font-weight: 700;
            color: #1C1917;
            margin: 0.2rem 0;
        }
        .vc-arch-desc {
            font-size: 0.8rem;
            color: #57534E;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(provider_label: str, orchestrator_label: str, doc_count: int, chunk_count: int) -> None:
    import streamlit as st

    st.markdown(
        f"""
        <div class="vc-hero">
            <div>
                <div class="vc-hero-eyebrow">VoltCraft Diagnostics &amp; Policy Governance</div>
                <h1 class="vc-hero-title">AeroBrew Pro X1 — Multi-Agent Support Workbench</h1>
                <div class="vc-hero-sub">
                    Grounded BM25 RAG with Conditional Safety Short-Circuit, Bounded Policy Revision Loop &amp; Escalation Triage
                </div>
            </div>
            <div class="vc-pill-row">
                <span class="vc-pill vc-pill-accent">{html.escape(provider_label)}</span>
                <span class="vc-pill">{html.escape(orchestrator_label)}</span>
                <span class="vc-pill">{doc_count} Docs · {chunk_count} Sections</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_flow(agent_trace: List[Dict[str, Any]], total_ms: float) -> None:
    import streamlit as st

    nodes_html: List[str] = []
    for idx, step in enumerate(agent_trace):
        agent = html.escape(str(step.get("agent", "Agent")))
        status = str(step.get("status", ""))
        dur = step.get("duration_ms")
        dur_html = f'<span class="vc-node-time">{dur:.1f}ms</span>' if isinstance(dur, (int, float)) else ""

        cls = "vc-node"
        if status in ("APPROVED", "completed"):
            cls += " vc-node-ok"
        elif "revised" in status or status in ("NEEDS_REVISION", "CORRECTED"):
            cls += " vc-node-warn"
        elif status in ("ESCALATED", "safety_short_circuit"):
            cls += " vc-node-danger"

        label = f"{agent} · {html.escape(status)}"
        nodes_html.append(f'<span class="{cls}">{label} {dur_html}</span>')
        if idx < len(agent_trace) - 1:
            nodes_html.append('<span class="vc-arrow">→</span>')

    if total_ms:
        nodes_html.append(f'<span class="vc-node-time" style="margin-left:auto;">Total: {total_ms:.1f}ms</span>')

    st.markdown(f'<div class="vc-pipeline">{"".join(nodes_html)}</div>', unsafe_allow_html=True)


def render_verdict_banner(result: Dict[str, Any]) -> None:
    import streamlit as st

    verdict = str(result.get("review_verdict", "UNKNOWN"))
    cls_map = {
        "APPROVED": ("vc-verdict-approved", "vc-badge-approved", "Grounded & Policy-Compliant"),
        "CORRECTED": ("vc-verdict-corrected", "vc-badge-corrected", "Unsupported Promise Intercepted & Revised"),
        "ESCALATED": ("vc-verdict-escalated", "vc-badge-escalated", "Escalated to Tier-2 Human Specialist"),
    }
    card_cls, badge_cls, subtitle = cls_map.get(verdict, ("vc-verdict-corrected", "vc-badge-corrected", verdict))

    chips = [
        f"Category: {result.get('triage_category', 'n/a')}",
        f"Severity: {str(result.get('triage_severity', 'n/a')).upper()}",
        f"Request: {result.get('request_type', 'n/a')}",
    ]
    codes = result.get("error_codes") or []
    if codes:
        chips.append("Codes: " + ", ".join(codes))
    age = result.get("detected_age_months")
    if age is not None:
        chips.append(f"Detected Age: {age:g} mo")
    if result.get("revision_count", 0):
        chips.append(f"Revisions: {result['revision_count']}")

    chips_html = "".join(f'<span class="vc-chip">{html.escape(str(c))}</span>' for c in chips)

    st.markdown(
        f"""
        <div class="vc-verdict {card_cls}">
            <div class="vc-verdict-top">
                <div>
                    <span class="vc-badge {badge_cls}">{html.escape(verdict)}</span>
                    <span style="margin-left:0.6rem;font-weight:600;color:#1C1917;">{html.escape(subtitle)}</span>
                </div>
            </div>
            <div style="font-size:0.88rem;color:#44403C;">{html.escape(str(result.get("review_notes", "")))}</div>
            <div class="vc-meta-chips">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_escalation_ticket(ticket: Dict[str, Any]) -> None:
    import streamlit as st

    tid = html.escape(str(ticket.get("ticket_id", "ESC-UNKNOWN")))
    prio = html.escape(str(ticket.get("priority", "HIGH")))
    reason = html.escape(str(ticket.get("escalation_reason", ticket.get("reason", ""))))
    category = html.escape(str(ticket.get("category", "n/a")))
    summary = html.escape(str(ticket.get("triage_summary", "")))

    st.markdown(
        f"""
        <div class="vc-ticket">
            <div class="vc-ticket-head">
                <span class="vc-ticket-id">Tier-2 Escalation Ticket · {tid}</span>
                <span class="vc-badge vc-badge-escalated">PRIORITY: {prio}</span>
            </div>
            <div style="font-size:0.86rem;color:#44403C;margin-bottom:0.35rem;">
                <strong>Category:</strong> {category} &nbsp;|&nbsp; <strong>Trigger:</strong> {reason}
            </div>
            <div style="font-size:0.84rem;color:#57534E;">{summary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="vc-kpi-card">'
        f'<div class="vc-kpi-label">{html.escape(label)}</div>'
        f'<div class="vc-kpi-val">{html.escape(value)}</div>'
        f'<div class="vc-kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
    )


def render_empty_workbench_guide() -> None:
    import streamlit as st

    st.markdown(
        """
        <div class="vc-arch-grid">
            <div class="vc-arch-step">
                <div class="vc-arch-num">Step 01 · Triage Agent</div>
                <div class="vc-arch-name">Intent, Codes &amp; Risk</div>
                <div class="vc-arch-desc">Extracts error codes (E01–E06), warranty age, commercial usage, and short-circuits safety hazards.</div>
            </div>
            <div class="vc-arch-step">
                <div class="vc-arch-num">Step 02 · Troubleshooting</div>
                <div class="vc-arch-name">BM25 Grounded Steps</div>
                <div class="vc-arch-desc">Queries Manual &amp; FAQ passages with strict <code>[Doc | Page | Section]</code> citations and zero leakage.</div>
            </div>
            <div class="vc-arch-step">
                <div class="vc-arch-num">Step 03 · Policy Reviewer</div>
                <div class="vc-arch-name">Compliance &amp; Revision</div>
                <div class="vc-arch-desc">Audits against Warranty Policy &amp; Service Bulletins; intercepts unauthorized promises or escalates conflicts.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
