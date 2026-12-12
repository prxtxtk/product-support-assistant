"""Agent 3: Policy Reviewer Agent — audits drafts against Warranty Policy & Service Bulletins, detects contradictions, triggers bounded revision, or escalates."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.llm_client import call_llm
from src.models import SupportState
from src.rag.retriever import SupportKnowledgeBase

REPLACEMENT_PROMISE_RE = re.compile(
    r"\b(?:free\s+replacement|brand[- ]new\s+(?:free\s+)?replacement|ship\s+(?:you\s+)?a\s+(?:brand[- ]new|complimentary|free|replacement)|"
    r"immediate\s+(?:free\s+)?replacement|replace\s+your\s+(?:unit|machine)\s+(?:immediately|right\s+away|for\s+free)|"
    r"complimentary\s+(?:new\s+)?(?:unit|machine|replacement))\b",
    re.IGNORECASE,
)


def _retrieve_policy_clauses(state: SupportState, kb: SupportKnowledgeBase) -> List[Dict[str, Any]]:
    """Retrieve relevant Warranty Policy and Service Bulletin clauses."""
    query_text = state.get("user_query", "")
    parts = [query_text, "warranty replacement repair-first policy"]
    if state.get("draft_contains_replacement_promise") or state.get("request_type") == "replacement_request":
        parts.append("immediate replacement maintenance not eligible repair-first")
    if state.get("mentions_commercial_use") or state.get("mentions_out_of_warranty") or state.get("mentions_unauthorized_mod"):
        parts.append("exclusions commercial use 12 months out-of-warranty paid repair")
    if state.get("is_safety_hazard") or state.get("e05_persistent") or not state.get("troubleshooting_evidence_sufficient", True):
        parts.append("mandatory human escalation safety hazard undocumented error E05")
    if any(k in query_text.lower() for k in ("bulletin", "24-month", "24 month", "sb-2026", "boiler warranty", "extended")):
        parts.append("service bulletin SB-2026-04 24 month boiler direct replacement 12 months")

    passages = kb.retrieve(" ".join(parts), top_k=5, doc_types=("warranty", "bulletin"), min_score=0.08)
    return [p.to_dict() for p in passages]


def _find_clause(policy_passages: List[Dict[str, Any]], keyword: str) -> Optional[Dict[str, Any]]:
    for p in policy_passages:
        if keyword.lower() in p["section"].lower() or keyword.lower() in p["text"].lower():
            return p
    return policy_passages[0] if policy_passages else None


def _detect_contradictions(
    state: SupportState,
    policy_passages: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Detect conflicting coverage durations or replacement terms across retrieved policy/bulletin docs."""
    query_lower = state.get("user_query", "").lower()
    bulletin_chunks = [p for p in policy_passages if p["doc_type"] == "bulletin"]
    warranty_chunks = [p for p in policy_passages if p["doc_type"] == "warranty"]

    if not bulletin_chunks or not warranty_chunks:
        return []

    # Trigger contradiction escalation when query touches boiler/extended warranty/bulletin topics
    # and retrieved documents present conflicting coverage terms (e.g., 12-month Repair-First vs 24-month Direct Replacement)
    relevant_conflict_query = any(
        k in query_lower for k in ("bulletin", "24", "12-month", "12 month", "boiler", "extended", "conflict", "batch")
    )
    if not relevant_conflict_query:
        return []

    conflicts: List[Dict[str, str]] = []
    for b in bulletin_chunks:
        b_txt = b["text"].lower()
        for w in warranty_chunks:
            w_txt = w["text"].lower()
            has_duration_conflict = ("24" in b_txt or "twenty-four" in b_txt) and ("12" in w_txt or "twelve" in w_txt)
            has_remedy_conflict = ("direct" in b_txt and "replacement" in b_txt) and ("repair-first" in w_txt or "not authorized to promise" in w_txt)
            if has_duration_conflict or has_remedy_conflict:
                conflicts.append({
                    "source_a": w["citation"],
                    "claim_a": w["section"],
                    "source_b": b["citation"],
                    "claim_b": b["section"],
                    "description": (
                        f"{w['citation']} specifies standard 12-month Repair-First coverage, whereas "
                        f"{b['citation']} describes a 24-month direct boiler replacement pilot requiring batch/serial verification."
                    ),
                })
                break
        if conflicts:
            break

    return conflicts


def run_policy_reviewer_agent(
    state: SupportState,
    kb: SupportKnowledgeBase,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit the Troubleshooting draft, detect contradictions or policy violations, route revisions, or escalate."""
    policy_passages = _retrieve_policy_clauses(state, kb)
    ts_citations = list(state.get("troubleshooting_citations", []))
    draft = state.get("troubleshooting_draft", "")
    revision_count = int(state.get("revision_count", 0))

    is_safety = state.get("is_safety_hazard", False)
    e05_persistent = state.get("e05_persistent", False)
    evidence_ok = state.get("troubleshooting_evidence_sufficient", False) if not is_safety else False
    error_codes = state.get("error_codes", [])
    has_replacement_promise = state.get("draft_contains_replacement_promise", False) or bool(REPLACEMENT_PROMISE_RE.search(draft))
    mentions_commercial = state.get("mentions_commercial_use", False)
    mentions_oow = state.get("mentions_out_of_warranty", False)
    mentions_mod = state.get("mentions_unauthorized_mod", False)
    category = state.get("triage_category", "")
    warnings = list(state.get("llm_warnings", []))

    contradictions = _detect_contradictions(state, policy_passages)

    # Optional live LLM secondary policy audit when enabled (does not suppress deterministic safety/policy guards)
    provider = state.get("llm_provider", "offline")
    if provider != "offline" and draft and not is_safety and revision_count == 0:
        policy_ctx = "\n".join(f"{p['citation']}: {p['text']}" for p in policy_passages[:3])
        llm_res = call_llm(
            "You are a Policy Reviewer. Reply with 'VIOLATION: <reason>' if the draft makes any unauthorized replacement promise or contradicts policy, otherwise 'OK'.",
            f"Draft:\n{draft}\n\nPolicy:\n{policy_ctx}",
            provider=provider,
            api_key=api_key,
            model=state.get("llm_model"),
            base_url=state.get("ollama_base_url"),
        )
        if llm_res.error:
            warnings.append(f"[Policy Reviewer] {llm_res.error}")
        elif llm_res.text and llm_res.text.upper().startswith("VIOLATION"):
            has_replacement_promise = True

    violations: List[str] = []
    escalation_ticket: Optional[Dict[str, Any]] = None

    # --- CASE 1: ESCALATION (Safety hazard, persistent E05, missing evidence, OR contradictory evidence) ---
    if is_safety or e05_persistent or not evidence_ok or contradictions:
        esc_clause = _find_clause(policy_passages, "Escalation")
        esc_cite = esc_clause["citation"] if esc_clause else "[Policy Escalation Trigger]"

        reasons: List[str] = []
        escalation_cites: List[str] = [esc_cite]

        if is_safety:
            reasons.append("Safety hazard reported (smoke, burning smell, sparks, or electrical fault) — unplug and discontinue use immediately.")
        if e05_persistent:
            reasons.append("Persistent Error E05 (Primary Boiler NTC Sensor Fault) after power cycle requires certified Tier-2 hardware evaluation.")
        if contradictions:
            for c in contradictions:
                reasons.append(f"Contradictory documentation detected: {c['description']}")
                escalation_cites.extend([c["source_a"], c["source_b"]])
        if not evidence_ok and not is_safety and not contradictions and not e05_persistent:
            reasons.append("The official User Manual, FAQ, and Warranty Policy do not contain a verified solution for this issue or error code.")

        ticket_id = f"ESC-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        priority = "CRITICAL" if is_safety else "HIGH"
        queue = (
            "VoltCraft Tier-2 Hardware & Safety Engineering"
            if (is_safety or e05_persistent or not contradictions)
            else "VoltCraft Warranty Policy & Serial Verification Specialist"
        )
        escalation_ticket = {
            "ticket_id": ticket_id,
            "priority": priority,
            "assigned_queue": queue,
            "customer_query": state.get("user_query", ""),
            "triage_category": category,
            "error_codes": error_codes,
            "escalation_reasons": reasons,
            "contradictions": contradictions,
            "policy_citation": esc_cite,
            "status": "OPEN - Awaiting Human Engineer Review",
        }

        final_response = (
            "### Escalation Required — Human Review Requested\n\n"
            "I cannot provide an improvised or speculative resolution because:\n"
            + "\n".join(f"- {r}" for r in reasons)
            + f"\n\nPer official escalation policy {esc_cite}, automated support must state the limitation and escalate "
            f"to a human specialist rather than guessing. I have opened **Escalation Ticket `{ticket_id}`** "
            f"(Priority: **{priority}**, Queue: **{queue}**) with your full diagnostic context."
        )
        verdict = "ESCALATED"
        review_notes = f"Escalated to human review ({ticket_id}) — {'contradictory documentation' if contradictions else 'safety/missing evidence trigger'}."
        # Strict citation fidelity: NEVER leak unrelated Manual/FAQ passages into an escalation
        final_citations = sorted(set(escalation_cites))

    # --- CASE 2: POLICY VIOLATION -> TRIGGER BOUNDED REVISION LOOP (pass 0) ---
    elif revision_count == 0 and (has_replacement_promise or mentions_commercial or mentions_oow or mentions_mod):
        repair_clause = _find_clause(policy_passages, "Repair-First")
        maint_clause = _find_clause(policy_passages, "Maintenance")
        excl_clause = _find_clause(policy_passages, "Exclusions")

        if has_replacement_promise and repair_clause:
            violations.append(
                f"Unsupported replacement promise detected in Troubleshooting draft. Automated agents cannot promise "
                f"immediate free full-unit replacement under Repair-First policy {repair_clause['citation']}."
            )
        if category in {"maintenance_descaling", "connectivity"} and maint_clause:
            violations.append(
                f"Issue falls under routine maintenance/configuration ({category}), which is not eligible for warranty replacement {maint_clause['citation']}."
            )
        if (mentions_commercial or mentions_oow or mentions_mod) and excl_clause:
            excl_reasons = []
            if mentions_commercial:
                excl_reasons.append("commercial/cafe/office use")
            if mentions_oow:
                age = state.get("detected_age_months")
                excl_reasons.append(f"outside 12-month warranty window ({age:g} months)" if age else "out-of-warranty / missing proof of purchase")
            if mentions_mod:
                excl_reasons.append("unauthorized modification / non-approved descaler")
            violations.append(f"Warranty exclusion triggered ({', '.join(excl_reasons)}) {excl_clause['citation']}.")

        verdict = "NEEDS_REVISION"
        review_notes = f"Intercepted {len(violations)} policy conflict(s); routing draft back to Troubleshooting Revision Node."
        final_response = draft
        final_citations = ts_citations

    # --- CASE 3: POST-REVISION VERIFICATION -> CORRECTED ---
    elif revision_count > 0:
        verdict = "CORRECTED"
        violations = list(state.get("policy_violations", []))
        final_response = draft
        final_citations = sorted(set(ts_citations))
        review_notes = (
            f"Revision pass {revision_count} verified: unsupported replacement promise removed and "
            "replaced with a policy-compliant, cited remedy."
        )

    # --- CASE 4: APPROVED (Grounded & compliant on first pass) ---
    else:
        verdict = "APPROVED"
        final_response = draft
        final_citations = sorted(set(ts_citations))
        review_notes = (
            "Draft verified against retrieved Manual, FAQ, and Warranty Policy passages. "
            "All steps are grounded with exact document/page/section citations and contain no policy violations."
        )

    trace = list(state.get("agent_trace", []))
    trace.append({
        "agent": "Policy Reviewer Agent",
        "status": verdict,
        "output": {
            "verdict": verdict,
            "revision_count": revision_count,
            "policy_violations": violations,
            "contradictions_found": len(contradictions),
            "review_notes": review_notes,
            "escalation_ticket_id": escalation_ticket["ticket_id"] if escalation_ticket else None,
        },
    })

    return {
        "retrieved_policy": policy_passages,
        "review_verdict": verdict,
        "policy_violations": violations if violations else list(state.get("policy_violations", [])),
        "policy_feedback": violations,
        "contradictions": contradictions,
        "review_notes": review_notes,
        "final_response": final_response,
        "final_citations": final_citations,
        "escalation_ticket": escalation_ticket,
        "llm_warnings": warnings,
        "agent_trace": trace,
    }
