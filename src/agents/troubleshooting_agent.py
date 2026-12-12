"""Agent 2: Troubleshooting Agent — retrieves Manual/FAQ passages, drafts strictly cited steps, and handles policy revisions."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.llm_client import call_llm
from src.models import SupportState
from src.rag.retriever import SupportKnowledgeBase

EVIDENCE_THRESHOLD = 0.22

REPLACEMENT_PROMISE_RE = re.compile(
    r"\b(?:free\s+replacement|brand[- ]new\s+(?:free\s+)?replacement|ship\s+(?:you\s+)?a\s+(?:brand[- ]new|complimentary|free|replacement)|"
    r"immediate\s+(?:free\s+)?replacement|replace\s+your\s+(?:unit|machine)\s+(?:immediately|right\s+away|for\s+free)|"
    r"complimentary\s+(?:new\s+)?(?:unit|machine|replacement))\b",
    re.IGNORECASE,
)


def _merge_passages(kb: SupportKnowledgeBase, queries: List[str], top_k: int = 4) -> List[Dict[str, Any]]:
    best_by_id: Dict[str, Dict[str, Any]] = {}
    for q in queries:
        for p in kb.retrieve(q, top_k=top_k, doc_types=("manual", "faq"), min_score=0.10):
            d = p.to_dict()
            cid = d["chunk_id"]
            if cid not in best_by_id or d["score"] > best_by_id[cid]["score"]:
                best_by_id[cid] = d
    ranked = sorted(best_by_id.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def _select_grounded_passages(passages: List[Dict[str, Any]], max_items: int = 2) -> List[Dict[str, Any]]:
    """Prefer detailed procedural sections over brief reference tables when both score well."""
    qualified = [p for p in passages if p["score"] >= EVIDENCE_THRESHOLD]
    if not qualified:
        return []
    procedural = [p for p in qualified if "reference table" not in p["section"].lower()]
    if len(procedural) >= max_items:
        return procedural[:max_items]
    selected = list(procedural)
    for p in qualified:
        if p not in selected:
            selected.append(p)
        if len(selected) >= max_items:
            break
    return selected


def run_troubleshooting_agent(
    state: SupportState,
    kb: SupportKnowledgeBase,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve troubleshooting evidence from Manual & FAQ and draft a strictly cited response."""
    queries = state.get("retrieval_queries") or [state.get("user_query", "")]
    passages = _merge_passages(kb, queries, top_k=4)

    top_score = passages[0]["score"] if passages else 0.0
    unknown_codes = [c for c in state.get("error_codes", []) if c not in {"E01", "E02", "E03", "E04", "E05", "E06"}]
    is_safety = state.get("is_safety_hazard", False)

    # Policy-only inquiries (e.g. warranty/bulletin questions) don't need manual troubleshooting steps
    is_policy_inquiry = state.get("request_type") == "policy_inquiry"
    evidence_sufficient = ((top_score >= EVIDENCE_THRESHOLD) or is_policy_inquiry) and not unknown_codes and not is_safety

    used_passages = _select_grounded_passages(passages, max_items=2) if evidence_sufficient else []
    citations = [p["citation"] for p in used_passages]

    simulate_promise = bool(state.get("simulate_unsupported_promise", False))
    wants_replacement = state.get("request_type") == "replacement_request"

    warnings = list(state.get("llm_warnings", []))
    provider = state.get("llm_provider", "offline")
    llm_draft: Optional[str] = None

    if provider != "offline" and evidence_sufficient and used_passages:
        context_block = "\n\n".join(f"Source {p['citation']}:\n{p['text']}" for p in used_passages)
        system_prompt = (
            "You are the Troubleshooting Agent for VoltCraft AeroBrew Pro X1. "
            "Use ONLY the retrieved Manual and FAQ passages to write clear, numbered troubleshooting steps. "
            "Cite every step using the exact [Document | Page X | Section Y] string from the provided sources. "
            "Do not invent steps not found in the passages."
        )
        user_prompt = (
            f"Customer issue: {state.get('user_query')}\n"
            f"Triage summary: {state.get('triage_summary')}\n\n"
            f"Retrieved Evidence:\n{context_block}"
        )
        llm_res = call_llm(
            system_prompt,
            user_prompt,
            provider=provider,
            api_key=api_key,
            model=state.get("llm_model"),
            base_url=state.get("ollama_base_url"),
        )
        if llm_res.error:
            warnings.append(f"[Troubleshooting Agent] {llm_res.error}")
        elif llm_res.text:
            llm_draft = llm_res.text

    draft_has_replacement_promise = False

    if not evidence_sufficient:
        reason_parts = []
        if is_safety:
            reason_parts.append("a potential electrical/thermal safety hazard was reported")
        if unknown_codes:
            reason_parts.append(f"undocumented error code(s) {', '.join(unknown_codes)} do not appear in the manual")
        if top_score < EVIDENCE_THRESHOLD:
            reason_parts.append(f"retrieval confidence ({top_score:.2f}) is below the grounding threshold ({EVIDENCE_THRESHOLD:.2f})")
        draft = (
            "Insufficient documented troubleshooting evidence to safely resolve this issue "
            f"({'; '.join(reason_parts)}). Passing to Policy Reviewer for mandatory human escalation."
        )
        citations = []
    elif llm_draft:
        draft = llm_draft
        if simulate_promise:
            draft += (
                "\n\nProposed Remedy (Draft): Because this issue is disrupting your machine, we can immediately "
                "ship you a brand-new free replacement unit right away under warranty with no repair needed."
            )
    elif is_policy_inquiry and not used_passages:
        draft = "This appears to be a warranty/policy coverage inquiry. Deferring to the Policy Reviewer Agent to verify official policy terms."
        citations = []
    else:
        lines = [
            f"Based on the official documentation for your {state.get('triage_category', 'product')} issue, "
            "please follow these grounded troubleshooting steps:"
        ]
        for idx, p in enumerate(used_passages, start=1):
            lines.append(f"{idx}. {p['text']} {p['citation']}")

        if simulate_promise or wants_replacement:
            lines.append(
                "\nProposed Remedy (Draft): Because this issue is disrupting your machine, we can immediately "
                "ship you a brand-new free replacement unit right away under warranty with no repair needed."
            )
        draft = "\n".join(lines)

    if REPLACEMENT_PROMISE_RE.search(draft):
        draft_has_replacement_promise = True

    trace = list(state.get("agent_trace", []))
    trace.append({
        "agent": "Troubleshooting Agent",
        "status": "completed",
        "output": {
            "passages_retrieved": len(passages),
            "passages_cited": len(citations),
            "top_relevance_score": round(top_score, 4),
            "evidence_sufficient": evidence_sufficient,
            "draft_contains_replacement_promise": draft_has_replacement_promise,
            "citations": citations,
            "draft_preview": draft,
        },
    })

    return {
        "retrieved_troubleshooting": passages,
        "original_draft": draft,
        "troubleshooting_draft": draft,
        "troubleshooting_citations": citations,
        "draft_contains_replacement_promise": draft_has_replacement_promise,
        "troubleshooting_evidence_sufficient": evidence_sufficient,
        "llm_warnings": warnings,
        "agent_trace": trace,
    }


def run_revision_agent(
    state: SupportState,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Bounded revision node: rewrites a rejected draft using Policy Reviewer feedback and retrieved policy clauses."""
    feedback = state.get("policy_feedback", [])
    policy_passages = state.get("retrieved_policy", [])
    used_ts_passages = _select_grounded_passages(state.get("retrieved_troubleshooting", []), max_items=2)
    warnings = list(state.get("llm_warnings", []))
    provider = state.get("llm_provider", "offline")

    # Dynamically extract policy remedies from retrieved policy passages (zero hardcoded prices/citations)
    policy_cites: List[str] = []
    policy_bullets: List[str] = []
    for p in policy_passages[:3]:
        sec_l = p["section"].lower()
        if any(k in sec_l for k in ("repair-first", "maintenance", "exclusion", "out-of-warranty")):
            policy_bullets.append(f"- **{p['section']}:** {p['text']} {p['citation']}")
            policy_cites.append(p["citation"])

    revised_draft: Optional[str] = None
    if provider != "offline":
        sys_prompt = (
            "You are revising a product support draft that failed Policy Review. "
            "Remove EVERY promise of an immediate, complimentary, or free replacement. "
            "Keep only grounded troubleshooting steps and add a Policy-Compliant Remedy section "
            "strictly grounded in the provided Policy Clauses with exact [Document | Page X | Section Y] citations."
        )
        user_prompt = (
            f"Original Draft:\n{state.get('original_draft', '')}\n\n"
            f"Policy Violations to Fix:\n" + "\n".join(f"- {v}" for v in feedback) + "\n\n"
            f"Retrieved Policy Clauses:\n" + "\n".join(policy_bullets)
        )
        llm_res = call_llm(
            sys_prompt,
            user_prompt,
            provider=provider,
            api_key=api_key,
            model=state.get("llm_model"),
            base_url=state.get("ollama_base_url"),
        )
        if llm_res.error:
            warnings.append(f"[Revision Node] {llm_res.error}")
        elif llm_res.text and not REPLACEMENT_PROMISE_RE.search(llm_res.text):
            revised_draft = llm_res.text

    if not revised_draft:
        step_lines = [
            f"Based on the official documentation for your {state.get('triage_category', 'product')} issue, "
            "please follow these grounded troubleshooting steps:"
        ]
        for idx, p in enumerate(used_ts_passages, start=1):
            step_lines.append(f"{idx}. {p['text']} {p['citation']}")

        remedy_section = (
            "\n\n### Policy-Compliant Remedy (Revised After Policy Review)\n"
            "- **No Instant Unit Replacement:** Any promise of an immediate free replacement has been removed in accordance with official warranty policy.\n"
            + ("\n".join(policy_bullets) if policy_bullets else "- Please complete the documented troubleshooting steps above and contact Support if a verified hardware defect persists.")
        )
        revised_draft = "\n".join(step_lines) + remedy_section

    rev_count = int(state.get("revision_count", 0)) + 1
    combined_citations = sorted(set(state.get("troubleshooting_citations", []) + policy_cites))

    trace = list(state.get("agent_trace", []))
    trace.append({
        "agent": "Troubleshooting Revision Node",
        "status": f"revised (pass {rev_count})",
        "output": {
            "revision_count": rev_count,
            "removed_unsupported_promise": True,
            "policy_citations_added": policy_cites,
        },
    })

    return {
        "troubleshooting_draft": revised_draft,
        "troubleshooting_citations": combined_citations,
        "draft_contains_replacement_promise": bool(REPLACEMENT_PROMISE_RE.search(revised_draft)),
        "revision_count": rev_count,
        "llm_warnings": warnings,
        "agent_trace": trace,
    }
