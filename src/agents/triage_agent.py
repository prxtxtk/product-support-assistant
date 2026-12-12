"""Agent 1: Triage Agent — classifies product issues, extracts codes, parses warranty age, and detects safety/policy flags."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from src.llm_client import call_llm
from src.models import SupportState

ERROR_CODE_RE = re.compile(r"\bE\d{2}\b", re.IGNORECASE)
AGE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?)\b", re.IGNORECASE)
NEGATED_REPLACEMENT_RE = re.compile(
    r"\b(?:not|no|don'?t|do\s+not|never|without)\b[^.?!]{0,30}\b(?:replace|replacement|swap|refund|new\s+(?:unit|machine))\b",
    re.IGNORECASE,
)
E05_PERSIST_RE = re.compile(
    r"\b(?:still|persist\w*|again|keeps?|even\s+after|after\s+(?:i\s+)?(?:unplug\w*|restart\w*|reset\w*|power\s*cycl\w*))\b",
    re.IGNORECASE,
)

SAFETY_KEYWORDS = [
    "smoke", "smoking", "burning", "burn smell", "ozone", "spark", "sparks",
    "shock", "electrocut", "fire", "melted", "tripped breaker", "circuit breaker",
]

COMMERCIAL_KEYWORDS = [
    "coffee shop", "cafe", "café", "restaurant", "commercial", "office kitchen",
    "customers", "barista", "50 drinks", "40 cups", "30 cups", "hospitality",
]

STATIC_OOW_KEYWORDS = [
    "expired", "over a year", "past warranty", "out of warranty", "no receipt", "lost receipt",
]

UNSUPPORTED_MOD_KEYWORDS = [
    "custom firmware", "mqtt", "third-party pod", "nespresso pod", "keurig pod",
    "vinegar", "bluetooth mod", "hacked firmware", "smart plug voltage",
]

REPLACEMENT_KEYWORDS = [
    "replace", "replacement", "new machine", "new unit", "swap", "refund",
    "send me a new", "free unit",
]


def _extract_age_months(text: str) -> Optional[float]:
    for num_str, unit in AGE_RE.findall(text):
        val = float(num_str)
        if unit.lower().startswith("y"):
            val *= 12.0
        return val
    return None


def run_triage_agent(state: SupportState, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Classify the incoming support request and prepare targeted retrieval queries."""
    query = state.get("user_query", "").strip()
    lower = query.lower()

    error_codes = sorted({m.upper() for m in ERROR_CODE_RE.findall(query)})
    is_safety = any(k in lower for k in SAFETY_KEYWORDS)
    mentions_commercial = any(k in lower for k in COMMERCIAL_KEYWORDS)

    age_months = _extract_age_months(query)
    mentions_oow = (age_months is not None and age_months > 12.0) or any(k in lower for k in STATIC_OOW_KEYWORDS)

    mentions_mod = any(k in lower for k in UNSUPPORTED_MOD_KEYWORDS)

    # Guard against negated replacement statements like "I do NOT want a replacement"
    has_replacement_word = any(k in lower for k in REPLACEMENT_KEYWORDS)
    is_negated_replacement = bool(NEGATED_REPLACEMENT_RE.search(query))
    wants_replacement = has_replacement_word and not is_negated_replacement

    e05_persistent = ("E05" in error_codes) and bool(E05_PERSIST_RE.search(query))

    known_codes = {"E01", "E02", "E03", "E04", "E05", "E06"}
    unknown_codes = [c for c in error_codes if c not in known_codes]

    if is_safety:
        category = "safety_hazard"
        severity = "critical"
        request_type = "safety_hazard"
    elif unknown_codes:
        category = "undocumented_fault"
        severity = "high"
        request_type = "out_of_scope"
    elif "E05" in error_codes or "boiler" in lower or "sensor" in lower:
        category = "hardware_fault"
        severity = "high"
        request_type = "replacement_request" if wants_replacement else "troubleshooting"
    elif "E02" in error_codes or "descal" in lower or "steam" in lower or "clog" in lower or "leak" in lower or "pump" in lower:
        category = "maintenance_descaling"
        severity = "medium"
        request_type = "replacement_request" if wants_replacement else "troubleshooting"
    elif "E04" in error_codes or "wi-fi" in lower or "wifi" in lower or "app" in lower or "pairing" in lower:
        category = "connectivity"
        severity = "low"
        request_type = "replacement_request" if wants_replacement else "troubleshooting"
    elif wants_replacement or "warranty" in lower or "bulletin" in lower:
        category = "warranty_replacement"
        severity = "medium"
        request_type = "replacement_request" if wants_replacement else "policy_inquiry"
    else:
        category = "general_troubleshooting"
        severity = "low"
        request_type = "troubleshooting"

    # Optional live LLM enrichment for Triage classification
    warnings = list(state.get("llm_warnings", []))
    provider = state.get("llm_provider", "offline")
    if provider != "offline":
        sys_prompt = (
            "You are a Triage Agent for product support. Return ONLY valid JSON with keys: "
            "category, severity (low/medium/high/critical), is_safety_hazard (bool), wants_replacement (bool)."
        )
        llm_res = call_llm(
            sys_prompt,
            f"Customer query: {query}",
            provider=provider,
            api_key=api_key,
            model=state.get("llm_model"),
            base_url=state.get("ollama_base_url"),
        )
        if llm_res.error:
            warnings.append(f"[Triage Agent] {llm_res.error}")
        elif llm_res.text:
            try:
                cleaned = re.sub(r"^```(?:json)?|```$", "", llm_res.text.strip(), flags=re.MULTILINE).strip()
                parsed = json.loads(cleaned)
                if isinstance(parsed.get("is_safety_hazard"), bool) and parsed["is_safety_hazard"]:
                    is_safety = True
                    category = "safety_hazard"
                    severity = "critical"
                    request_type = "safety_hazard"
                if isinstance(parsed.get("wants_replacement"), bool) and not is_negated_replacement:
                    wants_replacement = parsed["wants_replacement"]
            except Exception:
                warnings.append("[Triage Agent] Could not parse LLM JSON triage; used deterministic rules.")

    retrieval_queries: List[str] = [query]
    if "E02" in error_codes or "descal" in lower:
        retrieval_queries.append("Resolving Error E02 Descaling Procedure citric descaler")
    if "steam" in lower:
        retrieval_queries.append("Weak Steam Pressure Clogged Steam Wand nozzle tip")
    if "leak" in lower:
        retrieval_queries.append("portafilter leaking gasket cold brew grind")
    if "pump" in lower or "rattling" in lower:
        retrieval_queries.append("pump priming air trapped water tank")
    if "E05" in error_codes or "boiler" in lower:
        retrieval_queries.append("Boiler Sensor Fault Error E05 escalation")

    summary = (
        f"Classified as **{category}** (severity: **{severity}**, request_type: **{request_type}**). "
        f"Error codes: {error_codes or ['None']}. "
        f"Flags -> safety_hazard={is_safety}, e05_persistent={e05_persistent}, "
        f"commercial_use={mentions_commercial}, out_of_warranty={mentions_oow}"
        + (f" ({age_months:g} months)" if age_months is not None else "")
        + f", unsupported_mod={mentions_mod}, replacement_requested={wants_replacement}."
    )

    trace = list(state.get("agent_trace", []))
    trace.append({
        "agent": "Triage Agent",
        "status": "safety_short_circuit" if is_safety else "completed",
        "output": {
            "category": category,
            "severity": severity,
            "request_type": request_type,
            "error_codes": error_codes,
            "flags": {
                "is_safety_hazard": is_safety,
                "e05_persistent": e05_persistent,
                "mentions_commercial_use": mentions_commercial,
                "mentions_out_of_warranty": mentions_oow,
                "detected_age_months": age_months,
                "mentions_unauthorized_mod": mentions_mod,
                "wants_replacement": wants_replacement,
            },
            "summary": summary,
        },
    })

    return {
        "triage_category": category,
        "triage_severity": severity,
        "error_codes": error_codes,
        "request_type": request_type,
        "is_safety_hazard": is_safety,
        "e05_persistent": e05_persistent,
        "mentions_commercial_use": mentions_commercial,
        "mentions_out_of_warranty": mentions_oow,
        "detected_age_months": age_months,
        "mentions_unauthorized_mod": mentions_mod,
        "triage_summary": summary,
        "retrieval_queries": retrieval_queries,
        "revision_count": 0,
        "llm_warnings": warnings,
        "agent_trace": trace,
    }
