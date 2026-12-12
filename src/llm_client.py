"""Optional LLM client adapter supporting Gemini, OpenAI, Ollama (local), or Offline Grounded Demo mode.

Credentials are read strictly from environment variables (GEMINI_API_KEY / OPENAI_API_KEY / OLLAMA_BASE_URL)
or runtime UI input and are never stored in the repository. Failures are surfaced cleanly
instead of swallowed silently.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


@dataclass
class LLMResult:
    text: Optional[str]
    error: Optional[str] = None
    used_fallback: bool = False


def check_ollama_connection(base_url: Optional[str] = None, timeout: float = 2.5) -> Tuple[bool, List[str], str]:
    """Probe local/remote Ollama server via /api/tags and return (reachable, models, status_message)."""
    url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).strip().rstrip("/")
    if not url:
        url = DEFAULT_OLLAMA_BASE_URL
    endpoint = f"{url}/api/tags"
    try:
        req = urllib.request.Request(endpoint, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        if models:
            return True, models, f"Connected to {url} ({len(models)} model(s) installed)"
        return True, [], f"Connected to {url} (no models pulled yet — run `ollama pull {DEFAULT_OLLAMA_MODEL}`)"
    except urllib.error.URLError as exc:
        return False, [], f"Ollama unreachable at {url} ({exc.reason})"
    except Exception as exc:
        return False, [], f"Ollama check failed ({type(exc).__name__}: {exc})"


def call_llm(
    system_prompt: str,
    user_prompt: str,
    provider: str = "offline",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMResult:
    """Call the configured LLM provider, returning structured text or an explicit fallback error."""
    provider = (provider or "offline").lower().strip()
    if provider == "offline":
        return LLMResult(text=None, error=None, used_fallback=False)

    if provider == "gemini":
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            msg = "Gemini mode selected but GEMINI_API_KEY is missing; fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)
        try:
            from google import genai
            client = genai.Client(api_key=key)
            model_name = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()
            resp = client.models.generate_content(
                model=model_name,
                contents=f"{system_prompt}\n\n{user_prompt}",
            )
            text = resp.text.strip() if getattr(resp, "text", None) else None
            if not text:
                return LLMResult(text=None, error="Gemini returned an empty response; fell back to Offline Grounded mode.", used_fallback=True)
            return LLMResult(text=text, error=None, used_fallback=False)
        except Exception as exc:
            msg = f"Gemini API error ({type(exc).__name__}: {exc}); fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)

    if provider == "openai":
        key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not key:
            msg = "OpenAI mode selected but OPENAI_API_KEY is missing; fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key)
            model_name = (model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = resp.choices[0].message.content.strip() if resp.choices else None
            if not text:
                return LLMResult(text=None, error="OpenAI returned an empty response; fell back to Offline Grounded mode.", used_fallback=True)
            return LLMResult(text=text, error=None, used_fallback=False)
        except Exception as exc:
            msg = f"OpenAI API error ({type(exc).__name__}: {exc}); fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)

    if provider == "ollama":
        url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).strip().rstrip("/") or DEFAULT_OLLAMA_BASE_URL
        model_name = (model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)).strip() or DEFAULT_OLLAMA_MODEL
        endpoint = f"{url}/api/chat"
        payload = json.dumps({
            "model": model_name,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data.get("message") or {}).get("content", "").strip()
            if not text:
                return LLMResult(text=None, error=f"Ollama ({model_name}) returned an empty response; fell back to Offline Grounded mode.", used_fallback=True)
            return LLMResult(text=text, error=None, used_fallback=False)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:200]
            msg = f"Ollama HTTP {exc.code} for model '{model_name}' at {url}: {body or exc.reason}; fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)
        except Exception as exc:
            msg = f"Ollama connection error at {url} ({type(exc).__name__}: {exc}); fell back to Offline Grounded mode."
            logger.warning(msg)
            return LLMResult(text=None, error=msg, used_fallback=True)

    return LLMResult(text=None, error=f"Unknown provider '{provider}'; fell back to Offline Grounded mode.", used_fallback=True)
