"""LLM client — one of gemini, openrouter, groq, mock.

All three production providers are OpenAI-compatible (the Gemini API
recently added an OpenAI-compatible endpoint at /v1beta/openai/), so
the actual transport is one `openai.OpenAI` client. This keeps the
codebase small while supporting the three free tiers the user might
choose.

The "mock" provider is used when no API key is configured — it returns
canned responses so the rest of the stack (UI, audit log, rate limiter)
can be developed and tested without a real LLM in the loop.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from loguru import logger

from src.core.config import settings


@dataclass
class LLMResponse:
    """Result of an LLM call — text + any tool calls the LLM made."""

    text: str
    tool_calls: list[dict[str, Any]]  # [{"name": ..., "args": {...}}, ...]
    raw: dict[str, Any]  # provider-specific raw response (for audit)


class LLMUnavailable(RuntimeError):
    """Raised when the LLM provider is unreachable or returns a non-recoverable error."""


# ─────────────────────────────────────────────────────────────────────────────
# Provider-specific endpoints + request bodies
# ─────────────────────────────────────────────────────────────────────────────


def _provider_config() -> tuple[str, str, dict[str, str]]:
    """Return (base_url, model, extra_headers) for the configured provider."""
    p = settings.CHATBOT_PROVIDER
    if p == "gemini":
        # Google AI Studio's OpenAI-compatible endpoint (free tier).
        return (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            settings.CHATBOT_MODEL or "gemini-2.0-flash",
            {},
        )
    if p == "openrouter":
        return (
            "https://openrouter.ai/api/v1",
            settings.CHATBOT_MODEL or "meta-llama/llama-3.3-70b-instruct:free",
            {"HTTP-Referer": "https://unbreakable-eye.local", "X-Title": "Unbreakable Eye"},
        )
    if p == "groq":
        return (
            "https://api.groq.com/openai/v1",
            settings.CHATBOT_MODEL or "llama-3.3-70b-versatile",
            {},
        )
    raise LLMUnavailable(f"Unknown provider: {p!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


def is_configured() -> bool:
    """True if the chatbot has an API key it can use right now."""
    if not settings.CHATBOT_ENABLED:
        return False
    if settings.CHATBOT_PROVIDER == "mock":
        return True
    return bool(settings.CHATBOT_API_KEY.strip())


def chat(
    messages: list[dict[str, str]],
    tools: list[dict[str, Any]] | None = None,
    *,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout: float = 30.0,
) -> LLMResponse:
    """
    Send `messages` to the configured LLM. If `tools` is given, the LLM may
    return one or more tool calls instead of (or in addition to) a text
    reply. The caller is responsible for executing the tools and feeding
    results back in a second `chat()` call.
    """
    if settings.CHATBOT_PROVIDER == "mock":
        return _mock_response(messages, tools)

    if not settings.CHATBOT_API_KEY:
        raise LLMUnavailable(
            "CHATBOT_API_KEY is empty — set it in the chat settings UI, "
            "or switch CHATBOT_PROVIDER=mock for local development"
        )

    base_url, model, extra_headers = _provider_config()

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        # OpenAI-compatible tool format — all three providers support it.
        body["tools"] = tools
        body["tool_choice"] = "auto"

    req = urllib.request.Request(
        url=f"{base_url}chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.CHATBOT_API_KEY}",
            **extra_headers,
        },
        method="POST",
    )

    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body_text = e.read().decode("utf-8", errors="replace")[:500]
        logger.warning(f"chatbot: HTTP {e.code} from LLM: {body_text}")
        raise LLMUnavailable(f"LLM returned HTTP {e.code}: {body_text}") from e
    except urllib.error.URLError as e:
        raise LLMUnavailable(f"LLM unreachable: {e}") from e
    except (TimeoutError, OSError) as e:
        raise LLMUnavailable(f"LLM timeout: {e}") from e

    elapsed_ms = int((time.time() - started) * 1000)
    logger.debug(f"chatbot: LLM responded in {elapsed_ms}ms")

    try:
        choice = raw["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMUnavailable(f"Malformed LLM response: {e}: {raw!r}") from e

    text = msg.get("content") or ""
    raw_tool_calls = msg.get("tool_calls") or []
    tool_calls: list[dict[str, Any]] = []
    for tc in raw_tool_calls:
        # OpenAI format: function.name + function.arguments (JSON string)
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append({"name": fn.get("name", ""), "args": args, "id": tc.get("id", "")})

    return LLMResponse(text=text, tool_calls=tool_calls, raw=raw)


# ─────────────────────────────────────────────────────────────────────────────
# Mock provider — deterministic, no network, for local dev
# ─────────────────────────────────────────────────────────────────────────────

_MOCK_RESPONSES = {
    "live": "Mock provider: I can't see live data without a real LLM, but the dashboard's \"In Store Now\" KPI shows it in real time.",
    "today": "Mock provider: today's footfall comes from the analytics_hourly table. With a real key I'd query it for you.",
    "loyalty": "Mock provider: I'd compute retention from customers.total_visits. Try the loyalty KPI on the dashboard.",
}


def _mock_response(messages: list[dict[str, str]], tools: list | None) -> LLMResponse:
    """Return a canned response.

    Behaviour:
      - If the LAST message is a tool result, summarise it (mimics the
        second LLM turn after a tool call). Without this the mock would
        re-request the same tool forever and the engine would exhaust
        MAX_TOOL_TURNS.
      - Otherwise, if tools are available and the question matches a
        known metric, request that tool (exercises the tool path).
      - Otherwise return a canned text answer.
    """
    last = messages[-1] if messages else {}
    last_role = last.get("role", "")

    # ── Turn 2+: a tool result is waiting — summarise it ──
    if last_role == "tool":
        try:
            result = json.loads(last.get("content") or "{}")
        except json.JSONDecodeError:
            result = {}

        # Format the most useful fields per metric
        if "unique_tracked_now" in result:
            return LLMResponse(
                text=(
                    f"Right now there are {result.get('unique_tracked_now', 0)} people "
                    f"in the shop ({result.get('identified_now', 0)} identified, "
                    f"{result.get('unknown_now', 0)} pending). "
                    f"{result.get('distinct_customers_today', 0)} distinct customers today so far."
                ),
                tool_calls=[],
                raw={"mock": True},
            )
        if "buckets" in result and isinstance(result["buckets"], list):
            total = sum(b.get("visitors", 0) for b in result["buckets"])
            return LLMResponse(
                text=f"Mock summary: {total} visitors across {len(result['buckets'])} hourly buckets.",
                tool_calls=[],
                raw={"mock": True},
            )
        if "retention_rate" in result:
            return LLMResponse(
                text=(
                    f"Mock summary: {result.get('unique_customers', 0)} unique customers, "
                    f"{result.get('return_visitors', 0)} returned "
                    f"({result.get('retention_rate', 0):.0%} retention)."
                ),
                tool_calls=[],
                raw={"mock": True},
            )
        if "error" in result:
            return LLMResponse(
                text=f"Mock summary: the tool returned an error — {result['error']}",
                tool_calls=[],
                raw={"mock": True},
            )
        return LLMResponse(
            text="Mock summary: tool result received (see dashboard for details).",
            tool_calls=[],
            raw={"mock": True},
        )

    # ── Turn 1: look at the user's question ──
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = (m.get("content") or "").lower()
            break

    # If we got tools and the question looks like "live state" or "today's
    # footfall", exercise the tool path so devs can see the engine end-to-end.
    if tools and any(t.get("function", {}).get("name") == "get_metric" for t in tools):
        if "now" in last_user or "in store" in last_user or "live" in last_user:
            return LLMResponse(
                text="",
                tool_calls=[
                    {"name": "get_metric", "args": {"metric": "live_state"}, "id": "mock-1"}
                ],
                raw={"mock": True},
            )
        if "today" in last_user or "footfall" in last_user:
            return LLMResponse(
                text="",
                tool_calls=[
                    {"name": "get_metric", "args": {"metric": "today_footfall"}, "id": "mock-1"}
                ],
                raw={"mock": True},
            )
        if "loyal" in last_user or "retention" in last_user or "return" in last_user:
            return LLMResponse(
                text="",
                tool_calls=[{"name": "get_metric", "args": {"metric": "loyalty"}, "id": "mock-1"}],
                raw={"mock": True},
            )

    if "loyalty" in last_user or "return" in last_user:
        reply = _MOCK_RESPONSES["loyalty"]
    elif "now" in last_user or "live" in last_user:
        reply = _MOCK_RESPONSES["live"]
    elif "today" in last_user or "footfall" in last_user:
        reply = _MOCK_RESPONSES["today"]
    else:
        reply = (
            "Mock provider: no API key configured. Set CHATBOT_API_KEY in the "
            "settings page (or .env) and switch CHATBOT_PROVIDER=gemini, openrouter, "
            "or groq. Free tier keys are available from each provider's website."
        )
    return LLMResponse(text=reply, tool_calls=[], raw={"mock": True})
