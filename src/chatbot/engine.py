"""Chatbot engine — the main loop.

Pipeline per user turn:

  1. Append the user's message to the conversation history.
  2. Send the history to the LLM (along with tool definitions).
  3. If the LLM returns a tool call, execute it and feed the result back
     to the LLM. Loop up to MAX_TOOL_TURNS to handle chained calls.
  4. If the LLM returns text, that's the reply — return it.

Every turn is appended to the audit log (chatbot_audit table) along
with the user_id, the tool calls made, the SQL generated (if any), and
a small summary of the result.

Rate limiting: each user has CHATBOT_DAILY_LIMIT turns per day. Tracked
in-memory (good enough for a single-process shopkeeper use case; can
be moved to Redis if multi-instance is needed later).
"""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from datetime import date
from typing import Any

from loguru import logger

from src.chatbot import llm_client, sql_safety
from src.chatbot.prompts import SYSTEM_PROMPT
from src.chatbot.tools import TOOL_REGISTRY, TOOL_SCHEMAS
from src.core.config import settings
from src.core.database import get_connection

MAX_TOOL_TURNS = 4  # one tool call usually; 4 covers chain-of-thought style "ask + summarise"

# ── Rate limiter (in-memory, per-day) ─────────────────────────────────────

_usage: dict[tuple[int, str], int] = defaultdict(int)


def _check_rate_limit(user_id: int) -> bool:
    """Returns True if the user is under their daily limit, False otherwise."""
    today = date.today().isoformat()
    key = (user_id, today)
    return _usage[key] < settings.CHATBOT_DAILY_LIMIT


def _record_use(user_id: int) -> None:
    today = date.today().isoformat()
    _usage[(user_id, today)] += 1


# ── Audit log ─────────────────────────────────────────────────────────────

_AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS chatbot_audit (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT NOT NULL,
    turn_id     TEXT NOT NULL,
    role        TEXT NOT NULL,           -- 'user' | 'assistant' | 'tool'
    content     TEXT,
    tool_name   TEXT,
    tool_args   JSONB,
    sql_text    TEXT,
    result_rows INTEGER,
    latency_ms  INTEGER,
    error       TEXT,
    created_at  DOUBLE PRECISION NOT NULL
)
"""


def _ensure_audit_table() -> None:
    """Lazy init: create the audit table the first time the engine is called."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_AUDIT_DDL)
        conn.commit()


def _audit(
    user_id: int,
    turn_id: str,
    role: str,
    *,
    content: str | None = None,
    tool_name: str | None = None,
    tool_args: Any = None,
    sql_text: str | None = None,
    result_rows: int | None = None,
    latency_ms: int | None = None,
    error: str | None = None,
) -> None:
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO chatbot_audit
                         (user_id, turn_id, role, content, tool_name, tool_args,
                          sql_text, result_rows, latency_ms, error, created_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (
                        user_id,
                        turn_id,
                        role,
                        content,
                        tool_name,
                        json.dumps(tool_args) if tool_args is not None else None,
                        sql_text,
                        result_rows,
                        latency_ms,
                        error,
                        time.time(),
                    ),
                )
            conn.commit()
    except Exception as e:  # audit must never crash the bot
        logger.warning(f"chatbot audit insert failed: {e}")


# ── Tool dispatch ────────────────────────────────────────────────────────


def _run_get_metric(user_id: int, args: dict) -> dict:
    metric = args.get("metric", "")
    if metric not in TOOL_REGISTRY:
        return {"error": f"unknown metric: {metric!r}", "available": list(TOOL_REGISTRY.keys())}
    try:
        return TOOL_REGISTRY[metric](user_id, args)
    except Exception as e:
        logger.warning(f"get_metric {metric} failed: {e}")
        return {"error": f"metric failed: {e}"}


def _run_query_analytics(user_id: int, args: dict) -> dict:
    intent = args.get("intent")
    if not isinstance(intent, dict):
        return {"error": "intent must be a JSON object"}
    try:
        sql, params = sql_safety.build_select(
            intent,
            user_id=user_id,
            max_rows=settings.CHATBOT_MAX_RESULT_ROWS,
            time_bound_days=settings.CHATBOT_QUERY_TIME_BOUND_DAYS,
        )
    except sql_safety.SQLSafetyError as e:
        return {"error": f"query rejected by safety: {e}"}

    started = time.time()
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    except Exception as e:
        logger.warning(f"chatbot SQL failed: {e}\n  sql={sql}\n  params={params}")
        # Stash the failing SQL on the audit log via an out-of-band call
        _audit(
            user_id,
            "n/a",
            "tool",
            tool_name="query_analytics",
            tool_args=intent,
            sql_text=sql,
            error=str(e),
        )
        return {"error": f"query execution failed: {e}"}

    elapsed_ms = int((time.time() - started) * 1000)
    # Cap the result we return to the LLM (avoids blowing the context).
    MAX_RETURN = 200
    truncated = len(rows) > MAX_RETURN
    sample = [dict(r) for r in rows[:MAX_RETURN]]
    # All times come back as floats (epoch seconds) — round them so the LLM
    # doesn't see noisy decimals.
    for r in sample:
        for k, v in list(r.items()):
            if isinstance(v, float):
                r[k] = round(v, 2)
    _audit(
        user_id,
        "n/a",
        "tool",
        tool_name="query_analytics",
        tool_args=intent,
        sql_text=sql,
        result_rows=len(rows),
        latency_ms=elapsed_ms,
    )
    return {
        "row_count": len(rows),
        "truncated": truncated,
        "rows": sample,
    }


def _dispatch_tool(user_id: int, tool_call: dict) -> dict:
    name = tool_call.get("name", "")
    args = tool_call.get("args", {}) or {}
    if name == "get_metric":
        return _run_get_metric(user_id, args)
    if name == "query_analytics":
        return _run_query_analytics(user_id, args)
    return {"error": f"unknown tool: {name!r}"}


# ── Public entry point ───────────────────────────────────────────────────


def ask(user_id: int, question: str, *, history: list[dict] | None = None) -> dict:
    """
    Handle one user turn. Returns:
        {
          "answer":   str,           # the LLM's final reply
          "tool_log": [str, ...],    # names of tools called (for UI)
          "turn_id":  str,           # UUID for log correlation
          "usage":    {"today": int, "limit": int},
        }
    """
    if not llm_client.is_configured():
        return {
            "answer": (
                "The chatbot isn't configured yet. Open Settings and paste a "
                "free API key (Google AI Studio, OpenRouter, or Groq are all "
                "free). The key is encrypted and never shared."
            ),
            "tool_log": [],
            "turn_id": str(uuid.uuid4()),
            "usage": {
                "today": _usage.get((user_id, date.today().isoformat()), 0),
                "limit": settings.CHATBOT_DAILY_LIMIT,
            },
        }

    if not _check_rate_limit(user_id):
        return {
            "answer": f"You've hit your daily limit of {settings.CHATBOT_DAILY_LIMIT} questions. Try again tomorrow.",
            "tool_log": [],
            "turn_id": str(uuid.uuid4()),
            "usage": {"today": settings.CHATBOT_DAILY_LIMIT, "limit": settings.CHATBOT_DAILY_LIMIT},
        }

    _ensure_audit_table()
    _record_use(user_id)

    turn_id = str(uuid.uuid4())
    _audit(user_id, turn_id, "user", content=question)

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        # History is already-openai-message-format
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    tool_log: list[str] = []
    last_error: str | None = None

    for turn in range(MAX_TOOL_TURNS):
        try:
            response = llm_client.chat(messages, tools=TOOL_SCHEMAS)
        except llm_client.LLMUnavailable as e:
            last_error = str(e)
            logger.warning(f"chatbot LLM error: {e}")
            break

        if not response.tool_calls:
            # Final answer
            answer = response.text.strip() or "(no answer)"
            _audit(user_id, turn_id, "assistant", content=answer)
            return {
                "answer": answer,
                "tool_log": tool_log,
                "turn_id": turn_id,
                "usage": {
                    "today": _usage[(user_id, date.today().isoformat())],
                    "limit": settings.CHATBOT_DAILY_LIMIT,
                },
            }

        # Execute each tool call, then append tool results and loop.
        messages.append(
            {
                "role": "assistant",
                "content": response.text or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                    }
                    for tc in response.tool_calls
                ],
            }
        )

        for tc in response.tool_calls:
            name = tc["name"]
            args = tc["args"]
            tool_log.append(name)
            logger.debug(f"chatbot tool call: {name}({args})")
            result = _dispatch_tool(user_id, tc)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, default=str)[:8000],  # cap
                }
            )

    # Ran out of tool turns or hit an unrecoverable LLM error
    fallback = last_error or "I couldn't get an answer. Please try rephrasing."
    _audit(user_id, turn_id, "assistant", content=fallback, error=last_error)
    return {
        "answer": fallback,
        "tool_log": tool_log,
        "turn_id": turn_id,
        "usage": {
            "today": _usage[(user_id, date.today().isoformat())],
            "limit": settings.CHATBOT_DAILY_LIMIT,
        },
    }
