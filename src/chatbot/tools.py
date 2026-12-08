"""Pre-built metric tools — the fast path for the 80% of common questions.

Each tool is a function that takes a user_id and a dict of named
parameters, runs a small, hand-written query (no LLM involvement), and
returns a result suitable to be summarised by the LLM.

The tools are also registered with the LLM via OpenAI-compatible tool
schemas (see TOOL_SCHEMAS below) so the model can pick the right one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.core.database import (
    get_connection,
    get_footfall,
    get_live_state,
    get_loyalty_metrics,
    get_peak_hours,
    get_repeat_visitors,
    get_vip_customers,
    get_zone_stats,
)

# ── Tool implementations ──────────────────────────────────────────────────


def _live_state(user_id: int, params: dict) -> dict:
    with get_connection() as conn:
        return get_live_state(conn, user_id)


def _today_footfall(user_id: int, params: dict) -> dict:
    """Today's hourly footfall for the user's primary camera."""
    days = 1
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"buckets": []}
            cam_id = row["id"]
        buckets = get_footfall(conn, cam_id, "hour", days)
    return {
        "buckets": [
            {"hour_bucket": b["hour_bucket"], "visitors": b["unique_visitors"]} for b in buckets
        ]
    }


def _weekly_footfall(user_id: int, params: dict) -> dict:
    days = int(params.get("days", 7))
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"buckets": []}
            cam_id = row["id"]
        buckets = get_footfall(conn, cam_id, "hour", days)
    return {
        "buckets": [
            {"hour_bucket": b["hour_bucket"], "visitors": b["unique_visitors"]} for b in buckets
        ]
    }


def _peak_hours(user_id: int, params: dict) -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"cells": []}
            cam_id = row["id"]
        cells = get_peak_hours(conn, cam_id)
    return {
        "cells": [
            {"dow": int(c["dow"]), "hour": int(c["hour"]), "total": c["total"]} for c in cells
        ]
    }


def _repeat_visitors(user_id: int, params: dict) -> dict:
    days = int(params.get("days", 30))
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"new_visitors": 0, "return_visitors": 0}
            cam_id = row["id"]
        return get_repeat_visitors(conn, cam_id, days)


def _loyalty(user_id: int, params: dict) -> dict:
    days = int(params.get("days", 30))
    with get_connection() as conn:
        return get_loyalty_metrics(conn, user_id, days=days)


def _top_customers(user_id: int, params: dict) -> dict:
    limit = int(params.get("limit", 5))
    days = int(params.get("days", 90))
    with get_connection() as conn:
        vips = get_vip_customers(conn, user_id, limit=limit, days=days)
    return {
        "customers": [
            {
                "customer_id": v["customer_id"],
                "total_visits": v["total_visits"],
                "last_seen": v["last_seen"],
            }
            for v in vips
        ]
    }


def _dwell_distribution(user_id: int, params: dict) -> dict:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            return {"buckets": {}}
        cam_id = row["id"]
        cur.execute(
            """SELECT ze.dwell_seconds FROM zone_events ze
                   JOIN zones z ON z.id = ze.zone_id
                   WHERE z.camera_id = %s AND ze.event_type = 'exit'
                     AND ze.dwell_seconds > 0""",
            (cam_id,),
        )
        rows = cur.fetchall()
    buckets = {"0-10s": 0, "10-30s": 0, "30-60s": 0, "1-3min": 0, "3-10min": 0, "10min+": 0}
    for r in rows:
        d = float(r["dwell_seconds"])
        if d < 10:
            buckets["0-10s"] += 1
        elif d < 30:
            buckets["10-30s"] += 1
        elif d < 60:
            buckets["30-60s"] += 1
        elif d < 180:
            buckets["1-3min"] += 1
        elif d < 600:
            buckets["3-10min"] += 1
        else:
            buckets["10min+"] += 1
    return {"buckets": buckets}


def _zone_stats(user_id: int, params: dict) -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM cameras WHERE user_id = %s ORDER BY id LIMIT 1",
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"zones": []}
            cam_id = row["id"]
        stats = get_zone_stats(conn, cam_id)
    return {
        "zones": [
            {
                "name": z["name"],
                "entries": int(z.get("entries") or 0),
                "exits": int(z.get("exits") or 0),
                "avg_dwell": float(z.get("avg_dwell") or 0),
                "unique_visitors": int(z.get("unique_visitors") or 0),
            }
            for z in stats
        ]
    }


# ── Registry ─────────────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, Callable[[int, dict], dict]] = {
    "live_state": _live_state,
    "today_footfall": _today_footfall,
    "weekly_footfall": _weekly_footfall,
    "peak_hours_heatmap": _peak_hours,
    "repeat_visitors": _repeat_visitors,
    "loyalty": _loyalty,
    "top_customers": _top_customers,
    "dwell_distribution": _dwell_distribution,
    "zone_stats": _zone_stats,
}


# ── LLM-facing tool schemas (OpenAI-compatible) ──────────────────────────

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_metric",
            "description": (
                "Run a pre-built analytics metric for the calling user. "
                "Use this for the common 80% of questions; it's fast and "
                "deterministic. For ad-hoc questions, use query_analytics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": list(TOOL_REGISTRY.keys()),
                        "description": (
                            "One of: live_state, today_footfall, weekly_footfall, "
                            "peak_hours_heatmap, repeat_visitors, loyalty, "
                            "top_customers, dwell_distribution, zone_stats."
                        ),
                    },
                    "limit": {"type": "integer", "description": "Only for top_customers (1-50)."},
                    "days": {"type": "integer", "description": "Lookback window in days (1-365)."},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_analytics",
            "description": (
                "Run an ad-hoc SQL-like query against the analytics tables. "
                "Pass a structured 'intent' describing what to read. The "
                "system builds the actual SQL with user-scoping and time "
                "bounds; you only describe intent."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "intent": {
                        "type": "object",
                        "description": "Query intent (see system prompt for schema).",
                    },
                },
                "required": ["intent"],
            },
        },
    },
]
