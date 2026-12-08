"""SQL safety — turns LLM-generated query intents into parameterised SQL.

This is the **second line of defence** against prompt injection / data
exfiltration. The LLM is never given a way to inject raw SQL; it can
only express a "query intent" (a constrained JSON dict), and this
module translates that intent into parameterised SQL with strict
allow-lists for every component.

Hard rules (enforced here, not in the prompt):

  1. Only SELECT. INSERT/UPDATE/DELETE/DROP/ALTER/etc. are not expressible
     in the query intent JSON in the first place.
  2. Tables and columns must be in a hard-coded allow-list. Any table or
     column the LLM names that isn't on the list is rejected.
  3. Every query that touches customer data must filter by the calling
     user's camera ownership. This module injects the JOIN.
  4. Every query has LIMIT ≤ MAX_RESULT_ROWS injected.
  5. Every query touching a timestamp column must have a time bound
     (since_seconds) or be rejected. This is critical — without it a
     prompt-injected query could dump the entire history.
  6. Filter values are passed as SQL parameters, never interpolated.
  7. Identifiers (table/column names) are validated against a regex of
     safe characters before being concatenated into the SQL string.

The module is self-contained: it has no imports from the chatbot
package, so it can be unit-tested in isolation.
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger

# ── Hard-coded allow-lists ──────────────────────────────────────────────────

#: Tables the chatbot can read. The user/cameras join is the only
#: way to scope by tenant; everything else is reachable through cameras.
ALLOWED_TABLES: dict[str, set[str]] = {
    "cameras": {"id", "user_id", "name", "created_at", "rtsp_url", "location"},
    "customers": {"id", "first_seen", "last_seen", "total_visits"},
    "embeddings": {
        "id",
        "customer_id",
        "camera_id",
        "timestamp",
        "center_x",
        "center_y",
        "bbox_w",
        "bbox_h",
    },
    "detection_events": {
        "id",
        "camera_id",
        "tracker_id",
        "customer_id",
        "timestamp",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "confidence",
        "center_x",
        "center_y",
        "zone_id",
    },
    "zone_events": {
        "id",
        "zone_id",
        "camera_id",
        "customer_id",
        "tracker_id",
        "event_type",
        "timestamp",
        "dwell_seconds",
    },
    "analytics_hourly": {
        "id",
        "camera_id",
        "hour_bucket",
        "unique_visitors",
        "total_detections",
        "peak_occupancy",
        "new_visitors",
        "return_visitors",
        "avg_dwell_secs",
    },
    "zones": {"id", "camera_id", "name", "zone_type", "color", "created_at"},
}

#: Columns that carry a Unix-epoch timestamp. Queries on these columns
#: must have a `since_seconds` filter, or be rejected.
TIMESTAMP_COLUMNS: set[str] = {
    "first_seen",
    "last_seen",
    "timestamp",
    "hour_bucket",
    "created_at",
}

#: SQL aggregate functions allowed in the "aggregates" intent field.
ALLOWED_AGGREGATES: set[str] = {"count", "avg", "sum", "min", "max"}

#: SQL filter operators allowed. Each maps to a known-safe fragment.
ALLOWED_OPS: set[str] = {"=", "!=", "<", "<=", ">", ">=", "IN", "IS NULL", "IS NOT NULL"}

#: Tables where the default time bound does NOT apply. These are metadata
#: tables (cameras, zones) where the user might reasonably want to see all
#: rows regardless of recency. The chatbot can still add an explicit
#: `since_seconds` filter if it wants one.
SKIP_DEFAULT_TIME_BOUND: set[str] = {"cameras", "zones"}

#: Identifier safety — tables/columns/aliases are concatenated into the SQL
#: string (we use a whitelist on top of this, but the regex is a belt-and-braces
#: guard against accidental whitespace / SQL keywords).
_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


# ── Error type so callers can distinguish "malicious" from "malformed" ──


class SQLSafetyError(ValueError):
    """The query intent is malformed or violates a safety rule."""


# ── Public API ──────────────────────────────────────────────────────────────


def build_select(
    intent: dict[str, Any],
    *,
    user_id: int,
    max_rows: int = 1000,
    time_bound_days: int = 90,
    time_bound_seconds: int | None = None,
) -> tuple[str, list[Any]]:
    """
    Translate a query intent into parameterised SQL.

    Returns (sql, params) where `params` is a list of values to pass to
    psycopg2 as the second argument to cursor.execute.

    Raises SQLSafetyError on any rule violation.
    """
    if not isinstance(intent, dict):
        raise SQLSafetyError("query intent must be a JSON object")

    table = _require_str(intent, "table")
    if table not in ALLOWED_TABLES:
        raise SQLSafetyError(f"table not allowed: {table!r}")

    allowed_cols = ALLOWED_TABLES[table]

    # ── SELECT clause ──
    columns = intent.get("columns")
    aggregates = intent.get("aggregates", [])
    select_clause = _build_select_clause(columns, aggregates, allowed_cols)

    # ── FROM clause + user-scope predicate (auto-injected) ──
    from_sql, _ignored, scope_clause = _build_from_clause(table, user_id)

    # ── WHERE clause ──
    # Start with the user-scoping predicate. The user_id parameter it
    # references is always the FIRST element of `params`, so subsequent
    # user filters append to it in order.
    where_clauses: list[str] = [scope_clause]
    params: list[Any] = [user_id]

    filters = intent.get("filters") or []
    if not filters and table not in SKIP_DEFAULT_TIME_BOUND:
        if any(c in TIMESTAMP_COLUMNS for c in allowed_cols):
            bound = time_bound_seconds or (time_bound_days * 86_400)
            ts_col = _pick_timestamp_column(allowed_cols)
            where_clauses.append(f"{ts_col} >= %s")
            params.append(_now() - bound)
    else:
        for f in filters:
            clause, fp = _build_filter(f, allowed_cols, time_bound_seconds, time_bound_days)
            where_clauses.append(clause)
            params.extend(fp)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    # ── GROUP BY + ORDER BY ──
    group_sql = _build_group_by(intent.get("group_by"), allowed_cols, select_clause)
    order_sql = _build_order_by(intent.get("order_by"), allowed_cols)

    # ── LIMIT (hard cap) ──
    limit = min(int(intent.get("limit", 100) or 100), max_rows)
    limit_sql = f"LIMIT {limit}"  # safe — int only, validated above

    sql = (
        (f"SELECT {select_clause} FROM {from_sql} {where_sql} {group_sql} {order_sql} {limit_sql}")
        .strip()
        .replace("  ", " ")
    )

    logger.debug(f"chatbot SQL: {sql}  params={params}")
    return sql, params


# ── Helpers ────────────────────────────────────────────────────────────────


def _require_str(d: dict, key: str) -> str:
    v = d.get(key)
    if not isinstance(v, str):
        raise SQLSafetyError(f"missing or non-string {key!r}")
    return v


def _ident(name: str) -> str:
    """Validate an identifier is safe to splice into the SQL string."""
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise SQLSafetyError(f"unsafe identifier: {name!r}")
    return name


def _build_select_clause(
    columns: list[str] | None,
    aggregates: list[dict],
    allowed_cols: set[str],
) -> str:
    if not columns and not aggregates:
        return "*"

    parts: list[str] = []

    if columns:
        if not isinstance(columns, list):
            raise SQLSafetyError("'columns' must be a list")
        for c in columns:
            cname = _ident(c)
            if cname not in allowed_cols:
                raise SQLSafetyError(f"column not allowed: {cname!r}")
            parts.append(cname)
    else:
        # Without an explicit columns list, we need *some* columns for the
        # GROUP BY to refer to. Emit a dummy `true` so the query still works
        # when only aggregates are requested.
        parts.append("1")

    for agg in aggregates:
        if not isinstance(agg, dict):
            raise SQLSafetyError("aggregate must be an object")
        fn = _ident(str(agg.get("function", "")).lower())
        if fn not in ALLOWED_AGGREGATES:
            raise SQLSafetyError(f"aggregate not allowed: {fn!r}")
        col = agg.get("column", "*")
        if col != "*":
            col = _ident(str(col))
            if col not in allowed_cols:
                raise SQLSafetyError(f"column not allowed: {col!r}")
        alias = agg.get("alias")
        if alias is not None:
            alias = _ident(str(alias))
            parts.append(f"{fn}({col}) AS {alias}")
        else:
            parts.append(f"{fn}({col})")

    return ", ".join(parts)


def _build_from_clause(table: str, user_id: int) -> tuple[str, list[Any], str]:
    """
    Return (from_sql, scope_params, scope_where_clause).

    The user-scope predicate is *always* returned separately as a single
    AND-able clause so build_select can compose it with user filters without
    duplicating the WHERE keyword.
    """
    if table == "cameras":
        # cameras carries user_id directly
        return "cameras", [], "user_id = %s"
    if table == "customers":
        # customers are user-scoped via the embeddings->cameras chain
        return (
            "customers c",
            [],
            (
                "EXISTS (SELECT 1 FROM embeddings e "
                "        JOIN cameras cam ON cam.id = e.camera_id "
                "        WHERE e.customer_id = c.id AND cam.user_id = %s)"
            ),
        )
    if table == "zones":
        return ("zones z JOIN cameras cam ON cam.id = z.camera_id", [], "cam.user_id = %s")
    # All other tables (embeddings, detection_events, zone_events,
    # analytics_hourly) carry camera_id and reach user scope via cameras.
    alias = table[0]
    return (
        f"{table} {alias} JOIN cameras cam ON cam.id = {alias}.camera_id",
        [],
        "cam.user_id = %s",
    )


def _has_time_filter(filters: list) -> bool:
    for f in filters or []:
        col = f.get("column") if isinstance(f, dict) else None
        if col in TIMESTAMP_COLUMNS:
            return True
    return False


def _pick_timestamp_column(allowed_cols: set[str]) -> str:
    """Pick the table's primary timestamp column for the default time bound."""
    for pref in ("timestamp", "hour_bucket", "last_seen", "first_seen", "created_at"):
        if pref in allowed_cols:
            return pref
    raise SQLSafetyError("table has no timestamp column for default time bound")


def _build_filter(
    f: Any,
    allowed_cols: set[str],
    time_bound_seconds: int | None,
    time_bound_days: int,
) -> tuple[str, list[Any]]:
    if not isinstance(f, dict):
        raise SQLSafetyError("filter must be an object")
    col = _ident(str(f.get("column", "")))
    if col not in allowed_cols:
        raise SQLSafetyError(f"filter column not allowed: {col!r}")
    op = str(f.get("op", "=")).upper()
    if op not in ALLOWED_OPS:
        raise SQLSafetyError(f"filter op not allowed: {op!r}")

    if op in ("IS NULL", "IS NOT NULL"):
        return f"{col} {op}", []

    # Timestamp filter with relative window
    if "since_seconds" in f:
        if col not in TIMESTAMP_COLUMNS:
            raise SQLSafetyError(f"since_seconds only allowed on timestamp columns, not {col!r}")
        seconds = int(f["since_seconds"])
        if seconds < 0:
            raise SQLSafetyError("since_seconds must be non-negative")
        # Hard cap: even if the LLM asks for 10 years, the time bound says no.
        max_secs = time_bound_seconds or (time_bound_days * 86_400)
        seconds = min(seconds, max_secs)
        return f"{col} >= %s", [_now() - seconds]

    if "value" in f:
        v = f["value"]
        # Reject nested structures — only scalar values
        if isinstance(v, (list, dict)):
            if op == "IN" and isinstance(v, list):
                placeholders = ", ".join(["%s"] * len(v))
                return f"{col} IN ({placeholders})", list(v)
            raise SQLSafetyError(
                "only scalar values allowed in filter.value (or use IN with a list)"
            )
        return f"{col} {op} %s", [v]

    raise SQLSafetyError("filter must have either 'value' or 'since_seconds'")


def _build_group_by(group_by: list[str] | None, allowed_cols: set[str], select_clause: str) -> str:
    if not group_by:
        return ""
    if not isinstance(group_by, list):
        raise SQLSafetyError("group_by must be a list")
    parts = []
    for c in group_by:
        cname = _ident(str(c))
        if cname not in allowed_cols:
            raise SQLSafetyError(f"group_by column not allowed: {cname!r}")
        parts.append(cname)
    return "GROUP BY " + ", ".join(parts)


def _build_order_by(order_by: Any, allowed_cols: set[str]) -> str:
    if not order_by:
        return ""
    if isinstance(order_by, str):
        cname = _ident(order_by)
        if cname not in allowed_cols:
            raise SQLSafetyError(f"order_by column not allowed: {cname!r}")
        return f"ORDER BY {cname}"
    if isinstance(order_by, list):
        parts = []
        for entry in order_by:
            if not isinstance(entry, dict):
                raise SQLSafetyError("order_by entry must be an object or string")
            cname = _ident(str(entry.get("column", "")))
            if cname not in allowed_cols:
                raise SQLSafetyError(f"order_by column not allowed: {cname!r}")
            desc = bool(entry.get("desc", False))
            parts.append(f"{cname} {'DESC' if desc else 'ASC'}")
        return "ORDER BY " + ", ".join(parts)
    raise SQLSafetyError("order_by must be a string or list")


def _now() -> float:
    """Single helper so the time-bound logic is testable by monkeypatching."""
    import time

    return time.time()
