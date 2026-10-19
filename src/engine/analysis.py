"""Analytics read-model over PostgreSQL (psycopg2).

Thin wrappers used by tests / scripts. Production dashboard queries live
in src/core/database.py — these helpers mirror that logic with correct
psycopg2 (%s + cursor) syntax.
"""

from __future__ import annotations

import time

from src.core.database import read_connection


def get_dwell_times(cam_id: int, since: float) -> list[dict]:
    """Return average dwell time per zone for a camera since timestamp."""
    with read_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT zone_id, AVG(dwell_seconds) as avg_dwell,
                       COUNT(DISTINCT customer_id) as unique_visitors
                FROM zone_events
                WHERE camera_id = %s AND timestamp > %s
                GROUP BY zone_id
                """,
                (cam_id, since),
            )
            return [dict(r) for r in cur.fetchall()]


def get_repeat_visitors(cam_id: int, days: int = 7) -> list[dict]:
    """Customers seen more than once in the last N days."""
    cutoff = time.time() - days * 86400
    with read_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT customer_id, COUNT(*) as visit_count
                FROM zone_events
                WHERE camera_id = %s AND timestamp > %s
                GROUP BY customer_id
                HAVING COUNT(*) > 1
                """,
                (cam_id, cutoff),
            )
            return [dict(r) for r in cur.fetchall()]


def get_peak_hours(cam_id: int) -> list[dict]:
    """Hourly visitor counts to find busy periods."""
    with read_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT EXTRACT(HOUR FROM to_timestamp(timestamp))::int as hour,
                       COUNT(*) as visitor_count
                FROM zone_events
                WHERE camera_id = %s
                GROUP BY hour
                ORDER BY hour
                """,
                (cam_id,),
            )
            return [dict(r) for r in cur.fetchall()]


__all__ = ["get_dwell_times", "get_repeat_visitors", "get_peak_hours"]