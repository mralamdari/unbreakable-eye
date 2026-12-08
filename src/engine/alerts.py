"""
Alert generation for the pipeline.

Detects loitering, camera offline, and other events, then emits alerts
to the alert_queue for the Telegram bot to consume.
"""

import queue
import time

from loguru import logger


class AlertRateLimiter:
    """Rate-limits alerts to prevent spam — max 1 alert per key per cooldown."""

    def __init__(self, cooldown_seconds=300, max_keys: int = 10000):
        self.cooldown = cooldown_seconds
        self.max_keys = max_keys
        self._last_alerts: dict[tuple, float] = {}  # (type, cam_id[, tracker]) -> timestamp

    def should_alert(self, alert_type, cam_id, tracker_id=None):
        key = (alert_type, cam_id) if tracker_id is None else (alert_type, cam_id, tracker_id)
        now = time.time()
        # Opportunistic prune to bound memory (1% sample to keep hot path cheap)
        if len(self._last_alerts) > self.max_keys:
            cutoff = now - self.cooldown
            self._last_alerts = {k: v for k, v in self._last_alerts.items() if v > cutoff}
        last = self._last_alerts.get(key, 0)
        if now - last >= self.cooldown:
            self._last_alerts[key] = now
            return True
        logger.debug(f"Alert rate-limited: {alert_type} for camera {cam_id}")
        return False


def _emit(alert_queue, alert_type, severity, message, cam_id, extra=None):
    """Helper to put an alert on the queue."""
    alert = {
        "type": alert_type,
        "severity": severity,
        "message": message,
        "camera_id": cam_id,
        "timestamp": time.time(),
    }
    if extra:
        alert.update(extra)
    try:
        alert_queue.put_nowait(alert)
        logger.debug(f"{alert_type} alert queued for cam {cam_id}")
    except queue.Full:
        logger.warning(f"Alert queue full — dropping {alert_type} alert")


def emit_loitering_alert(alert_queue, cam_id, tracker_id, customer_id, duration_seconds, limiter):
    """Emit loitering alert if rate limit allows (per-tracker key)."""
    if not limiter.should_alert("loitering", cam_id, tracker_id):
        return

    msg = f"Person loitering for {duration_seconds:.0f}s in CAM {cam_id} (tracker #{tracker_id})"
    logger.info(f"Emitting loitering alert: {msg}")
    _emit(
        alert_queue,
        "loitering",
        "WARNING",
        msg,
        cam_id,
        {"tracker_id": tracker_id, "customer_id": customer_id},
    )


def emit_camera_offline_alert(alert_queue, cam_id, offline_seconds, limiter):
    """Emit camera offline alert if rate limit allows."""
    if not limiter.should_alert("camera_offline", cam_id):
        return

    msg = f"CAM {cam_id} has been offline for {offline_seconds:.0f}s"
    logger.info(f"Emitting camera offline alert: {msg}")
    _emit(alert_queue, "camera_offline", "CRITICAL", msg, cam_id)


def emit_zone_entry_alert(alert_queue, cam_id, zone_name, customer_id, limiter):
    """Emit zone entry alert when a person enters a monitored zone."""
    if not limiter.should_alert("zone_entry", cam_id):
        return

    msg = f"Person entered zone '{zone_name}' on CAM {cam_id}"
    logger.info(f"Emitting zone entry alert: {msg}")
    _emit(
        alert_queue,
        "zone_entry",
        "INFO",
        msg,
        cam_id,
        {"zone_name": zone_name, "customer_id": customer_id},
    )


def emit_zone_exit_alert(alert_queue, cam_id, zone_name, dwell_seconds, customer_id, limiter):
    """Emit zone exit alert with dwell time when a person leaves a zone."""
    if not limiter.should_alert("zone_exit", cam_id):
        return

    dwell_str = (
        f"{int(dwell_seconds // 60)}m {int(dwell_seconds % 60)}s"
        if dwell_seconds > 60
        else f"{dwell_seconds:.0f}s"
    )
    msg = f"Person left zone '{zone_name}' on CAM {cam_id} (dwell: {dwell_str})"
    logger.info(f"Emitting zone exit alert: {msg}")
    _emit(
        alert_queue,
        "zone_exit",
        "INFO",
        msg,
        cam_id,
        {"zone_name": zone_name, "dwell_seconds": dwell_seconds, "customer_id": customer_id},
    )


def emit_occupancy_alert(alert_queue, cam_id, current_count, limit, limiter):
    """Emit occupancy limit alert when too many people are in the store."""
    if not limiter.should_alert("occupancy", cam_id):
        return

    msg = f"CAM {cam_id}: {current_count} people in store (limit: {limit})"
    logger.info(f"Emitting occupancy alert: {msg}")
    _emit(
        alert_queue,
        "occupancy",
        "WARNING",
        msg,
        cam_id,
        {"current_count": current_count, "limit": limit},
    )


def emit_inactivity_alert(alert_queue, cam_id, inactive_minutes, limiter):
    """Emit inactivity alert when no detections for a period of time."""
    if not limiter.should_alert("inactivity", cam_id):
        return

    msg = f"CAM {cam_id}: No activity for {inactive_minutes} minutes"
    logger.info(f"Emitting inactivity alert: {msg}")
    _emit(alert_queue, "inactivity", "WARNING", msg, cam_id, {"inactive_minutes": inactive_minutes})


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Queue detection
# ─────────────────────────────────────────────────────────────────────────────


class QueueDetector:
    """
    Detects queues in a zone: >N people present continuously for >T seconds.

    Works per camera + zone. Feed it the set of tracker_ids inside a
    queue-kind zone each frame; it tracks how long the population has been
    above the threshold and emits an alert once (per cooldown window).

    Stateless helper — instantiate one per (camera, zone) in embedder_worker.
    """

    def __init__(
        self, threshold: int = 3, sustained_sec: float = 60.0, cooldown_sec: float = 600.0
    ):
        self.threshold = threshold
        self.sustained_sec = sustained_sec
        self.cooldown_sec = cooldown_sec
        self._above_since: float | None = None
        self._last_alert: float = 0.0

    def update(self, people_in_zone: int, now: float) -> bool:
        """
        Feed the current count. Returns True exactly once when a queue
        condition starts (subject to cooldown). Call every frame.
        """
        if people_in_zone >= self.threshold:
            if self._above_since is None:
                self._above_since = now
            elif (
                now - self._above_since >= self.sustained_sec
                and now - self._last_alert >= self.cooldown_sec
            ):
                self._last_alert = now
                return True
        else:
            self._above_since = None
        return False


def emit_queue_alert(alert_queue, cam_id, zone_name, people_count, sustained_sec, limiter):
    """Emit queue alert when a queue persists in a zone."""
    if not limiter.should_alert("queue", cam_id):
        return

    msg = (
        f"CAM {cam_id}: queue detected in '{zone_name}' — "
        f"{people_count} people waiting for {sustained_sec:.0f}s+"
    )
    logger.info(f"Emitting queue alert: {msg}")
    _emit(
        alert_queue,
        "queue",
        "WARNING",
        msg,
        cam_id,
        {"zone_name": zone_name, "people_count": people_count, "sustained_seconds": sustained_sec},
    )
