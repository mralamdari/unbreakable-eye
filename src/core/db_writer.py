"""
DB Writer process — PostgreSQL version.

Single process that owns all database writes for the entire application.
Reads commands from db_queue and routes replies to per-camera response_queues.

Queue contract (unchanged from SQLite version):
    update_customer_last_seen → (typ, customer_id, now)
    store_embedding           → (typ, customer_id, cam_id, emb, now,
                                  center_point, bbox_w, bbox_h,
                                  quality_score, track_id, ema_alpha)
    min_dist_to_customer      → (typ, emb, customer_id, request_id, cam_id)
    match_or_register         → (typ, emb, cam_id, now, request_id,
                                  center_point, bbox_w, bbox_h, track_id,
                                  quality_score)
"""

import time as _time

from loguru import logger

from src.core.database import (
    archive_stale_customers,
    embedding_cache,
    fast_match,
    fast_min_dist_to_customer,
    get_connection,
    load_cache,
    store_embedding,
    write_connection,
)


def start_db_writer(ctx, db_queue, response_queues: dict):
    """
    Spawn the db_writer_worker subprocess.

    Args:
        ctx:             multiprocessing context (spawn).
        db_queue:        Queue that pipeline workers put commands into.
        response_queues: dict[cam_id -> Queue] — pre-built at startup,
                         passed by inheritance at spawn time (not in messages).

    Returns:
        The started Process object.
    """
    p = ctx.Process(
        target=db_writer_worker,
        args=(db_queue, response_queues),
        daemon=True,
        name="db_writer",
    )
    p.start()
    logger.info(f"DB writer process started | pid={p.pid}")
    return p


def db_writer_worker(db_queue, response_queues: dict) -> None:
    """
    Main loop of the db_writer subprocess.

    Runs until it receives a None sentinel on db_queue.
    Each command is processed in its own transaction — a failure in one
    command does not affect subsequent commands.
    """
    logger.info("DB writer worker started")

    # CRITICAL: this process was spawned via multiprocessing.spawn — it does
    # NOT inherit the parent's hydrated EmbeddingCache. Without this load,
    # fast_match() runs against an empty cache and EVERY person gets
    # registered as a brand-new customer (the 12-hour-return / cross-camera
    # re-ID failure — saved embeddings were never read back).
    try:
        with get_connection() as conn:
            load_cache(conn)
        _embs, _cids, _ = embedding_cache.get_snapshot()
        logger.info(
            f"DB writer hydrated embedding cache: {_embs.shape[0]} embeddings, "
            f"{len(set(_cids.tolist())) if _embs.shape[0] else 0} customers"
        )
    except Exception as e:
        logger.error(f"Embedding cache hydration FAILED — re-ID will fragment: {e}", exc_info=True)

    _last_archive_check = _time.time()
    _ARCHIVE_INTERVAL = 300  # 5 minutes

    while True:
        # Non-blocking archive check every 5 minutes
        now = _time.time()
        # Archive is a Re-ID concept — with REID_ENABLED=False the customers
        # table is empty, so this only burns a DB round trip every 5 min.
        _reid_on = getattr(
            __import__("src.core.config", fromlist=["settings"]).settings,
            "REID_ENABLED",
            False,
        )
        if _reid_on and now - _last_archive_check >= _ARCHIVE_INTERVAL:
            _last_archive_check = now
            try:
                with get_connection() as conn:
                    n = archive_stale_customers(conn)
                    if n > 0:
                        logger.info(f"Archived {n} stale customers (no activity for 1h)")
            except Exception as e:
                logger.warning(f"Archive check failed: {e}")

        cmd = db_queue.get()

        if cmd is None:
            logger.info("DB writer received shutdown signal")
            break

        typ = cmd[0]

        try:
            _dispatch(typ, cmd, response_queues)
        except Exception as e:
            logger.error(
                f"DB writer error | cmd={typ} | error={e}",
                exc_info=True,
            )

    logger.info("DB writer worker exiting")


def _dispatch(typ: str, cmd: tuple, response_queues: dict) -> None:
    """Route one command to the correct handler."""

    if typ == "update_customer_last_seen":
        _, customer_id, now, cam_id = cmd
        logger.debug(f"DB writer: update_customer_last_seen {customer_id}")
        with write_connection() as conn:
            with conn.cursor() as cur:
                # A "visit" = last_seen gap > 10 min (left the store, came back).
                # Sub-second per-frame updates within one visit don't inflate it.
                cur.execute(
                    """
                    UPDATE customers
                    SET last_seen = %s,
                        total_visits = total_visits + CASE
                            WHEN last_seen < %s - 600 THEN 1 ELSE 0 END
                    WHERE id = %s
                    """,
                    (now, now, customer_id),
                )
            # Phase 3: open/extend the visit row for this sighting
            try:
                from src.core.database import open_or_extend_visit

                open_or_extend_visit(conn, customer_id, camera_id=cam_id, now=now)
            except Exception as e:
                logger.warning(f"visit tracking failed for customer {customer_id}: {e}")

    elif typ == "store_embedding":
        (
            _,
            customer_id,
            cam_id,
            emb,
            now,
            center_point,
            bbox_w,
            bbox_h,
            quality_score,
            track_id,
            ema_alpha,
        ) = cmd
        logger.debug(f"DB writer: store_embedding for customer {customer_id}, cam {cam_id}")
        with write_connection() as conn:
            # Camera may have been deleted while its pipeline was still running
            # (between DB delete and the next apply_changes() teardown cycle).
            # Skip silently — the FK violation error is avoided and the pipeline
            # will be stopped cleanly on the next /monitor visit.
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM cameras WHERE id = %s", (cam_id,))
                if cur.fetchone() is None:
                    logger.debug(f"store_embedding skipped — camera {cam_id} no longer in DB")
                    return
            store_embedding(
                conn,
                customer_id=customer_id,
                camera_id=cam_id,
                embedding=emb,
                timestamp=now,
                center_point=center_point,
                bbox_w=bbox_w,
                bbox_h=bbox_h,
                quality_score=quality_score,
                track_id=track_id,
                ema_alpha=ema_alpha,
            )

    elif typ == "min_dist_to_customer":
        _, emb, customer_id, request_id, cam_id = cmd
        dist = fast_min_dist_to_customer(emb, customer_id)
        reply_queue = response_queues.get(cam_id)
        if reply_queue is None:
            logger.warning(f"min_dist dropped — no response queue for cam {cam_id}")
            return
        try:
            reply_queue.put((request_id, dist), timeout=2.0)
        except Exception:
            logger.warning(f"min_dist reply queue full for cam {cam_id}")

    elif typ == "match_or_register":
        # cmd may carry an 11th element: set of customer_ids owned by live
        # local trackers (track_to_customer.values()) — optional for back-compat.
        _, emb, cam_id, now, request_id, center_point, bbox_w, bbox_h, track_id, quality_score = (
            cmd[:10]
        )
        exclude_ids = cmd[10] if len(cmd) > 10 else None
        logger.debug(f"DB writer: match_or_register for cam {cam_id}, tracker {track_id}")

        matched_cust, dist = fast_match(
            emb,
            current_cam_id=cam_id,
            center_point=center_point,
            now=now,
            bbox_w=bbox_w,
            bbox_h=bbox_h,
            exclude_ids=exclude_ids,
        )

        with write_connection() as conn:
            # Same guard as store_embedding — camera may be gone between
            # DB delete and pipeline teardown. Return a safe reply so the
            # embedder worker doesn't block forever on response_queue.get().
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM cameras WHERE id = %s", (cam_id,))
                if cur.fetchone() is None:
                    logger.debug(f"match_or_register skipped — camera {cam_id} no longer in DB")
                    reply_queue = response_queues.get(cam_id)
                    if reply_queue:
                        reply_queue.put((request_id, None, False, None))
                    return

            if matched_cust is not None:
                customer_id = matched_cust
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE customers
                        SET last_seen = %s,
                            total_visits = total_visits + CASE
                                WHEN last_seen < %s - 600 THEN 1 ELSE 0 END
                        WHERE id = %s
                        """,
                        (now, now, customer_id),
                    )
                is_new = False
                # Phase 3: open/extend the visit row
                try:
                    from src.core.database import open_or_extend_visit

                    open_or_extend_visit(conn, customer_id, camera_id=cam_id, now=now)
                except Exception as e:
                    logger.warning(f"visit tracking failed for customer {customer_id}: {e}")
            else:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO customers (first_seen, last_seen)
                        VALUES (%s, %s)
                        RETURNING id
                        """,
                        (now, now),
                    )
                    customer_id = cur.fetchone()["id"]

                store_embedding(
                    conn,
                    customer_id=customer_id,
                    camera_id=cam_id,
                    embedding=emb,
                    timestamp=now,
                    center_point=center_point,
                    bbox_w=bbox_w,
                    bbox_h=bbox_h,
                    quality_score=quality_score,
                    track_id=track_id,
                    ema_alpha=0.0,  # new customer — no blending
                )
                is_new = True
                # Phase 3: a brand-new customer's first visit row
                try:
                    from src.core.database import open_or_extend_visit

                    open_or_extend_visit(conn, customer_id, camera_id=cam_id, now=now)
                except Exception as e:
                    logger.warning(f"visit tracking failed for new customer {customer_id}: {e}")

        reply_queue = response_queues.get(cam_id)
        if reply_queue is None:
            logger.warning(f"match reply dropped — no response queue for cam {cam_id}")
            return
        try:
            reply_queue.put((request_id, customer_id, is_new, dist), timeout=2.0)
        except Exception:
            logger.warning(f"match reply queue full for cam {cam_id}")

    elif typ == "record_crossing":
        # (typ, zone_id, cam_id, direction, now, customer_id|None)
        _, zone_id, cam_id, direction, now, customer_id = cmd
        with write_connection() as conn:
            from src.core.database import record_line_crossing

            record_line_crossing(
                conn,
                zone_id=zone_id,
                camera_id=cam_id,
                direction=direction,
                timestamp=now,
                customer_id=customer_id,
                tracker_id=None,
            )
        logger.debug(f"DB writer: crossing {direction} zone={zone_id} cam={cam_id}")

    else:
        logger.warning(f"DB writer received unknown command type: {typ!r}")
