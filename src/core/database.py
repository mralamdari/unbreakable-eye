"""
Database layer — PostgreSQL + pgvector.

Architecture decisions:
  - Connection pooling via psycopg2.pool.ThreadedConnectionPool
    One pool shared by the db_writer process and the FastAPI process.
    Each process creates its own pool at startup — pools are not shared
    across OS processes (they can't be; sockets are per-process).

  - EmbeddingCache stays 100% numpy — zero DB dependency.
    fast_match() and fast_min_dist_to_customer() run entirely in-process
    against the numpy cache. pgvector is used for:
      (a) Populating the cache at startup via load_cache()
      (b) Persistent storage of all embeddings
      (c) Dashboard / analytics queries (find_matching_person, etc.)

  - Placeholder syntax: PostgreSQL uses %s (not ? like SQLite).

  - Row access: RealDictCursor returns dict-like rows (same as sqlite3.Row).

  - pgvector storage: embedding column is type vector(DIM).
    Insert with list, query with <-> (cosine) or <#> (inner product).

  - SERIAL / BIGSERIAL replaces SQLite's INTEGER PRIMARY KEY AUTOINCREMENT.
    lastrowid → cursor.fetchone()["id"] after RETURNING id.
"""

import threading
import numpy as np
from datetime import datetime
from contextlib import contextmanager
from typing import Optional

import psycopg2
import psycopg2.pool
import psycopg2.extras
from loguru import logger

from src.core.config import settings
from src.core.exceptions import DatabaseError

# pgvector type adapter for psycopg2 ─────────────────────────────────────────
# Without this, psycopg2 returns vector columns as raw strings like
# '[0.1,0.2,...]' instead of Python lists, causing the ValueError in load_cache.
# We register a lightweight string-parser rather than pulling in the pgvector
# Python package, so there is no extra dependency.
def _parse_vector(s, cur=None):   # cur is passed by psycopg2 but unused
    """Convert a pgvector string '[x,y,...]' to a Python list of floats."""
    if s is None:
        return None
    return [float(v) for v in s.strip("[]").split(",")]

def _register_vector_type(conn) -> None:
    """
    Register the pgvector OID and type adapter on *conn* so that every
    SELECT returns Python lists instead of raw strings.

    Called once per new connection, right after getconn().
    Gracefully skips if the extension hasn't been created yet (init_db() handles that).
    """
    with conn.cursor() as cur:
        cur.execute("SELECT oid FROM pg_type WHERE typname = 'vector'")
        row = cur.fetchone()
    if row is None:
        # Extension not created yet — init_db() will create it.
        # Return silently so the first connection during startup doesn't crash.
        return
    oid = row[0] if isinstance(row, (list, tuple)) else row["oid"]
    vector_type = psycopg2.extensions.new_type(
        (oid,), "VECTOR", _parse_vector
    )
    psycopg2.extensions.register_type(vector_type, conn)

# ─────────────────────────────────────────────────────────────────────────────
# Connection Pool
# ─────────────────────────────────────────────────────────────────────────────

# Module-level pool — created once per process by _get_pool() on first use.
_pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
_pool_lock = threading.Lock()


def _get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    """
    Return the process-level connection pool, creating it if necessary.

    ThreadedConnectionPool is safe to share across threads within one process.
    It is NOT safe to share across OS processes — each spawned subprocess
    (db_writer_worker, FastAPI) calls this independently and gets its own pool.
    """
    global _pool
    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:     # double-checked locking
            return _pool

        dsn = (
            f"host={settings.POSTGRES_HOST} "
            f"port={settings.POSTGRES_PORT} "
            f"dbname={settings.POSTGRES_DB} "
            f"user={settings.POSTGRES_USER} "
            f"password={settings.POSTGRES_PASSWORD} "
            f"application_name=unbreakable_eye "
            f"connect_timeout=10"
        )
        try:
            _pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=getattr(settings, "POSTGRES_POOL_MIN", 2),
                maxconn=getattr(settings, "POSTGRES_POOL_MAX", 10),
                dsn=dsn,
            )
            logger.info(
                f"PostgreSQL pool created | "
                f"host={settings.POSTGRES_HOST} "
                f"db={settings.POSTGRES_DB} "
                f"pool={getattr(settings, 'POSTGRES_POOL_MIN', 2)}-"
                f"{getattr(settings, 'POSTGRES_POOL_MAX', 10)}"
            )
        except psycopg2.Error as e:
            raise DatabaseError(
                "Failed to create PostgreSQL connection pool",
                context={
                    "host": settings.POSTGRES_HOST,
                    "db":   settings.POSTGRES_DB,
                    "error": str(e),
                },
            ) from e

    return _pool


@contextmanager
def get_connection():
    """
    Yield a psycopg2 connection from the pool with RealDictCursor factory.

    Usage:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT ...")

    The connection is automatically returned to the pool on exit.
    Transactions are NOT auto-committed — caller must call conn.commit()
    or rely on write_connection() which commits/rolls back automatically.
    """
    pool = _get_pool()
    conn = pool.getconn()
    conn.cursor_factory = psycopg2.extras.RealDictCursor
    _register_vector_type(conn)
    try:
        yield conn
    finally:
        pool.putconn(conn)


@contextmanager
def write_connection():
    """
    Connection context manager that commits on success, rolls back on error.

    Use for INSERT / UPDATE / DELETE operations.
    """
    with get_connection() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

@contextmanager
def read_connection():
    """
    Connection context manager for read-only queries.

    Identical to get_connection() but signals intent clearly.
    In the future this can be pointed at a read replica.
    """
    with get_connection() as conn:
        yield conn


# ─────────────────────────────────────────────────────────────────────────────
# Schema Initialisation
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """
    Create all tables and the pgvector extension if they don't exist.

    Safe to call on every startup — all statements use IF NOT EXISTS.
    Requires the connected PostgreSQL user to have CREATE privilege.
    """
    dim = settings.EMBEDDING_DIM

    with write_connection() as conn:
        with conn.cursor() as cur:

            # pgvector extension — must be done before any vector columns
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            BIGSERIAL PRIMARY KEY,
                    username      TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS cameras (
                    id         BIGSERIAL PRIMARY KEY,
                    user_id    BIGINT NOT NULL REFERENCES users(id),
                    name       TEXT NOT NULL,
                    stream_url TEXT NOT NULL
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS customers (
                    id           BIGSERIAL PRIMARY KEY,
                    first_seen   DOUBLE PRECISION NOT NULL,
                    last_seen    DOUBLE PRECISION NOT NULL,
                    total_visits INTEGER DEFAULT 1,
                    archived_at  TIMESTAMPTZ DEFAULT NULL
                )
            """)

            # Main embedding store — vector column for pgvector
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id          BIGSERIAL PRIMARY KEY,
                    customer_id BIGINT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
                    camera_id   BIGINT NOT NULL REFERENCES cameras(id)   ON DELETE CASCADE,
                    embedding   vector({dim}) NOT NULL,
                    timestamp   DOUBLE PRECISION NOT NULL,
                    center_x    REAL DEFAULT 0,
                    center_y    REAL DEFAULT 0,
                    bbox_w      REAL DEFAULT 0,
                    bbox_h      REAL DEFAULT 0,
                    quality_score REAL DEFAULT 0,
                    track_id    INTEGER DEFAULT -1
                )
            """)

            # HNSW index — fast approximate nearest-neighbour search at query time.
            # cosine distance (<->) is correct for L2-normalised Re-ID embeddings.
            # Build after the table exists; IF NOT EXISTS prevents duplicate creation.
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
                ON embeddings
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
            """)

            # Index for per-customer embedding lookups (rolling eviction, analytics)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_customer_id
                ON embeddings (customer_id)
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id              BIGSERIAL PRIMARY KEY,
                    camera_id       BIGINT NOT NULL REFERENCES cameras(id),
                    bbox            TEXT NOT NULL,
                    center_point    TEXT NOT NULL,
                    timestamp       DOUBLE PRECISION NOT NULL,
                    embedding_id    BIGINT REFERENCES embeddings(id)
                )
            """)

            # Zone definitions per camera
            cur.execute("""
                CREATE TABLE IF NOT EXISTS zones (
                    id          BIGSERIAL PRIMARY KEY,
                    camera_id   BIGINT NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
                    name        TEXT NOT NULL,
                    polygon     JSONB NOT NULL,
                    zone_type   TEXT DEFAULT 'area',
                    color       TEXT DEFAULT '#4f8cff',
                    created_at  DOUBLE PRECISION NOT NULL
                )
            """)

            # zone_kind upgrade (Phase 2): 'entry' | 'checkout' | 'queue' |
            # 'browse' | 'general'. Existing rows default to 'general'.
            # zone_type stays as the geometric kind ('area' | 'line').
            cur.execute("""
                ALTER TABLE zones ADD COLUMN IF NOT EXISTS zone_kind TEXT DEFAULT 'general'
            """)

            # Line-crossing counts per line zone (Phase 2). One row per zone,
            # updated by the embedder worker; direction is 'in' | 'out'.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS line_crossings (
                    id          BIGSERIAL PRIMARY KEY,
                    zone_id     BIGINT NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
                    camera_id   BIGINT NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
                    customer_id BIGINT REFERENCES customers(id) ON DELETE SET NULL,
                    tracker_id  INTEGER,
                    direction   TEXT NOT NULL,           -- 'in' | 'out'
                    timestamp   DOUBLE PRECISION NOT NULL
                )
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_line_crossings_zone_time
                ON line_crossings (zone_id, timestamp)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_line_crossings_camera_time
                ON line_crossings (camera_id, timestamp)
            """)

            # Visits (Phase 3): one row per customer visit. A visit starts when
            # a known customer is first seen after a >10min gap, and is closed
            # when (a) the next visit for the same customer opens, or
            # (b) an hourly housekeeping pass sees no activity for 30min.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS visits (
                    id            BIGSERIAL PRIMARY KEY,
                    customer_id   BIGINT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
                    camera_id     BIGINT REFERENCES cameras(id) ON DELETE SET NULL,
                    entry_ts      DOUBLE PRECISION NOT NULL,
                    exit_ts       DOUBLE PRECISION,
                    duration_sec  REAL,
                    zones_visited JSONB DEFAULT '[]',
                    total_detections INTEGER DEFAULT 0
                )
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_visits_customer_time
                ON visits (customer_id, entry_ts)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_visits_open
                ON visits (customer_id) WHERE exit_ts IS NULL
            """)

            # Zone entry/exit events
            cur.execute("""
                CREATE TABLE IF NOT EXISTS zone_events (
                    id            BIGSERIAL PRIMARY KEY,
                    zone_id       BIGINT NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
                    camera_id     BIGINT NOT NULL REFERENCES cameras(id),
                    customer_id   BIGINT REFERENCES customers(id),
                    tracker_id    INTEGER,
                    event_type    TEXT NOT NULL,
                    timestamp     DOUBLE PRECISION NOT NULL,
                    dwell_seconds REAL DEFAULT 0
                )
            """)

            # Aggregated analytics (hourly snapshots per camera)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS analytics_hourly (
                    id               BIGSERIAL PRIMARY KEY,
                    camera_id        BIGINT NOT NULL REFERENCES cameras(id),
                    hour_bucket      DOUBLE PRECISION NOT NULL,
                    unique_visitors  INTEGER DEFAULT 0,
                    total_detections INTEGER DEFAULT 0,
                    avg_dwell_secs   REAL DEFAULT 0,
                    peak_occupancy   INTEGER DEFAULT 0,
                    new_visitors     INTEGER DEFAULT 0,
                    return_visitors  INTEGER DEFAULT 0
                )
            """)

            # Raw detection events (retained for RAW_RETENTION_DAYS)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS detection_events (
                    id          BIGSERIAL PRIMARY KEY,
                    camera_id   BIGINT NOT NULL REFERENCES cameras(id),
                    tracker_id  INTEGER,
                    customer_id BIGINT REFERENCES customers(id),
                    timestamp   DOUBLE PRECISION NOT NULL,
                    bbox_x1     REAL,
                    bbox_y1     REAL,
                    bbox_x2     REAL,
                    bbox_y2     REAL,
                    confidence  REAL,
                    center_x    REAL,
                    center_y    REAL,
                    zone_id     BIGINT REFERENCES zones(id),
                    velocity_x  REAL DEFAULT 0,
                    velocity_y  REAL DEFAULT 0
                )
            """)

            # Indexes for analytics queries
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_zone_events_camera_time
                ON zone_events (camera_id, timestamp)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_detection_events_camera_time
                ON detection_events (camera_id, timestamp)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_analytics_hourly_bucket
                ON analytics_hourly (camera_id, hour_bucket)
            """)

            # Upgrade FK constraints to ON DELETE CASCADE for proper camera deletion
            # These ALTER TABLE statements are safe to run on every startup
            _cascade_fks = [
                ("detections", "detections_camera_id_fkey"),
                ("zone_events", "zone_events_camera_id_fkey"),
                ("analytics_hourly", "analytics_hourly_camera_id_fkey"),
                ("detection_events", "detection_events_camera_id_fkey"),
            ]
            for table, fk_name in _cascade_fks:
                try:
                    cur.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {fk_name}")
                    cur.execute(
                        f"ALTER TABLE {table} ADD CONSTRAINT {fk_name} "
                        f"FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE CASCADE"
                    )
                except Exception:
                    pass  # constraint may not exist yet or naming differs

    logger.info("Database schema initialised (PostgreSQL + pgvector)")


# ─────────────────────────────────────────────────────────────────────────────
# In-Memory Embedding Cache
# ─────────────────────────────────────────────────────────────────────────────
# This is unchanged from SQLite — it's pure numpy with no DB dependency.
# fast_match() runs entirely against this cache; the DB is only touched for
# persistence and startup hydration.

MAX_EXEMPLARS_PER_CUSTOMER = 12
SPATIAL_TEMPORAL_PENALTY   = 1.8
MAX_PIXEL_SPEED            = 250.0
# ALIVE gate: last_seen fresher than this = customer is live in-frame
ALIVE_WINDOW = 5 * 60   # seconds
# A live customer cannot appear farther than this from her last position
ALIVE_RADIUS = 150.0 # pixels


class EmbeddingCache:
    def __init__(self):
        self.embeddings   = np.empty((0, settings.EMBEDDING_DIM), dtype=np.float32)
        self.customer_ids = np.empty((0,),                        dtype=np.int64)
        self.box_sizes    = np.empty((0, 4),                      dtype=np.float32)
        self._archived    = np.empty((0,),                        dtype=bool)
        self._lock        = threading.Lock()

    def load_all(self, conn) -> None:
        """
        Hydrate the cache from the database at startup.
        Must be called once in the db_writer process after init_db().
        """
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.embedding, e.customer_id, e.bbox_w, e.bbox_h,
                       e.center_x, e.center_y, c.archived_at
                FROM embeddings e
                JOIN customers c ON c.id = e.customer_id
                ORDER BY e.id ASC
            """)
            rows = cur.fetchall()

        if rows:
            # pgvector returns embeddings as Python lists — convert to numpy
            emb_list = [np.array(r["embedding"], dtype=np.float32) for r in rows]
            self.embeddings   = np.vstack(emb_list).astype(np.float32)
            self.customer_ids = np.array([r["customer_id"] for r in rows], dtype=np.int64)
            self.box_sizes    = np.array(
                [(r["bbox_w"], r["bbox_h"], r["center_x"], r["center_y"]) for r in rows],
                dtype=np.float32
            )
            self._archived    = np.array(
                [r["archived_at"] is not None for r in rows], dtype=bool
            )
            logger.info(f"Embedding cache loaded: {len(rows)} embeddings")
        else:
            self.embeddings   = np.empty((0, settings.EMBEDDING_DIM), dtype=np.float32)
            self.customer_ids = np.empty((0,),                        dtype=np.int64)
            self.box_sizes    = np.empty((0, 4),                      dtype=np.float32)
            self._archived    = np.empty((0,),                        dtype=bool)
            logger.info("Embedding cache empty — no embeddings in DB yet")

    def add(
        self,
        embedding:  np.ndarray,
        customer_id: int,
        bbox_w:     float,
        bbox_h:     float,
        center_x:   float,
        center_y:   float,
        archived:   bool = False,
    ) -> None:
        """Thread-safe append of a new embedding row."""
        emb = embedding.astype(np.float32).flatten()
        with self._lock:
            if self.embeddings.shape[0] == 0:
                self.embeddings   = emb.reshape(1, -1)
                self.customer_ids = np.array([customer_id], dtype=np.int64)
                self.box_sizes    = np.array([[bbox_w, bbox_h, center_x, center_y]],
                                            dtype=np.float32)
                self._archived    = np.array([archived], dtype=bool)
            else:
                self.embeddings   = np.vstack([self.embeddings, emb])
                self.customer_ids = np.append(self.customer_ids, customer_id)
                self.box_sizes    = np.vstack(
                    [self.box_sizes, [bbox_w, bbox_h, center_x, center_y]]
                )
                self._archived    = np.append(self._archived, archived)

    def get_snapshot(self):
        """Return (embeddings, customer_ids, box_sizes) — consistent view."""
        with self._lock:
            return self.embeddings, self.customer_ids, self.box_sizes

    def get_active_mask(self) -> np.ndarray:
        """Return boolean mask: True for non-archived embeddings."""
        with self._lock:
            return ~self._archived

    def mark_archived(self, customer_id: int) -> None:
        """Mark all embeddings for a customer as archived (in-memory only)."""
        with self._lock:
            self._archived[self.customer_ids == customer_id] = True

    def get_centroid(self, customer_id: int) -> np.ndarray | None:
        """Return the L2-normalized mean embedding for a customer, or None."""
        with self._lock:
            mask = self.customer_ids == customer_id
            if not mask.any():
                return None
            embs = self.embeddings[mask]
            centroid = embs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 1e-8:
                centroid = centroid / norm
            return centroid.astype(np.float32)


# Module-level singletons — unchanged from SQLite version
embedding_cache  = EmbeddingCache()
last_seen_time   = {}
last_seen_camera = {}
last_seen_center = {}


def load_cache(conn) -> None:
    embedding_cache.load_all(conn)


# ─────────────────────────────────────────────────────────────────────────────
# Real-Time Matching — unchanged from SQLite (pure numpy, no DB)
# ─────────────────────────────────────────────────────────────────────────────

def fast_match(
    query_emb,
    current_cam_id = None,
    center_point   = None,
    now            = None,
    bbox_w         = None,
    bbox_h         = None,
    exclude_ids    = None,
):
    """
    Match a query embedding against the in-memory cache.

    Identical logic to the SQLite version — this function never touches the DB.
    pgvector is not used here because the numpy cache is faster than any
    network round-trip and the matching runs at 30+ fps per camera.

    exclude_ids: customer_ids currently OWNED by live trackers on this
    camera (from the caller's track_to_customer map). A customer already
    tracked in-frame cannot be simultaneously claimed by a new tracker —
    this is the final disambiguator for the "two strangers in the same
    white shirt" case where both stand near each other.
    """
    embs, cids, box_sizes = embedding_cache.get_snapshot()
    N = embs.shape[0]
    if N == 0:
        return None, float("inf")

    # Exclude archived customers from matching
    active_mask = embedding_cache.get_active_mask()
    if not np.any(active_mask):
        return None, float("inf")

    # ── 1. Embedding distance ─────────────────────────────────────────────────
    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-8)
    raw_dists = np.linalg.norm(embs - query_emb, axis=1)  # (N,)

    # Exclude archived customers — they're in cold storage, not matchable in real-time
    raw_dists[~active_mask] = np.inf

    # ── 1b. Ownership exclusion ───────────────────────────────────────────────
    # Customers already claimed by live local trackers are not matchable by
    # a NEW tracker — a person can't be tracked twice on one camera.
    if exclude_ids:
        ex = np.isin(cids, np.array(list(exclude_ids), dtype=np.int64))
        raw_dists[ex] = np.inf

    # ── 2. Spatial-temporal cost ──────────────────────────────────────────────
    spatial_cost = np.zeros(N, dtype=np.float32)
    _alive_gated_idx: np.ndarray = np.array([], dtype=int)

    if current_cam_id is not None and center_point is not None and now is not None:
        prev_times = np.fromiter(
            (last_seen_time.get(int(c), now) for c in cids),
            dtype=np.float64, count=N,
        )
        prev_cams = np.fromiter(
            (last_seen_camera.get(int(c), current_cam_id) for c in cids),
            dtype=np.int64, count=N,
        )
        sentinel    = np.array([0.0, 0.0], dtype=np.float32)
        prev_centers = np.stack(
            [last_seen_center.get(int(c), sentinel) for c in cids]
        )

        has_history  = prev_times < now
        diff_cam     = prev_cams != current_cam_id
        apply_mask   = has_history & diff_cam

        if np.any(apply_mask):
            dt = np.maximum(now - prev_times[apply_mask], 1e-3)
            cp = np.array(center_point, dtype=np.float32)
            sd = np.linalg.norm(prev_centers[apply_mask] - cp, axis=1)

            excess        = np.maximum(sd / dt - settings.SOFT_SPEED_THRESHOLD, 0.0)
            speed_penalty = settings.LAMBDA_SPATIAL * excess
            time_weight   = 1.0 / (dt + 1.0)
            dist_penalty  = settings.LAMBDA_DISTANCE * sd * time_weight
            spatial_cost[apply_mask] = speed_penalty + dist_penalty

        # SAME-camera spatial cost — soft penalty instead of hard gate.
        # A customer whose last_seen was updated within ALIVE_WINDOW seconds
        # is LIVE at her last-known position on this camera. A query appearing
        # farther away gets a soft spatial penalty proportional to distance,
        # not a hard cutoff. This handles:
        #   - Two people in similar clothes near each other (high penalty)
        #   - Same person walking across the frame (gradual penalty)
        #   - Same person who turned around / bent (low penalty, within threshold)
        same_cam_mask = has_history & ~diff_cam
        if np.any(same_cam_mask):
            cp = np.array(center_point, dtype=np.float32)
            sd = np.linalg.norm(prev_centers[same_cam_mask] - cp, axis=1)
            dt_alive = now - prev_times[same_cam_mask]
            dt = np.maximum(dt_alive, 1e-3)
            speed = sd / dt
            excess = np.maximum(speed - settings.SOFT_SPEED_THRESHOLD, 0.0)
            speed_penalty = settings.LAMBDA_SPATIAL * excess
            # Proximity penalty for LIVE customers: a customer seen within the
            # last few seconds is physically at their last position, so a new
            # detection far away probably isn't them. BUT the penalty must be
            # small enough that a genuine re-match (embedding dist 0.3) still
            # beats REID_THRESHOLD (0.5). Cap at 0.15, not 1.0.
            #
            # The old cap of 1.0 meant ANY live customer >150px away got
            # +1.0 added to their score — a 0.30 embedding match became 1.30,
            # guaranteeing a new customer ID every time the video looped.
            PROX_PENALTY_CAP = 0.15
            # "Live" means physically present RIGHT NOW — a few seconds, not
            # minutes. ALIVE_WINDOW (5 min) is for the archive system; this is
            # a separate, much shorter window.
            LIVE_WINDOW = 5.0   # seconds
            live = dt_alive <= LIVE_WINDOW
            proximity_penalty = np.where(
                live,
                np.minimum((sd / ALIVE_RADIUS) ** 2, PROX_PENALTY_CAP),
                0.0,
            )
            spatial_cost[same_cam_mask] = np.maximum(
                spatial_cost[same_cam_mask], speed_penalty + proximity_penalty)

    # ── 3. Size consistency gate ──────────────────────────────────────────────
    size_penalty_mask = np.zeros(N, dtype=bool)

    if bbox_w is not None and bbox_h is not None and box_sizes.shape[1] >= 2:
        stored_w = box_sizes[:, 0]
        stored_h = box_sizes[:, 1]
        valid    = (stored_w > 0) & (stored_h > 0)

        ratio_w = np.ones(N, dtype=np.float32)
        ratio_h = np.ones(N, dtype=np.float32)
        ratio_w[valid] = (
            np.maximum(bbox_w, stored_w[valid]) / np.minimum(bbox_w, stored_w[valid])
        )
        ratio_h[valid] = (
            np.maximum(bbox_h, stored_h[valid]) / np.minimum(bbox_h, stored_h[valid])
        )
        gate = settings.SIZE_RATIO_GATE
        size_penalty_mask = valid & ((ratio_w > gate) | (ratio_h > gate))

    # ── 4. Select best candidate ──────────────────────────────────────────────
    total = raw_dists + spatial_cost
    total_gated = np.where(size_penalty_mask, np.inf, total)
    best_idx    = np.argmin(total_gated)
    best_score  = float(total_gated[best_idx])

    if best_score < settings.REID_THRESHOLD:
        cid = int(cids[best_idx])
        last_seen_time[cid]   = now
        last_seen_camera[cid] = current_cam_id
        last_seen_center[cid] = np.array(center_point, dtype=np.float32)
        return cid, best_score

    # Tier 1.5: spatial-anchored re-acquisition.
    # The person "was just here" — same camera, same spot, <10s ago. A
    # person who bent over or turned around shifts OSNet distance to
    # 0.5-0.75, above the tight gate but clearly the same person: nobody
    # else is standing where they were. Use a looser threshold ONLY when
    # the position anchor is strong. This is tighter than tier 2 (smaller
    # radius, shorter window) so it fires first and more often for the
    # common "bent in place" case.
    SPATIAL_ANCHOR_RADIUS = 150.0   # px — person hasn't moved far
    SPATIAL_ANCHOR_WINDOW = 10.0    # s  — recent enough to be the same person
    SPATIAL_ANCHOR_MULT = 1.2       # threshold multiplier (0.50 -> 0.60)
    anchor_threshold = settings.REID_THRESHOLD * SPATIAL_ANCHOR_MULT

    if (best_score < anchor_threshold
            and current_cam_id is not None and center_point is not None):
        cid = int(cids[best_idx])
        prev_t   = last_seen_time.get(cid, 0.0)
        prev_cam = last_seen_camera.get(cid, None)
        prev_ctr = last_seen_center.get(cid, None)

        if prev_cam == current_cam_id and prev_ctr is not None:
            dt = now - prev_t
            moved = float(np.linalg.norm(
                np.array(center_point, dtype=np.float32) - prev_ctr))
            if 0 < dt <= SPATIAL_ANCHOR_WINDOW and moved <= SPATIAL_ANCHOR_RADIUS:
                last_seen_time[cid]   = now
                last_seen_camera[cid] = current_cam_id
                last_seen_center[cid] = np.array(center_point, dtype=np.float32)
                logger.debug(
                    f"Spatial anchor re-acquired customer {cid} "
                    f"(dist={best_score:.3f}, moved={moved:.0f}px, dt={dt:.1f}s)")
                return cid, best_score

    # Tier 2: loose re-acquisition with plausibility gate (DeepStream-style
    # two-tier matching). A person turning around / bending shifts OSNet
    # distance by ~0.45-0.6 — above the tight gate but inside a looser one.
    # The loose tier ONLY fires when spatial-temporal history makes it
    # plausible: same camera, seen within 30s, moved < 600px. A stranger in
    # the same white shirt has no recent nearby history, so this tier never
    # claims her — that's what separates "same person turned around" from
    # "different person, similar clothes".
    loose_threshold = settings.REID_THRESHOLD * 1.35
    if (best_score < loose_threshold
            and current_cam_id is not None and center_point is not None):
        cid = int(cids[best_idx])
        prev_t   = last_seen_time.get(cid, 0.0)
        prev_cam = last_seen_camera.get(cid, None)
        prev_ctr = last_seen_center.get(cid, None)

        dt = now - prev_t
        same_cam = (prev_cam == current_cam_id)
        if same_cam and 0 < dt <= 30 and prev_ctr is not None:
            moved = float(np.linalg.norm(
                np.array(center_point, dtype=np.float32) - prev_ctr))
            if moved <= 600.0:
                last_seen_time[cid]   = now
                last_seen_camera[cid] = current_cam_id
                last_seen_center[cid] = np.array(center_point, dtype=np.float32)
                return cid, best_score

    return None, best_score


def fast_min_dist_to_customer(query_emb: np.ndarray, customer_id: int) -> float:
    """Minimum L2 distance from query_emb to any stored embedding for customer_id."""
    embs, cids, _ = embedding_cache.get_snapshot()
    mask = cids == customer_id
    if not np.any(mask):
        return float("inf")
    return float(np.linalg.norm(embs[mask] - query_emb, axis=1).min())


# ─────────────────────────────────────────────────────────────────────────────
# Persistence — store_embedding
# ─────────────────────────────────────────────────────────────────────────────

def store_embedding(
    conn,
    customer_id:   int,
    camera_id:     int,
    embedding:     np.ndarray,
    timestamp:     float  = None,
    center_point          = None,
    bbox_w:        float  = 0.0,
    bbox_h:        float  = 0.0,
    quality_score: float  = 0.0,
    track_id:      int    = -1,
    ema_alpha:     float  = 0.0,
) -> int:
    """
    Persist one embedding to PostgreSQL and update the in-memory cache.

    When ema_alpha > 0, the new embedding is blended with the customer's
    existing centroid:  stored = (1-a)*centroid + a*new_emb.
    This smooths out single-frame noise (person bending, turning, partial
    occlusion) — the standard approach in StrongSORT / BoT-SORT.

    Args:
        conn:          Active psycopg2 connection (write_connection context).
        customer_id:   Customer this embedding belongs to.
        camera_id:     Camera that captured the detection.
        embedding:     (EMBEDDING_DIM,) float32 numpy array.
        timestamp:     Unix timestamp (float). Defaults to now.
        center_point:  (cx, cy) of the bounding box in original image pixels.
        bbox_w/bbox_h: Bounding box dimensions for size-consistency gating.
        quality_score: Detection confidence or crop quality estimate.
        track_id:      ByteTrack tracker ID for this detection.
        ema_alpha:     Blending weight for new embedding (0 = keep centroid,
                       1 = raw new embedding, 0.1 = 90%% old + 10%% new).

    Returns:
        Database row ID of the inserted embedding.
    """
    if timestamp is None:
        timestamp = datetime.now().timestamp()

    center_x, center_y = (center_point if center_point is not None else (0.0, 0.0))

    # EMA: blend new embedding with the customer's existing centroid — but
    # ONLY for small jitter (noise, slight pose shift). When the new pose is
    # genuinely different (bent over, turned around), store it RAW so the
    # gallery actually learns that pose.
    #
    # The previous version blended EVERYTHING 90% toward the centroid. A
    # bent pose (dist ~0.9 from standing) only moved the stored embedding
    # 10% of the way. After 5 bends the gallery was still 0.59 away — above
    # REID_THRESHOLD — so every bend spawned a new customer ID.
    if ema_alpha > 0.0:
        centroid = embedding_cache.get_centroid(customer_id)
        if centroid is not None:
            jitter = float(np.linalg.norm(centroid - embedding))
            if jitter < settings.DIVERSITY_THRESHOLD:
                # Small jitter → smooth it (removes per-frame noise)
                embedding = (1.0 - ema_alpha) * centroid + ema_alpha * embedding
                norm = np.linalg.norm(embedding)
                if norm > 1e-8:
                    embedding = embedding / norm
            # else: genuine pose change → store raw, no blending

    # pgvector accepts Python lists directly — no tobytes() needed
    emb_list = embedding.astype(np.float32).tolist()

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO embeddings
                (customer_id, camera_id, embedding, timestamp,
                 center_x, center_y, bbox_w, bbox_h, quality_score, track_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                customer_id, camera_id, emb_list, timestamp,
                float(center_x), float(center_y),
                float(bbox_w), float(bbox_h),
                float(quality_score), int(track_id),
            ),
        )
        embedding_id = cur.fetchone()["id"]

    # Keep in-memory cache in sync immediately — no separate DB read needed
    embedding_cache.add(embedding, customer_id, bbox_w, bbox_h, center_x, center_y)

    # Rolling exemplar eviction — keep only top MAX_EXEMPLARS per customer
    _evict_excess_embeddings(conn, customer_id)

    return embedding_id


def _evict_excess_embeddings(conn, customer_id: int) -> None:
    """
    Delete embeddings beyond MAX_EXEMPLARS_PER_CUSTOMER for this customer.

    Eviction policy: keep the embeddings that best COVER the customer's
    appearance range — not just the highest-confidence ones. An embedding's
    retention score = confidence + isolation (distance from the centroid).

    Why not confidence-only: bent-over / turned / occluded detections have
    lower confidence but are exactly the poses needed to re-identify the
    person when they bend again. Confidence-only eviction silently deletes
    every non-standing pose, so the gallery can never match a returning
    bent person. Isolation-weighted scoring keeps pose-diverse exemplars.

    The customer's very first embedding is always kept — it's the cleanest
    full-body pose and the anchor for the centroid.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, embedding, quality_score FROM embeddings
            WHERE customer_id = %s
            ORDER BY id ASC
            """,
            (customer_id,),
        )
        rows = cur.fetchall()

    if len(rows) <= MAX_EXEMPLARS_PER_CUSTOMER:
        return

    embs = np.array([np.array(r["embedding"], dtype=np.float32) for r in rows])
    confs = np.array([float(r["quality_score"]) for r in rows], dtype=np.float32)

    # L2-normalize for distance computation
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_n = embs / (norms + 1e-8)

    centroid = embs_n.mean(axis=0)
    centroid /= (np.linalg.norm(centroid) + 1e-8)

    # isolation = how far this embedding is from the centroid (pose diversity)
    isolation = np.linalg.norm(embs_n - centroid, axis=1)

    # Retention score: confidence + isolation. Higher = more likely kept.
    # Isolation is scaled to the same magnitude as confidence (0-1 range).
    iso_scaled = isolation / (isolation.max() + 1e-8)
    retention = confs + iso_scaled

    # Always keep the first embedding (id ASC → rows[0])
    keep_mask = np.zeros(len(rows), dtype=bool)
    keep_mask[0] = True

    # Keep the top (MAX_EXEMPLARS_PER_CUSTOMER - 1) by retention score
    # (excluding index 0 which is already kept)
    order = np.argsort(-retention)
    slots_left = MAX_EXEMPLARS_PER_CUSTOMER - 1
    for idx in order:
        if slots_left <= 0:
            break
        if idx == 0:
            continue
        keep_mask[idx] = True
        slots_left -= 1

    delete_ids = [rows[i]["id"] for i in range(len(rows)) if not keep_mask[i]]
    if delete_ids:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM embeddings WHERE id = ANY(%s)",
                (delete_ids,),
            )
    logger.debug(
        f"Evicted {len(delete_ids)} embeddings for customer {customer_id} "
        f"(kept {MAX_EXEMPLARS_PER_CUSTOMER}, pose-diverse)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Analytics queries — use pgvector for KNN search
# ─────────────────────────────────────────────────────────────────────────────

def find_matching_person(
    conn,
    query_embedding: np.ndarray,
    top_k: int = 5,
) -> Optional[int]:
    """
    Find the closest customer to query_embedding using pgvector HNSW index.

    Used by analytics and dashboard endpoints — NOT used in the real-time
    pipeline (fast_match() handles that via the in-memory cache).

    Args:
        conn:            Read connection.
        query_embedding: (EMBEDDING_DIM,) float32 array.
        top_k:           Number of nearest neighbours to consider.

    Returns:
        customer_id of the best match, or None if no match above threshold.
    """
    emb_list = query_embedding.astype(np.float32).tolist()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT customer_id,
                   embedding <-> %s::vector AS distance
            FROM embeddings
            ORDER BY embedding <-> %s::vector
            LIMIT %s
            """,
            (emb_list, emb_list, top_k),
        )
        rows = cur.fetchall()

    if not rows:
        return None

    best = rows[0]
    if best["distance"] < settings.REID_THRESHOLD:
        return best["customer_id"]
    return None


def get_customer_analytics(conn, cam_id: int, since: float) -> list:
    """Return recent customer activity for a camera since a Unix timestamp."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.first_seen, c.last_seen, c.total_visits,
                   COUNT(e.id) AS embedding_count
            FROM customers c
            JOIN embeddings e ON e.customer_id = c.id
            WHERE e.camera_id = %s AND c.last_seen > %s
            GROUP BY c.id, c.first_seen, c.last_seen, c.total_visits
            ORDER BY c.last_seen DESC
            """,
            (cam_id, since),
        )
        return [dict(r) for r in cur.fetchall()]


def purge_old_embeddings(conn, days: int = 30) -> int:
    """Delete embeddings older than *days* days. Returns count deleted."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM embeddings WHERE timestamp < %s",
            (cutoff,),
        )
        deleted = cur.rowcount
    logger.info(f"Purged {deleted} embeddings older than {days} days")
    return deleted


# ─────────────────────────────────────────────────────────────────────────────
# Analytics retention
# ─────────────────────────────────────────────────────────────────────────────

def purge_old_detection_events(conn, days: int = 7) -> int:
    """Delete raw detection events older than *days* days."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute("DELETE FROM detection_events WHERE timestamp < %s", (cutoff,))
        deleted = cur.rowcount
    if deleted:
        logger.info(f"Purged {deleted} detection events older than {days} days")
    return deleted


def purge_old_analytics(conn, days: int = 30) -> int:
    """Delete aggregated analytics older than *days* days."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute("DELETE FROM analytics_hourly WHERE hour_bucket < %s", (cutoff,))
        deleted = cur.rowcount
    if deleted:
        logger.info(f"Purged {deleted} analytics_hourly rows older than {days} days")
    return deleted


def purge_old_zone_events(conn, days: int = 30) -> int:
    """Delete zone events older than *days* days."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute("DELETE FROM zone_events WHERE timestamp < %s", (cutoff,))
        deleted = cur.rowcount
    if deleted:
        logger.info(f"Purged {deleted} zone events older than {days} days")
    return deleted


# ─────────────────────────────────────────────────────────────────────────────
# Zone CRUD
# ─────────────────────────────────────────────────────────────────────────────

def get_zones_for_camera(conn, camera_id: int) -> list:
    """Return all zones for a camera."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, camera_id, name, polygon, zone_type, color,
                      COALESCE(zone_kind, 'general') AS zone_kind
               FROM zones WHERE camera_id = %s ORDER BY id""",
            (camera_id,),
        )
        return [dict(r) for r in cur.fetchall()]


def create_zone(conn, camera_id: int, name: str, polygon: list,
                zone_type: str = "area", color: str = "#4f8cff",
                zone_kind: str = "general") -> int:
    """Insert a new zone and return its id."""
    import json
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO zones (camera_id, name, polygon, zone_type, color,
                                  zone_kind, created_at)
               VALUES (%s, %s, %s::jsonb, %s, %s, %s, %s) RETURNING id""",
            (camera_id, name, json.dumps(polygon), zone_type, color,
             zone_kind, datetime.now().timestamp()),
        )
        return cur.fetchone()["id"]

def seed_entrance_line(conn, camera_id: int) -> int | None:
    """Create a default entrance counting line for a camera if it has none.

    Idempotent — safe to call on every registration and every app boot.
    Returns the new zone id, or None if a line zone already exists.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM zones WHERE camera_id = %s AND zone_type = 'line' LIMIT 1",
            (camera_id,),
        )
        if cur.fetchone() is not None:
            return None
        return create_zone(
            conn, camera_id,
            name="Entrance",
            polygon=[[0.2, 0.85], [0.8, 0.85]],  # horizontal, near frame bottom
            zone_type="line",
            color="#22c55e",                     # green = counting line (areas are blue)
            zone_kind="entry",
        )

def delete_zone(conn, zone_id: int) -> bool:
    """Delete a zone by id. Returns True if it existed."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM zones WHERE id = %s", (zone_id,))
        return cur.rowcount > 0


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Line-crossing (entry/exit) + conversion
# ─────────────────────────────────────────────────────────────────────────────

def record_line_crossing(
    conn,
    zone_id: int,
    camera_id: int,
    direction: str,
    timestamp: float,
    customer_id: int | None = None,
    tracker_id: int | None = None,
) -> int:
    """Persist one line crossing ('in' | 'out'). Returns the row id."""
    assert direction in ("in", "out"), f"bad direction: {direction!r}"
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO line_crossings
                 (zone_id, camera_id, customer_id, tracker_id, direction, timestamp)
               VALUES (%s, %s, %s, %s, %s, %s)
               RETURNING id""",
            (zone_id, camera_id, customer_id, tracker_id, direction, timestamp),
        )
        return cur.fetchone()["id"]


def get_entry_exit_counts(conn, user_id: int, days: int = 7,
                          cam_id: int | None = None,
                          zone_id: int | None = None,
                          today: bool = False) -> dict:
    """
    Entry/exit counts from line zones for the user's cameras.
    Optional cam_id/zone_id narrow the count to one camera or one
    counting line. today=True switches from a rolling window to
    since-local-midnight.
    Returns totals + per-day breakdown + net occupancy flow.
    """
    if today:
        cutoff = datetime.now().replace(
            hour=0, minute=0, second=0, microsecond=0).timestamp()
    else:
        cutoff = datetime.now().timestamp() - days * 86_400

    conds = ["cam.user_id = %s", "lc.timestamp > %s"]
    params = [user_id, cutoff]
    if cam_id is not None:
        conds.append("lc.camera_id = %s")
        params.append(cam_id)
    if zone_id is not None:
        conds.append("lc.zone_id = %s")
        params.append(zone_id)
    where = " AND ".join(conds)

    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT COUNT(*) FILTER (WHERE direction = 'in')  AS entries,
                       COUNT(*) FILTER (WHERE direction = 'out') AS exits
                FROM line_crossings lc
                JOIN cameras cam ON cam.id = lc.camera_id
                WHERE {where}""",
            tuple(params),
        )
        totals = dict(cur.fetchone() or {})

        cur.execute(
            f"""SELECT date_trunc('day', TO_TIMESTAMP(lc.timestamp)) AS day,
                       COUNT(*) FILTER (WHERE direction = 'in')  AS entries,
                       COUNT(*) FILTER (WHERE direction = 'out') AS exits
                FROM line_crossings lc
                JOIN cameras cam ON cam.id = lc.camera_id
                WHERE {where}
                GROUP BY day ORDER BY day""",
            tuple(params),
        )
        daily = [
            {"day": r["day"].isoformat() if hasattr(r["day"], "isoformat") else str(r["day"]),
             "entries": int(r["entries"]), "exits": int(r["exits"])}
            for r in cur.fetchall()
        ]

    entries = int(totals.get("entries") or 0)
    exits   = int(totals.get("exits")   or 0)
    return {
        "entries": entries,
        "exits": exits,
        "net": entries - exits,
        "daily": daily,
        "days": days,
    }


def get_conversion_funnel(conn, user_id: int, days: int = 7) -> dict:
    """
    Conversion proxy: of the people who entered (line crossing 'in'),
    how many reached a zone marked zone_kind='checkout'.

    Matched by customer_id when Re-ID has bound the track to a customer;
    unidentified visitors can't be funnel-matched and are reported separately.
    """
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        # Entries with a bound customer identity
        cur.execute(
            """SELECT COUNT(DISTINCT lc.customer_id) AS entered_identified
               FROM line_crossings lc
               JOIN cameras cam ON cam.id = lc.camera_id
               WHERE cam.user_id = %s AND lc.timestamp > %s
                 AND lc.direction = 'in' AND lc.customer_id IS NOT NULL""",
            (user_id, cutoff),
        )
        entered_identified = int((cur.fetchone() or {}).get("entered_identified") or 0)

        # Entries total (identified + not)
        cur.execute(
            """SELECT COUNT(*) AS entered_all
               FROM line_crossings lc
               JOIN cameras cam ON cam.id = lc.camera_id
               WHERE cam.user_id = %s AND lc.timestamp > %s
                 AND lc.direction = 'in'""",
            (user_id, cutoff),
        )
        entered_all = int((cur.fetchone() or {}).get("entered_all") or 0)

        # Identified customers who reached a checkout-kind zone
        cur.execute(
            """SELECT COUNT(DISTINCT ze.customer_id) AS reached_checkout
               FROM zone_events ze
               JOIN zones z  ON z.id = ze.zone_id
               JOIN cameras cam ON cam.id = ze.camera_id
               WHERE cam.user_id = %s AND ze.timestamp > %s
                 AND z.zone_kind = 'checkout'
                 AND ze.customer_id IS NOT NULL""",
            (user_id, cutoff),
        )
        reached_checkout = int((cur.fetchone() or {}).get("reached_checkout") or 0)

    rate = (reached_checkout / entered_identified) if entered_identified > 0 else 0.0
    return {
        "entered_all":         entered_all,
        "entered_identified":  entered_identified,
        "reached_checkout":    reached_checkout,
        "conversion_rate":     round(rate, 4),
        "days":                days,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Visits (per-customer journey)
# ─────────────────────────────────────────────────────────────────────────────
        
def open_or_extend_visit(
    conn,
    customer_id: int,
    camera_id: int,
    now: float,
    visit_gap_sec: float = 600.0,
) -> tuple[int, bool]:
    """
    Called on every customer sighting from db_writer. If the customer has an
    open visit ON THIS CAMERA, extend it. Otherwise close any stale open
    visit for this camera and open a new one.

    camera_id is part of the open-visit query: a customer seen on two cameras
    is two visits, not one shared row. Without this, per-camera visit stats
    and durations are wrong.

    Returns (visit_id, is_new_visit).
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, entry_ts FROM visits "
            "WHERE customer_id = %s AND camera_id = %s AND exit_ts IS NULL "
            "ORDER BY entry_ts DESC LIMIT 1",
            (customer_id, camera_id),
        )
        open_visit = cur.fetchone()

        if open_visit is not None:
            cur.execute(
                """UPDATE visits
                   SET exit_ts = %s, duration_sec = %s - entry_ts,
                       total_detections = total_detections + 1
                   WHERE id = %s""",
                (now, now, open_visit["id"]),
            )
            return open_visit["id"], False

        # No open visit on this camera — was the last one recent? If within
        # the gap, the customer never really left (tracker glitch); reopen it.
        cur.execute(
            "SELECT id, exit_ts, total_detections FROM visits "
            "WHERE customer_id = %s AND camera_id = %s "
            "ORDER BY entry_ts DESC LIMIT 1",
            (customer_id, camera_id),
        )
        last = cur.fetchone()
        if (last is not None and last["exit_ts"] is not None
                and now - last["exit_ts"] < visit_gap_sec):
            cur.execute(
                """UPDATE visits
                   SET exit_ts = %s, duration_sec = %s - entry_ts,
                       total_detections = total_detections + 1
                   WHERE id = %s""",
                (now, now, last["id"]),
            )
            return last["id"], False

        cur.execute(
            """INSERT INTO visits (customer_id, camera_id, entry_ts, exit_ts,
                                   duration_sec, total_detections)
               VALUES (%s, %s, %s, %s, 0, 1) RETURNING id""",
            (customer_id, camera_id, now, now),
        )
        return cur.fetchone()["id"], True
        

def close_stale_visits(conn, stale_after_sec: float = 1800.0) -> int:
    """
    Housekeeping: close open visits whose customer hasn't been seen for
    `stale_after_sec`. Called by the analytics writer hourly. Returns the
    number of visits closed.
    """
    cutoff = datetime.now().timestamp() - stale_after_sec
    with conn.cursor() as cur:
        cur.execute(
            """UPDATE visits v
               SET exit_ts = %s, duration_sec = %s - v.entry_ts
               WHERE v.exit_ts IS NULL
                 AND v.entry_ts < %s
                 AND EXISTS (
                     SELECT 1 FROM embeddings e
                     WHERE e.customer_id = v.customer_id
                       AND e.camera_id   = v.camera_id
                       AND e.timestamp   < %s
                 )""",
            (cutoff, cutoff, cutoff, cutoff),
        )
        closed = cur.rowcount
    return closed


def get_visit_timeline(conn, user_id: int, customer_id: int, limit: int = 30) -> list[dict]:
    """Per-visit timeline for one customer (user-scoped)."""
    with conn.cursor() as cur:
        # Ownership: the customer must have been seen on one of the user's
        # cameras via embeddings OR detections (visits reference both paths).
        cur.execute(
            """SELECT 1 WHERE EXISTS (
                   SELECT 1 FROM embeddings e
                   JOIN cameras cam ON cam.id = e.camera_id
                   WHERE e.customer_id = %s AND cam.user_id = %s
               ) OR EXISTS (
                   SELECT 1 FROM detection_events de
                   JOIN cameras cam ON cam.id = de.camera_id
                   WHERE de.customer_id = %s AND cam.user_id = %s
               ) OR EXISTS (
                   SELECT 1 FROM visits v
                   JOIN cameras cam ON cam.id = v.camera_id
                   WHERE v.customer_id = %s AND cam.user_id = %s
               ) LIMIT 1""",
            (customer_id, user_id, customer_id, user_id, customer_id, user_id),
        )
        if cur.fetchone() is None:
            return []
        cur.execute(
            """SELECT id, camera_id, entry_ts, exit_ts, duration_sec,
                      zones_visited, total_detections
               FROM visits
               WHERE customer_id = %s
               ORDER BY entry_ts DESC
               LIMIT %s""",
            (customer_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]


def get_visit_stats(conn, user_id: int, days: int = 30) -> dict:
    """
    Aggregate visit analytics across the user's cameras:
      - total_visits, avg_duration, median-ish duration buckets
      - bounce_rate: visits < 30s (walk-in-and-out)
      - unique visitors with >= 2 visits in window
    """
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute(
            """SELECT COUNT(*)                                            AS total_visits,
                      AVG(v.duration_sec)                                 AS avg_duration,
                      COUNT(*) FILTER (WHERE v.duration_sec < 30)         AS bounces,
                      COUNT(DISTINCT v.customer_id)                       AS unique_visitors,
                      COUNT(*) FILTER (WHERE v.duration_sec >= 600)       AS long_visits
               FROM visits v
               WHERE v.entry_ts > %s
                 AND v.customer_id IN (
                     SELECT e.customer_id FROM embeddings e
                     JOIN cameras cam ON cam.id = e.camera_id
                     WHERE cam.user_id = %s)""",
            (cutoff, user_id),
        )
        row = dict(cur.fetchone() or {})

    total   = int(row.get("total_visits") or 0)
    bounces = int(row.get("bounces") or 0)
    return {
        "total_visits":   total,
        "avg_duration":   round(float(row.get("avg_duration") or 0), 1),
        "bounce_rate":    round(bounces / total, 4) if total > 0 else 0.0,
        "unique_visitors": int(row.get("unique_visitors") or 0),
        "long_visits_10m": int(row.get("long_visits") or 0),
        "days":           days,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Analytics queries (implementing the stubs in analysis.py)
# ─────────────────────────────────────────────────────────────────────────────

def get_footfall(conn, camera_id: int, interval: str = "hour", days: int = 7) -> list:
    """Time-bucketed footfall counts from analytics_hourly."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute(
            """SELECT hour_bucket, unique_visitors, total_detections
               FROM analytics_hourly
               WHERE camera_id = %s AND hour_bucket > %s
               ORDER BY hour_bucket""",
            (camera_id, cutoff),
        )
        return [dict(r) for r in cur.fetchall()]


def get_peak_hours(conn, camera_id: int) -> list:
    """Aggregate hourly visitors into a 7x24 grid (day-of-week x hour)."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT EXTRACT(DOW FROM TO_TIMESTAMP(hour_bucket)) AS dow,
                      EXTRACT(HOUR FROM TO_TIMESTAMP(hour_bucket)) AS hour,
                      SUM(unique_visitors) AS total
               FROM analytics_hourly
               WHERE camera_id = %s
               GROUP BY dow, hour
               ORDER BY dow, hour""",
            (camera_id,),
        )
        return [dict(r) for r in cur.fetchall()]


def get_zone_stats(conn, camera_id: int) -> list:
    """Per-zone entry/exit/dwell metrics."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT z.id, z.name, z.zone_type, z.color,
                      COUNT(ze.id) FILTER (WHERE ze.event_type='enter') AS entries,
                      COUNT(ze.id) FILTER (WHERE ze.event_type='exit') AS exits,
                      AVG(ze.dwell_seconds) FILTER (WHERE ze.event_type='exit') AS avg_dwell,
                      COUNT(DISTINCT ze.customer_id) AS unique_visitors
               FROM zones z
               LEFT JOIN zone_events ze ON ze.zone_id = z.id
               WHERE z.camera_id = %s
               GROUP BY z.id, z.name, z.zone_type, z.color
               ORDER BY z.id""",
            (camera_id,),
        )
        return [dict(r) for r in cur.fetchall()]


def get_repeat_visitors(conn, camera_id: int, days: int = 30) -> dict:
    """New vs return visitor counts."""
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute(
            """SELECT
                 COUNT(DISTINCT e.customer_id) FILTER (WHERE c.total_visits = 1) AS new_visitors,
                 COUNT(DISTINCT e.customer_id) FILTER (WHERE c.total_visits > 1) AS return_visitors
               FROM embeddings e
               JOIN customers c ON c.id = e.customer_id
               WHERE e.camera_id = %s AND e.timestamp > %s""",
            (camera_id, cutoff),
        )
        row = cur.fetchone()
        return dict(row) if row else {"new_visitors": 0, "return_visitors": 0}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Shopkeeper Analytics Panel
# ─────────────────────────────────────────────────────────────────────────────

def get_vip_customers(conn, user_id: int, limit: int = 10, days: int = 90) -> list:
    """
    Top N most-frequent customers for this user (across all their cameras),
    ranked by total_visits, then by recency (most recent first).

    Customers with only one visit and old (older than `days`) are filtered out
    so the panel shows real repeat customers, not one-time visitors.
    """
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        cur.execute(
            """SELECT c.id            AS customer_id,
                      c.total_visits,
                      c.first_seen,
                      c.last_seen,
                      (c.last_seen - c.first_seen) AS lifetime_seconds,
                      COUNT(DISTINCT e.camera_id) AS cameras_seen,
                      COUNT(e.id) AS exemplars_stored
               FROM customers c
               LEFT JOIN embeddings e ON e.customer_id = c.id
               WHERE c.total_visits > 1
                 AND c.last_seen  > %s
                 AND EXISTS (SELECT 1 FROM embeddings e2
                              JOIN cameras cam ON cam.id = e2.camera_id
                              WHERE e2.customer_id = c.id AND cam.user_id = %s)
               GROUP BY c.id
               ORDER BY c.total_visits DESC, c.last_seen DESC
               LIMIT %s""",
            (cutoff, user_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]


def get_loyalty_metrics(conn, user_id: int, days: int = 30) -> dict:
    """
    Loyalty KPIs for the shopkeeper dashboard:
      - unique_customers_seen: how many distinct people showed up
      - new_visitors: first time we ever saw them
      - return_visitors: seen before, came back
      - retention_rate: return / unique (the headline loyalty metric)
      - avg_visits_per_customer: how often regulars return
      - avg_days_between_visits: loyalty cadence
    """
    cutoff = datetime.now().timestamp() - days * 86_400
    with conn.cursor() as cur:
        # Single-pass aggregate over the embeddings table (already has camera_id
        # for user-scoped filtering) — this is the source of truth for "who
        # was here in this window".
        cur.execute(
            """SELECT
                 COUNT(DISTINCT e.customer_id)                                       AS unique_customers,
                 COUNT(DISTINCT e.customer_id) FILTER (WHERE c.total_visits = 1)   AS new_visitors,
                 COUNT(DISTINCT e.customer_id) FILTER (WHERE c.total_visits  > 1)  AS return_visitors,
                 AVG(c.total_visits) FILTER (WHERE c.total_visits > 1)             AS avg_visits_returners
               FROM embeddings e
               JOIN customers c ON c.id = e.customer_id
               JOIN cameras   cam ON cam.id = e.camera_id
               WHERE cam.user_id = %s AND e.timestamp > %s""",
            (user_id, cutoff),
        )
        row = cur.fetchone() or {}
        unique   = int(row.get("unique_customers")   or 0)
        new      = int(row.get("new_visitors")       or 0)
        ret      = int(row.get("return_visitors")    or 0)
        avg_ret  = float(row.get("avg_visits_returners") or 0.0)

        # Average days between visits: derived from first/last + total_visits.
        # c.first_seen / c.last_seen are unix-epoch DOUBLE PRECISION — the
        # difference is also a double (seconds), so we compute the average in
        # SQL and convert to days there too.
        cur.execute(
            """SELECT
                 AVG((c.last_seen - c.first_seen) / NULLIF(c.total_visits - 1, 0)) / 86400.0
                 AS avg_days_between
               FROM customers c
               WHERE c.total_visits > 1
                 AND EXISTS (SELECT 1 FROM embeddings e
                              JOIN cameras cam ON cam.id = e.camera_id
                              WHERE e.customer_id = c.id AND cam.user_id = %s)""",
            (user_id,),
        )
        r2 = cur.fetchone() or {}
        avg_days = float(r2.get("avg_days_between") or 0.0)

        retention = (ret / unique) if unique > 0 else 0.0
        return {
            "unique_customers":       unique,
            "new_visitors":           new,
            "return_visitors":        ret,
            "retention_rate":         round(retention, 4),
            "avg_visits_returners":   round(avg_ret, 2),
            "avg_days_between_visits": round(avg_days, 2),
        }


def get_customer_detail(conn, user_id: int, customer_id: int) -> dict | None:
    """
    Customer 360 — single identity, full stats, scoped to the calling user
    (a customer only "exists" for this user if they were seen on one of the
    user's cameras; prevents cross-tenant data leaks).
    """
    with conn.cursor() as cur:
        # Confirm ownership first
        cur.execute(
            """SELECT COUNT(DISTINCT e.id) AS n
               FROM embeddings e
               JOIN cameras cam ON cam.id = e.camera_id
               WHERE e.customer_id = %s AND cam.user_id = %s""",
            (customer_id, user_id),
        )
        own = cur.fetchone()
        if not own or int(own["n"]) == 0:
            return None

        # Per-camera breakdown + first/last/visits
        cur.execute(
            """SELECT
                 c.id            AS customer_id,
                 c.first_seen,
                 c.last_seen,
                 c.total_visits,
                 (c.last_seen - c.first_seen) AS lifetime_seconds,
                 COUNT(DISTINCT e.camera_id)                      AS cameras_seen,
                 COUNT(e.id)                                       AS exemplars_stored
               FROM customers c
               LEFT JOIN embeddings e ON e.customer_id = c.id
               WHERE c.id = %s
               GROUP BY c.id""",
            (customer_id,),
        )
        base = dict(cur.fetchone())

        # Which cameras has this customer been seen on
        cur.execute(
            """SELECT cam.id, cam.name, MIN(e.timestamp) AS first_on_cam,
                      MAX(e.timestamp) AS last_on_cam,
                      COUNT(e.id) AS n_embeddings
               FROM embeddings e
               JOIN cameras cam ON cam.id = e.camera_id
               WHERE e.customer_id = %s AND cam.user_id = %s
               GROUP BY cam.id, cam.name
               ORDER BY first_on_cam""",
            (customer_id, user_id),
        )
        base["cameras"] = [dict(r) for r in cur.fetchall()]

        # Recent visit timeline (last 30 detection timestamps grouped per session)
        # Sessions: gap > 10min between consecutive detections = new visit.
        cur.execute(
            """SELECT timestamp, camera_id
               FROM detection_events
               WHERE customer_id = %s AND camera_id IN
                 (SELECT id FROM cameras WHERE user_id = %s)
               ORDER BY timestamp DESC
               LIMIT 500""",
            (customer_id, user_id),
        )
        rows = list(cur.fetchall())
        sessions: list[dict] = []
        if rows:
            cur_session = {"start": rows[0]["timestamp"], "end": rows[0]["timestamp"],
                           "frames": 1, "camera_id": rows[0]["camera_id"]}
            for r in rows[1:]:
                if cur_session["end"] - r["timestamp"] > 600:  # 10min gap
                    sessions.append(cur_session)
                    cur_session = {"start": r["timestamp"], "end": r["timestamp"],
                                   "frames": 1, "camera_id": r["camera_id"]}
                else:
                    cur_session["start"] = r["timestamp"]
                    cur_session["frames"] += 1
            sessions.append(cur_session)
        base["recent_sessions"] = sessions[:20]  # cap
        return base


def get_live_state(conn, user_id: int, active_window_sec: int = 120) -> dict:
    """
    Live shop state — what's happening right now:
      - unique_tracked_now: distinct people seen in the last `active_window_sec`
      - identified_now:     of those, how many have a customer_id bound
      - unknown_now:        unidentified (e.g. far-away, low conf, transient)
      - distinct_customers_today: people who have been identified today
    """
    now = datetime.now().timestamp()
    cutoff_active = now - active_window_sec
    # "Today" window: from 00:00 local time
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    with conn.cursor() as cur:
        cur.execute(
            """SELECT
                 COUNT(DISTINCT de.tracker_id) AS unique_tracked,
                 COUNT(DISTINCT de.customer_id) FILTER (WHERE de.customer_id IS NOT NULL) AS identified
               FROM detection_events de
               JOIN cameras cam ON cam.id = de.camera_id
               WHERE cam.user_id = %s AND de.timestamp > %s""",
            (user_id, cutoff_active),
        )
        r = cur.fetchone() or {}
        unique_tracked = int(r.get("unique_tracked") or 0)
        identified     = int(r.get("identified")      or 0)

        cur.execute(
            """SELECT COUNT(DISTINCT de.customer_id) AS n
               FROM detection_events de
               JOIN cameras cam ON cam.id = de.camera_id
               WHERE cam.user_id = %s
                 AND de.timestamp > %s
                 AND de.customer_id IS NOT NULL""",
            (user_id, today_start),
        )
        r2 = cur.fetchone() or {}
        distinct_today = int(r2.get("n") or 0)

    return {
        "unique_tracked_now":      unique_tracked,
        "identified_now":          identified,
        "unknown_now":             max(unique_tracked - identified, 0),
        "distinct_customers_today": distinct_today,
        "active_window_sec":       active_window_sec,
    }


def min_distance_to_customer(
    conn,
    customer_id:     int,
    query_embedding: np.ndarray,
) -> float:
    """
    Minimum cosine distance between query_embedding and all stored exemplars
    for customer_id, using pgvector — for analytics use only.
    """
    emb_list = query_embedding.astype(np.float32).tolist()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT MIN(embedding <-> %s::vector) AS min_dist
            FROM embeddings
            WHERE customer_id = %s
            """,
            (emb_list, customer_id),
        )
        row = cur.fetchone()
    return float(row["min_dist"]) if row and row["min_dist"] is not None else float("inf")


# ─────────────────────────────────────────────────────────────────────────────
# Telegram report helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_summary_report(conn, camera_id: int) -> dict:
    """Build summary dict for Telegram daily/weekly reports."""
    import time as _time
    from datetime import datetime
    now = _time.time()
    # Use LOCAL timezone for "today" boundary, not UTC
    local_now = datetime.now()
    local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    today_start = local_midnight.timestamp()
    week_start = today_start - 7 * 86400

    with conn.cursor() as cur:
        cur.execute("""
            SELECT COALESCE(SUM(unique_visitors), 0) AS visitors,
                   COALESCE(SUM(total_detections), 0) AS detections
            FROM analytics_hourly
            WHERE camera_id = %s AND hour_bucket >= %s
        """, (camera_id, today_start))
        today = dict(cur.fetchone())

        # Fallback: if analytics_hourly has no today data, count from detection_events
        if today["visitors"] == 0:
            cur.execute("""
                SELECT COUNT(DISTINCT tracker_id) AS visitors,
                       COUNT(*) AS detections
                FROM detection_events
                WHERE camera_id = %s AND timestamp >= %s
            """, (camera_id, today_start))
            fallback = dict(cur.fetchone())
            if fallback["visitors"] > 0:
                today = fallback

        cur.execute("""
            SELECT COUNT(DISTINCT tracker_id) AS cnt
            FROM detection_events
            WHERE camera_id = %s AND timestamp > %s
        """, (camera_id, now - 300))
        active_now = cur.fetchone()["cnt"]

        cur.execute("""
            SELECT COALESCE(SUM(unique_visitors), 0) AS visitors,
                   COALESCE(SUM(total_detections), 0) AS detections,
                   COALESCE(AVG(avg_dwell_secs), 0) AS avg_dwell,
                   COALESCE(MAX(peak_occupancy), 0) AS max_occupancy
            FROM analytics_hourly
            WHERE camera_id = %s AND hour_bucket >= %s
        """, (camera_id, week_start))
        week = dict(cur.fetchone())

    return {
        "today": today,
        "week": week,
        "active_now": active_now,
        "zones": get_zone_stats(conn, camera_id),
        "peak_hours": get_peak_hours(conn, camera_id),
    }


def get_all_cameras(conn) -> list:
    """Return all cameras with IDs and names."""
    with conn.cursor() as cur:
        cur.execute("SELECT id, name FROM cameras ORDER BY id")
        return [dict(r) for r in cur.fetchall()]


def get_multi_camera_summary(conn) -> dict:
    """Build per-camera + totals summary for Telegram reports.

    Returns:
        {
            "cameras": [{"id", "name", "today", "week", "active_now", "zones"}, ...],
            "totals": {"today": {...}, "week": {...}, "active_now": int}
        }
    """
    cameras = get_all_cameras(conn)
    if not cameras:
        return {"cameras": [], "totals": {"today": {}, "week": {}, "active_now": 0}}

    result_cameras = []
    totals_today = {"visitors": 0, "detections": 0}
    totals_week = {"visitors": 0, "detections": 0, "avg_dwell": 0, "max_occupancy": 0}
    total_active = 0
    week_count = 0

    for cam in cameras:
        summary = get_summary_report(conn, cam["id"])
        result_cameras.append({
            "id": cam["id"],
            "name": cam["name"],
            "today": summary.get("today", {}),
            "week": summary.get("week", {}),
            "active_now": summary.get("active_now", 0),
            "zones": summary.get("zones", []),
        })
        totals_today["visitors"] += summary.get("today", {}).get("visitors", 0) or 0
        totals_today["detections"] += summary.get("today", {}).get("detections", 0) or 0
        totals_week["visitors"] += summary.get("week", {}).get("visitors", 0) or 0
        totals_week["detections"] += summary.get("week", {}).get("detections", 0) or 0
        totals_week["max_occupancy"] = max(
            totals_week["max_occupancy"],
            summary.get("week", {}).get("max_occupancy", 0) or 0,
        )
        avg_d = summary.get("week", {}).get("avg_dwell", 0) or 0
        if avg_d > 0:
            totals_week["avg_dwell"] += avg_d
            week_count += 1
        total_active += summary.get("active_now", 0) or 0

    if week_count > 0:
        totals_week["avg_dwell"] = totals_week["avg_dwell"] / week_count

    return {
        "cameras": result_cameras,
        "totals": {"today": totals_today, "week": totals_week, "active_now": total_active},
    }


def get_heatmap_history(conn, camera_id: int, hours: int = 24) -> list:
    """Get detection center points for heatmap generation."""
    import time as _time
    cutoff = _time.time() - hours * 3600
    with conn.cursor() as cur:
        cur.execute("""
            SELECT center_x, center_y, COUNT(*) AS weight
            FROM detection_events
            WHERE camera_id = %s AND timestamp > %s
              AND center_x IS NOT NULL AND center_y IS NOT NULL
            GROUP BY center_x, center_y
        """, (camera_id, cutoff))
        return [dict(r) for r in cur.fetchall()]


# ─────────────────────────────────────────────────────────────────────────────
# Archive & Nightly Merge
#
# Customers not seen for ARCHIVE_INACTIVE_SECONDS are marked archived_at.
# Their embeddings are kept in the DB but excluded from fast_match queries.
# A nightly script (scripts/nightly_merge.py) loads archived customers,
# computes pairwise distances, and merges duplicates into a single identity.
# ─────────────────────────────────────────────────────────────────────────────

ARCHIVE_INACTIVE_SECONDS = 3600  # 1 hour


def archive_stale_customers(conn, inactive_seconds: float = ARCHIVE_INACTIVE_SECONDS) -> int:
    """
    Mark customers as archived if not seen within inactive_seconds.
    Also updates the in-memory EmbeddingCache so fast_match stops matching them.
    Returns the number of newly archived customers.
    """
    import time as _time
    cutoff = _time.time() - inactive_seconds
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE customers
            SET archived_at = NOW()
            WHERE archived_at IS NULL
              AND last_seen < %s
              AND id IN (
                  SELECT customer_id FROM embeddings
                  GROUP BY customer_id
                  HAVING MAX(timestamp) < %s
              )
            RETURNING id
        """, (cutoff, cutoff))
        archived = cur.fetchall()
        # Mark archived in the in-memory cache too
        for row in archived:
            embedding_cache.mark_archived(row["id"])
        return len(archived)


def get_archived_customers(conn, limit: int = 1000) -> list[dict]:
    """
    Return archived customers with their centroid embeddings for nightly merge.
    Each dict has: id, first_seen, last_seen, total_visits, centroid (list[float]).
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                c.id,
                c.first_seen,
                c.last_seen,
                c.total_visits,
                (
                    SELECT AVG(e.embedding)::vector
                    FROM embeddings e
                    WHERE e.customer_id = c.id
                ) AS centroid
            FROM customers c
            WHERE c.archived_at IS NOT NULL
            ORDER BY c.archived_at DESC
            LIMIT %s
        """, (limit,))
        rows = cur.fetchall()
        result = []
        for r in rows:
            if r["centroid"] is not None:
                result.append({
                    "id": r["id"],
                    "first_seen": r["first_seen"],
                    "last_seen": r["last_seen"],
                    "total_visits": r["total_visits"],
                    "centroid": np.array(r["centroid"], dtype=np.float32),
                })
        return result


def merge_archived_customers(
    conn,
    keep_id: int,
    merge_id: int,
) -> bool:
    """
    Merge merge_id into keep_id: move embeddings, visits, detection_events.
    Sets merged_at on merge_id to prevent re-processing.
    Returns True on success.
    """
    with conn.cursor() as cur:
        # Move embeddings
        cur.execute("""
            UPDATE embeddings SET customer_id = %s WHERE customer_id = %s
        """, (keep_id, merge_id))

        # Update visit counts
        cur.execute("""
            UPDATE customers
            SET total_visits = total_visits + (
                SELECT COALESCE(SUM(v.visit_count), 0)
                FROM visits v WHERE v.customer_id = %s
            )
            WHERE id = %s
        """, (merge_id, keep_id))

        # Move visit records
        cur.execute("""
            UPDATE visits SET customer_id = %s WHERE customer_id = %s
        """, (keep_id, merge_id))

        # Move detection events
        cur.execute("""
            UPDATE detection_events SET customer_id = %s WHERE customer_id = %s
        """, (keep_id, merge_id))

        # Update keep_id's last_seen to the later of the two
        cur.execute("""
            UPDATE customers
            SET last_seen = GREATEST(last_seen, (
                SELECT last_seen FROM customers WHERE id = %s
            ))
            WHERE id = %s
        """, (merge_id, keep_id))

        # Delete the merged customer (cascades to any remaining references)
        cur.execute("DELETE FROM customers WHERE id = %s", (merge_id,))

        return True