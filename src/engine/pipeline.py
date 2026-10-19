import os
import cv2
import time
import queue
import psutil
import numpy as np
import supervision as sv
from loguru import logger
from collections import defaultdict
from src.core.config import settings
from src.vision.factory import get_detector
from src.vision.utils import create_session, preprocess_crop
from src.engine.heatmap import HeatmapAccumulator
from src.engine.overlay import draw_hud, draw_debug_hud, LOITER_COLOR_HEX, UNIDENTIFIED_COLOR_HEX
from src.engine.shm_utils import frame_view, _letterbox_transform, _write_frame_to_slot_letterboxed,_write_frame_to_slot,_render_transform


# fast_min_dist_to_customer is called inside db_writer, not pipeline
from multiprocessing import shared_memory
import colorsys


# Per-customer visit-count cache for the client-view label. Refreshed from
# db_writer replies (visit) and local state (dwell). Keyed by customer_id —
# NOT tracker_id — so it survives tracker switches within a visit.
_customer_visits: dict[int, int] = {}

# Stable per-customer color: same person = same color across ALL cameras,
# sessions, and tracker id switches. Tracker-based coloring re-rolls every
# time ByteTrack loses a person (occlusion/bend), which reads as "broken" to
# a buyer. Hashing the DB customer_id makes color an identity signal.
def _customer_color_hex(customer_id: int, golden_angle: float =137.508) -> str:
    hue = (int(customer_id) * golden_angle % 360) /360         # → 0.0–1.0
    r, g, b = colorsys.hsv_to_rgb(hue, s=0.65, v=0.95)         # → floats 0–1
    r, g, b = (int(round(c * 255)) for c in (r, g, b))         # → ints 0–255
    return f"#{r:02X}{g:02X}{b:02X}"                           # → "#7FBF4D"

# settings.PERSON_CLASS_ID = 0  # single source of truth — used both where embedder_worker
                      # filters+tracks, and as process_frame's default
SKIP_FRAME = (None, None, None, None)


#####################3.2 Loitering detection
def check_loitering(tracker_id,
                    current_time,
                    centroid,
                    track_positions,
                    loiter_threshold_pixels = 50,
                    loiter_time_threshold = 10.0):
    positions = track_positions[tracker_id]
    # remove old entries older than loiter_time_threshold
    while positions and positions[0][0] < current_time - loiter_time_threshold:
        positions.pop(0)
    positions.append((current_time, centroid))
    
    if len(positions) >= 2:
        first_pos = positions[0][1]
        displacement = np.linalg.norm(np.array(centroid) - np.array(first_pos))
        duration = current_time - positions[0][0]
        if displacement < loiter_threshold_pixels and duration >= loiter_time_threshold:
            return True
    return False    

def normal_detections_subset(dets: sv.Detections, idxs: list[int]) -> sv.Detections:
    """Return a copy of `dets` containing only the given indices (preserves
    tracker_id so TraceAnnotator draws each person's own trail)."""
    sub = dets[np.array(idxs, dtype=int)]
    return sub
# ─────────────────────────────────────────────────────────────────────────────
# CROP DUMP (Step 1 — Re-ID debugging)

# Saves the exact person crops that go to the embedding model so you can SEE
# what OSNet receives when an ID churn happens (person bends, turns, etc).

# Layout:  CROP_DUMP_DIR/cam{N}/tracker_{tid}/{frame}_{cust}_{dist}.jpg
#   - frame counter in the name → chronological order per track
#   - customer_id (or 'none') → shows which identity the system believed
#   - match distance → how close the embedding was at that moment

# Frequency: every CROP_DUMP_EVERY_N frames per track + ALWAYS on identity
# change (track rebind / new customer). Capped per track to protect disk.
# ─────────────────────────────────────────────────────────────────────────────
def _dump_crops(cam_id, frame, crop_meta_list, dump_dir,
                track_to_customer, frame_num, every_n, max_per_track,
                counts, identity_changed=None, track_dist=None
):
    """
    Save person crops for debugging.

    Args:
        frame: full BGR frame (native inference resolution).
        crop_meta_list: [(crop_box, center, bw, bh, tracker_id, conf), ...]
        identity_changed: optional set of tracker_ids whose customer binding
            changed this frame — those always get saved regardless of every_n.
        track_dist: optional dict {tracker_id: float} — match distance used
            when the tracker last bound to its customer (NaN if unknown).
    """
    try:
        for crop_box, center, bbox_w, bbox_h, tracker_id, conf in crop_meta_list:
            x1, y1, x2, y2 = [int(v) for v in crop_box]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue

            tid = int(tracker_id)
            key = (cam_id, tid)
            saved = counts.get(key, 0)

            is_identity_change = bool(identity_changed and tid in identity_changed)
            if not is_identity_change and (frame_num % every_n) != 0:
                continue
            if saved >= max_per_track and not is_identity_change:
                continue

            track_dir = os.path.join(dump_dir, f"cam{cam_id}", f"tracker_{tid}")
            os.makedirs(track_dir, exist_ok=True)

            cust = track_to_customer.get(tracker_id)
            cust_str = f"cust{cust}" if cust is not None else "none"
            dist = (track_dist or {}).get(tracker_id, float("nan"))
            dist_str = f"d{dist:.3f}" if dist == dist else "d-nan"  # NaN-safe
            ts = time.strftime("%H%M%S")
            fname = f"f{frame_num:06d}_{cust_str}_{dist_str}_{ts}_{saved:03d}.jpg"

            path = os.path.join(track_dir, fname)
            # Save the RAW crop (what OSNet sees pre-resize) — full detail
            cv2.imwrite(path, crop)
            counts[key] = saved + 1

            # Rotate: if way over cap, delete oldest (identity-change shots
            # may push past cap slightly — acceptable for a debug feature)
            if counts[key] > max_per_track * 2:
                files = sorted(
                    f for f in os.listdir(track_dir) if f.endswith(".jpg"))
                for old in files[:len(files) - max_per_track]:
                    try:
                        os.remove(os.path.join(track_dir, old))
                    except OSError:
                        pass
                counts[key] = max_per_track
    except Exception as e:
        logger.warning(f"crop dump failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# SHARED EMBEDDING WORKER
#
# Single process that owns ONE OSNet session for ALL cameras.
# Each embedder_worker sends crops here, gets embeddings back.
# This eliminates the per-camera ONNX session that was causing OOM crashes.
# ─────────────────────────────────────────────────────────────────────────────
def shared_embedder_worker(
    embed_input_queue,    # mp.Queue: (request_id, cam_id, crops_onnx, crop_meta)
    embed_output_queues,  # dict[cam_id -> mp.Queue]: results back to each embedder
    stop_event,
):
    """
    Single process that owns ONE OSNet session for ALL cameras.
    Receives crops from all embedder_workers, runs batched inference,
    routes embeddings back to each camera's embedder_worker.
    """
    pin_process([4,5])
    logger.info("shared_embedder_worker starting, loading OSNet session...")
    try:
        # Resolve the Re-ID model through model_resolver: prefers a local
        # ReID-trained OSNet (models/osnet/*.onnx), errors with clear
        # instructions if only the useless ImageNet model is present.
        from src.vision.model_resolver import _resolve_reid_model_path
        reid_model_path = _resolve_reid_model_path()
        embedder_session = create_session(reid_model_path, num_threads=2)
    except Exception as e:
        logger.critical(f"shared_embedder_worker CRASHED loading OSNet: {e}", exc_info=True)
        raise  # let the process die visibly rather than silently
    logger.info(f"Shared embedding worker started | model={reid_model_path}")

    while not stop_event.is_set():
        try:
            request_id, cam_id, crops_onnx, crop_meta = embed_input_queue.get(timeout=0.1)
            logger.info(f"Shared embedder: received {len(crops_onnx)} crops from cam {cam_id}")
        except queue.Empty:
            continue

        if request_id is None:
            break  # shutdown signal

        
        if crops_onnx:
            try:
                batch = np.stack(crops_onnx, axis=0)   # (N, 3, 256, 128) instead of N separate (1, 3, 256, 128) calls
                embeddings = embedder_session.run(None, {"input": batch})[0]
                logger.info(f"Shared embedder: inferred {len(embeddings)} embeddings for cam {cam_id}")
            except Exception as e:
                logger.error(f"Shared embedder inference failed for cam {cam_id}: {e}", exc_info=True)
                embeddings = np.array([])
        else:
            embeddings = np.array([])

        # Send results back to the requesting camera's embedder
        try:
            embed_output_queues[cam_id].put_nowait((request_id, embeddings, crop_meta))
        except Exception as e:
            logger.warning(f"Embed output queue error for camera {cam_id}: {e}")
            continue

    logger.info("Shared embedding worker stopped")

# ─────────────────────────────────────────────────────────────────────────
# CLIENT-FACING OVERLAY CONFIG
#
# SHOW_DEBUG_INFO=False renders the clean, branded overlay meant for
# clients/demos: no tracker ids, no confidence scores, no raw FPS counter,
# no customer db ids on screen.
#
# SHOW_DEBUG_INFO=True renders the dev/ops view instead: tracker id +
# confidence + customer id + live per-track dwell seconds on every box, plus
# a stats panel (raw FPS, people in frame, cumulative unique visitors,
# active loitering count).
#
# Driven by settings so you can run a dev instance and a client-demo
# instance side by side without editing code — add
# `SHOW_DEBUG_OVERLAY: bool = False` to your Settings class and set
# SHOW_DEBUG_OVERLAY=true in that instance's env/.env. Falls back to the
# clean client view if the setting doesn't exist yet.
# ─────────────────────────────────────────────────────────────────────────

# SHOW_DEBUG_INFO = getattr(settings, "SHOW_DEBUG_OVERLAY", False)

#######################$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
SHOW_DEBUG_INFO = settings.SHOW_DEBUG_OVERLAY

# ── Track lifecycle helpers (used by process_frame) ──────────────────────────
HANDOFF_WINDOW = 3.0    # seconds - a bend or brief occlusion
HANDOFF_RADIUS = 120.0  # px (inference resolution) - new track must appear near the dead one


def _release_dead_trackers(active_tids, track_to_customer, last_pos, track_dist,
                           dead_registry, now_ts):
    """
    Single pass over every tracker id we still hold state for. For each tracker
    that is no longer active: read its last position FIRST, record it in
    dead_registry (only if it had a customer), then drop ALL its state.
    Finally expire registry entries older than HANDOFF_WINDOW.

    Releasing track_to_customer matters: otherwise a dead tracker's customer
    stays "owned" forever and fast_match excludes it for every new tracker.
    Order matters too: the position must be read before it is popped.
    """
    held = {int(t) for t in track_to_customer} | set(track_dist) | set(last_pos)
    for tid in held - active_tids:
        cid = track_to_customer.pop(tid, None)
        pos = last_pos.pop(tid, None)
        track_dist.pop(tid, None)
        if cid is not None and pos is not None:
            dead_registry[tid] = (cid, pos[0], pos[1], now_ts)
    for dtid in [k for k, v in dead_registry.items() if now_ts - v[3] > HANDOFF_WINDOW]:
        del dead_registry[dtid]


def _inherit_from_dead(tracker_ids, track_to_customer, last_pos, dead_registry, now_ts):
    """
    Unbound trackers that appear near a recently dead one claim its customer.
    Picks the CLOSEST dead tracker within HANDOFF_RADIUS (not just the first
    one found) and each dead entry can be claimed only once.
    Returns the set of tracker ids that inherited an identity.
    """
    inherited = set()
    if not dead_registry:
        return inherited
    for tracker_id in tracker_ids:
        if tracker_id is None or int(tracker_id) in track_to_customer:
            continue
        pos = last_pos.get(int(tracker_id))
        if pos is None:
            continue
        best_dtid, best_dist = None, HANDOFF_RADIUS
        for dtid, (_, dx, dy, _) in dead_registry.items():
            d = ((pos[0] - dx) ** 2 + (pos[1] - dy) ** 2) ** 0.5
            if d <= best_dist:
                best_dtid, best_dist = dtid, d
        if best_dtid is not None:
            dcid, _, _, dtime = dead_registry.pop(best_dtid)
            track_to_customer[tracker_id] = dcid
            inherited.add(int(tracker_id))
            logger.info(
                f"Track handoff: tracker {int(tracker_id)} inherited "
                f"customer #{dcid} from dead tracker {best_dtid} "
                f"(dist={best_dist:.0f}px, {now_ts - dtime:.1f}s ago)")
    return inherited

def _lifecycle_state():
    """
    Per-process tracker state, kept as attributes of process_frame (as before).
    Creates AND attaches the dicts on first use, so every caller always gets
    the same objects (a bare getattr(..., {}) default would be thrown away).
    """
    for name in ("_last_known_pos", "_track_dist", "_dead_registry"):
        if not hasattr(process_frame, name):
            setattr(process_frame, name, {})
    return (process_frame._last_known_pos,
            process_frame._track_dist,
            process_frame._dead_registry)


def pin_process(cores):
    try:
        psutil.Process(os.getpid()).cpu_affinity(list(cores))
    except Exception:
        pass

class VisionPipeline:
    def __init__(self,
                RTSP_URL,
                CAM_ID,
                ctx,
                free_slots,
                frame_ready_queue,
                det_queue,
                stop_event,
                db_queue,
                response_queue,
                analytics_queue=None,
                alert_queue=None,
                embed_input_queue=None,
                embed_output_queue=None,
                buffer_slots=4):
                
        #         embedder_worker
        #       │
        #       │  puts messages like:
        #       │  ("match_or_register", emb, cam_id, now, request_id, ...)
        #       │  ("store_embedding", customer_id, ...)
        #       │  ("update_customer_last_seen", customer_id, now)
        #       │
        #       ▼
        #    db_queue  (mp.Queue)
        #       │
        #       ▼
        # db_writer_worker  (separate process)
        #       │
        #       ├── runs fast_match()         → reads embedding_cache (in-memory numpy)
        #       ├── runs store_embedding()    → writes SQLite + updates embedding_cache
        #       ├── runs UPDATE customers     → writes SQLite
        #       │
        #       └── puts reply into reply_queue (the per-camera response_queue)
        #                │
        #                ▼
        #          embedder_worker.response_queue.get()
        #          → gets back (request_id, customer_id, is_new, dist)

        # Reasons to use the db_queue:
        #     Reason 1: SQLite only allows one writer.
        #     Reason 2: Writes are slow, inference can't wait. Pushing to a queue is microseconds.


        
        
        # Queue contracts — do not break these
        # frame_ready_queue : (cam_id: int, idx: int)
        #   reader → batched_detector_worker
        #
        # det_queue         : (idx: int | None, xyxy: np.ndarray | None,
        #                      confidence: np.ndarray | None, class_id: np.ndarray | None)
        #   batched_detector_worker → embedder_worker
        #   None tuple = skipped frame, reuse last detections
        #
        # db_queue          : ("match_or_register", emb, cam_id, now, request_id,
        #                       center_point, bbox_w, bbox_h, track_id, quality_score, reply_queue)
        #                   | ("store_embedding", customer_id, cam_id, emb, now,
        #                       center_point, bbox_w, bbox_h, quality_score, track_id)
        #                   | ("update_customer_last_seen", customer_id, now)
        #                   | ("min_dist_to_customer", emb, customer_id, request_id, reply_queue)
        #   embedder_worker → db_writer_worker
        #
        # response_queue    : (request_id, customer_id, is_new, dist)  ← match_or_register reply
        #                   | (request_id, dist)                        ← min_dist reply
        #   db_writer_worker → embedder_worker (per-camera queue)
        
        # So the flow of a slot index is:
        #     free_slots → reader → frame_ready_queue → detector → det_queue → embedder → free_slots
        #     It's a ring. The slot number travels through the pipeline tracking which memory slot contains the current frame.
        
        
        
        
        
        
        
        
        
        # SLOT RING INVARIANTS — never violate these:
        #
        # 1. Every idx that leaves free_slots MUST eventually return to free_slots.
        #    Leak one slot and the ring drains. After buffer_slots frames, the
        #    reader blocks forever on free_slots.get_nowait().
        #
        # 2. Only real frame indices (integers) enter the slot ring.
        #    None is never a slot index. Skipped frames use SKIP_FRAME sentinel.
        #
        # 3. The embedder is the normal slot returner.
        #    The batched detector is the emergency slot returner (when embedder backed up).
        #    The reader is the emergency slot returner (when detector backed up).
        #    No one else touches free_slots.
        #
        # 4. SKIP_FRAME = (None, None, None, None) never enters frame_ready_queue.
        #    It only goes into det_queue directly from reader_worker.
        self.model_input_size = (256, 128)
        self.ctx = ctx
        self.RTSP_URL = RTSP_URL
        self.cam_id = CAM_ID
        self.free_slots = free_slots
        self.frame_ready_queue = frame_ready_queue
        self.det_queue  = det_queue
        self.stop_event = stop_event
        self.db_queue   = db_queue
        self.response_queue = response_queue
        self.analytics_queue = analytics_queue
        self.alert_queue = alert_queue
        self.buffer_slots = buffer_slots

        # Inference resolution — input ring shared with the detector
        self.frame_shape = settings.FRAME_SHAPE   # e.g. (512, 512, 3)
        self.frame_bytes = settings.FRAME_BYTES

        # Display resolution — output SHM holds one full-res annotated frame
        # The embedder upscales annotated frames to this shape before writing.
        self.display_shape = settings.DISPLAY_SHAPE   # (1080, 1920, 3)
        self.display_bytes = settings.DISPLAY_BYTES   # 1920 * 1080 * 3

        self.online = True   # reader handles offline state

        # INPUT SHM: ring buffer at inference resolution
        self.input_shm = shared_memory.SharedMemory(
            create=True,
            size=self.frame_bytes * buffer_slots)
        self.input_shm_name = self.input_shm.name

        # NATIVE SHM: ring buffer at display resolution, written by the
        # reader from the same cap.read() frame it downsamples for
        # inference. The detector never touches this — only the embedder
        # reads it, to draw on real captured detail instead of upscaling
        # the tiny inference frame. Costs one extra resize in the reader
        # and a bit of shared memory (display_bytes * buffer_slots); zero
        # extra cost to the detector, so it doesn't touch FPS.
        self.native_shm = shared_memory.SharedMemory(
            create=True,
            size=self.display_bytes * buffer_slots)
        self.native_shm_name = self.native_shm.name

        # OUTPUT SHM: single frame at display resolution (1920×1080)
        self.output_shm = shared_memory.SharedMemory(
            create=True,
            size=self.display_bytes)
        self.output_shm_name = self.output_shm.name

        self._shm_cleaned_up = False   # guard: prevent double close/unlink
        for i in range(buffer_slots):
            self.free_slots.put(i)

        # Shared flag: set to 1 by reader_worker the first time a real frame
        # is successfully read from the camera. Readable from the main process
        # via processor.has_frame.value so generate() knows whether to show
        # the offline image or the live stream.
        self.has_frame = self.ctx.Value('b', 0)

        # Shared embedding worker queues
        self.embed_input_queue = embed_input_queue
        self.embed_output_queue = embed_output_queue

    def _cleanup_shm(self) -> None:
        """Close and unlink both SHM blocks exactly once (idempotent)."""
        if self._shm_cleaned_up:
            return
        self._shm_cleaned_up = True
        for shm in (self.input_shm, self.native_shm, self.output_shm):
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    def __del__(self) -> None:
        """Fallback cleanup so shm is never leaked if stop() was not called."""
        try:
            self._cleanup_shm()
        except Exception:
            pass

    def start(self):
        self.p_embedder = self.ctx.Process(
            target=embedder_worker,
            args=(
                self.input_shm_name,
                self.native_shm_name,
                self.output_shm_name,
                self.frame_shape,
                self.frame_bytes,
                self.display_shape,
                self.display_bytes,
                self.det_queue,
                self.free_slots,
                self.stop_event,
                self.db_queue,
                self.response_queue,
                self.cam_id,
                self.has_frame,
                self.analytics_queue,
                self.alert_queue,
                self.embed_input_queue,
                self.embed_output_queue,
            ),
            daemon=True
        )
        
        self.p_reader = self.ctx.Process(
            target=reader_worker,
            args=(
                self.RTSP_URL,
                self.cam_id,
                self.input_shm_name,
                self.native_shm_name,
                self.frame_shape,
                self.frame_bytes,
                self.display_shape,
                self.display_bytes,
                self.free_slots,
                self.frame_ready_queue,
                self.det_queue,
                self.stop_event,
                self.has_frame,
                self.alert_queue,
            ),
            daemon=True
        )
        self.p_reader.start()
        self.p_embedder.start()

        
    def stop(self):
        # Signal THIS camera's reader and embedder only.
        # stop_event is per-camera — calling this never affects other cameras.
        self.stop_event.set()

        # Unblock embedder_worker if it is waiting on det_queue.get().
        # Do NOT touch frame_ready_queue — it is shared across ALL cameras
        # and is consumed by batched_detector_worker. _teardown_sync() kills
        # the batched_detector first (before calling stop() on any camera)
        # which drains frame_ready_queue automatically.
        try:
            self.det_queue.put_nowait(None)
        except Exception:
            pass

        for proc in (getattr(self, "p_reader", None),
                     getattr(self, "p_embedder", None)):
            if proc is not None and proc.is_alive():
                proc.join(timeout=3)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=3)
                if proc.is_alive():
                    proc.kill()          # SIGKILL — last resort
                    proc.join(timeout=2)

        self._cleanup_shm()

    def get_latest_frame(self):
        """Return a copy of the latest annotated frame at display resolution."""
        frame = np.ndarray(
            self.display_shape,
            dtype=np.uint8,
            buffer=self.output_shm.buf
        )
        return frame.copy()
    
def process_frame(
    frame,
    detections,
    tracker,
    embedder_session,
    track_to_customer,
    db_queue,
    cam_id,
    box_annotator,
    fps_monitor,
    trace_annotator,
    label_annotator,
    response_queue,
    zones,
    zone_annotators,
    zone_box_annotators,
    dwell_start,
    dwell_total,
    track_positions,
    unique_visitors,
    run_embedding,
    corner_annotator=None,
    loiter_corner_annotator=None,
    loiter_trace_annotator=None,
    cam_label=None,
    display_frame=None,
    scale=(1.0, 1.0, 0.0, 0.0),
    person_class_id=settings.PERSON_CLASS_ID,
    blur_annotator=None,
    heatmap_accumulator=None,
    analytics_queue=None,
    zone_ids=None,
    alert_queue=None,
    alert_limiter=None,
    precomputed_embeddings=None,
    precomputed_crop_meta=None,
    queue_detectors=None,     # {zone_id: QueueDetector} — Phase 4
    queue_zone_names=None,    # {zone_id: str} — Phase 4
):
    # `frame` stays at native inference resolution end-to-end — it's what
    # embedding crops and zone/dwell logic are computed against, exactly as
    # before (zero change to re-id quality). `display_frame`, if given, is
    # the same frame pre-upscaled to display resolution; all DRAWING happens
    # on that, with box coordinates scaled to match, so lines/text render
    # crisp instead of being drawn small and then blown up afterward.
    render_base = display_frame if display_frame is not None else frame
    cam_label = cam_label or f"CAM {cam_id}"

    # ── 0. Guard — nobody in frame ──
    if detections is None or len(detections) == 0:
        fps_monitor.tick()
        # Nobody in frame: every tracker we knew is gone. Release them now so
        # the death time is real (not "whenever someone next appears") and no
        # customer stays owned by a ghost tracker.
        _lk0, _td0, _dr0 = _lifecycle_state()
        _release_dead_trackers(set(), track_to_customer, _lk0, _td0, _dr0, time.time())

        if SHOW_DEBUG_INFO:
            annotated = draw_debug_hud(
                render_base.copy(), cam_id, fps_monitor.fps,
                in_frame_count=0, unique_visitor_count=len(unique_visitors), loiter_count=0,
            )
        else:
            annotated = draw_hud(render_base.copy(), cam_label, in_store_count=0, alert_count=0)
        return annotated

    # # ── 1. Filter & Track
    # Already done on the embedder_worker
    
    # ── 2. Zone analytics ──
    for zone_idx, (zone, zone_annotator, zone_box_ann) in enumerate(
            zip(zones, zone_annotators, zone_box_annotators)):
        mask = zone.trigger(detections=detections)
        detections_in_zone = detections[mask] if isinstance(mask, np.ndarray) else mask
        inside_now = set(
            tid for tid in detections_in_zone.tracker_id if tid is not None)

        zone_dwell_start = dwell_start.setdefault(zone_idx, {})
        zone_dwell_total = dwell_total.setdefault(zone_idx, defaultdict(float))

        # Phase 4 — queue detection: emit alert when the population in a
        # queue-kind zone stays >= threshold for a sustained period.
        if alert_queue is not None and queue_detectors:
            qz_id = zone_ids[zone_idx] if zone_ids and zone_idx < len(zone_ids) else None
            qd = queue_detectors.get(qz_id)
            if qd is not None and qd.update(len(inside_now), time.time()):
                qz_name = queue_zone_names.get(qz_id, f"zone {qz_id}")
                from src.engine.alerts import emit_queue_alert
                emit_queue_alert(alert_queue, cam_id, qz_name,
                                 len(inside_now), qd.sustained_sec, alert_limiter)

        for tid in inside_now:
            if tid not in zone_dwell_start:
                zone_dwell_start[tid] = time.time()
                # Emit zone enter event
                if analytics_queue is not None:
                    try:
                        analytics_queue.put_nowait(("zone_event", {
                            "zone_id": zone_ids[zone_idx] if zone_ids and zone_idx < len(zone_ids) else zone_idx,
                            "camera_id": cam_id,
                            "tracker_id": int(tid),
                            "customer_id": track_to_customer.get(tid),
                            "event_type": "enter",
                            "timestamp": time.time(),
                            "dwell_seconds": 0,
                        }))
                    except Exception:
                        pass
        for tid in list(zone_dwell_start.keys()):
            if tid not in inside_now:
                elapsed = time.time() - zone_dwell_start.pop(tid)
                zone_dwell_total[tid] += elapsed
                # Emit zone exit event
                if analytics_queue is not None:
                    try:
                        analytics_queue.put_nowait(("zone_event", {
                            "zone_id": zone_ids[zone_idx] if zone_ids and zone_idx < len(zone_ids) else zone_idx,
                            "camera_id": cam_id,
                            "tracker_id": int(tid),
                            "customer_id": track_to_customer.get(tid),
                            "event_type": "exit",
                            "timestamp": time.time(),
                            "dwell_seconds": elapsed,
                        }))
                    except Exception:
                        pass
                logger.debug(f"Tracker {tid} left zone {zone_idx} after {elapsed:.1f}s")

        # Dwell-time bookkeeping above always runs — it's real data feeding the
        # HUD alert pill. The visual outline below is skipped in client mode:
        # right now `zones` is a single polygon covering the entire frame, so
        # drawing its border is just a colored rectangle around the whole
        # picture with no informational value. Worth defining real sub-regions
        # (entrance, checkout lanes, etc.) before turning this back on.
        if SHOW_DEBUG_INFO:
            frame = zone_box_ann.annotate(scene=frame, detections=detections_in_zone)
            frame = zone_annotator.annotate(scene=frame)

    # ── 3. Crop collection ──
    crops_onnx, crop_meta = [], []
    loitering_tracker_ids = set()

    # Heatmap: add positions scaled to display resolution
    # Analytics: emit detection events (throttled to ~1/sec per track)
    _lk = _lifecycle_state()[0]
    _last_det_event = getattr(process_frame, "_last_det_event", {})
    scale_x, scale_y, offset_x, offset_y = scale
    now = time.time()
    for det in detections:
        det_box, det_mask, det_conf, class_id, tracker_id, data = det
        if tracker_id is None:
            continue
        cx = (det_box[0] + det_box[2]) / 2
        cy = (det_box[1] + det_box[3]) / 2
        center_point = (cx, cy)

        # Track last known position for track handoff (bend / occlusion)
        _lk[int(tracker_id)] = center_point
        if heatmap_accumulator is not None and settings.HEATMAP_ENABLED:
            heatmap_accumulator.add_position(cx * scale_x - offset_x, cy * scale_y - offset_y, now)
        # Emit detection event at most once per tracker per second
        if analytics_queue is not None and _last_det_event.get(tracker_id, 0) < now - 1.0:
            _last_det_event[tracker_id] = now
            try:
                analytics_queue.put_nowait(("detection", {
                    "camera_id": cam_id,
                    "tracker_id": int(tracker_id),
                    "customer_id": track_to_customer.get(tracker_id),
                    "timestamp": now,
                    "bbox_x1": float(det_box[0]), "bbox_y1": float(det_box[1]),
                    "bbox_x2": float(det_box[2]), "bbox_y2": float(det_box[3]),
                    "confidence": float(det_conf),
                    "center_x": float(cx), "center_y": float(cy),
                    "zone_id": None,
                    "velocity_x": 0, "velocity_y": 0,
                }))
            except Exception:
                pass
       
        if check_loitering(tracker_id, now, center_point, track_positions):
            loitering_tracker_ids.add(tracker_id)
            # Emit loitering alert
            if alert_queue is not None and alert_limiter is not None:
                from src.engine.alerts import emit_loitering_alert
                duration = now - track_positions[tracker_id][0][0]
                emit_loitering_alert(
                    alert_queue, cam_id, tracker_id,
                    track_to_customer.get(tracker_id),
                    duration, alert_limiter,
                )

        if run_embedding:
            input_tensor, crop_box, center_point, bbox_w, bbox_h, crop_flag = preprocess_crop(
                frame, det_box,
                model_input_size=(256, 128),
                torso_ratio=settings.TORSO_RATIO)
            if not crop_flag:
                unique_visitors.add(tracker_id)
                crops_onnx.append(input_tensor)
                crop_meta.append((
                    crop_box, center_point, bbox_w, bbox_h,
                    int(tracker_id), det_conf))  
                   
    process_frame._last_det_event = _last_det_event

    # ── 3b. Track lifecycle + handoff (BoT-SORT style re-activation) ──────────
    # Runs BEFORE Re-ID (step 4) on purpose: if Re-ID ran first, a brand-new
    # tracker would be bound by match_or_register before it could inherit the
    # identity of the tracker that just died at the same spot, and the dead
    # tracker's customer would still count as "owned" during matching.
    _active_tids = {int(tid) for tid in detections.tracker_id if tid is not None}
    _lk, _td, _dead_registry = _lifecycle_state()
    now_ts = time.time()
    _release_dead_trackers(_active_tids, track_to_customer, _lk, _td, _dead_registry, now_ts)
    _inherited = _inherit_from_dead(
        detections.tracker_id, track_to_customer, _lk, _dead_registry, now_ts)
    if _inherited:
        # (crop-dump bookkeeping, as before)
        _changed = getattr(process_frame, "_identity_changed", set())
        _changed |= _inherited
        process_frame._identity_changed = _changed

    # ── 4. Embedding & Re-ID ──
    # Build as a dict: tracker_id -> label string
    # This avoids any index mismatch — we join to detections later by tracker_id
    label_map = {}   # tracker_id -> label string

    # Use pre-computed embeddings from shared worker, or compute locally
    if precomputed_embeddings is not None and precomputed_crop_meta is not None:
        embeddings = precomputed_embeddings
        crop_meta = precomputed_crop_meta
    elif crops_onnx and run_embedding and embedder_session is not None:
        batch = np.stack(crops_onnx, axis=0)   # (N, 3, 256, 128) instead of N separate (1, 3, 256, 128) calls
        embeddings = embedder_session.run(None, {"input": batch})[0]
    else:
        embeddings = None

    if embeddings is not None and len(embeddings) > 0:
        logger.info(f"Embedder: {len(embeddings)} embeddings for cam {cam_id}")
        for i, emb in enumerate(embeddings):
            emb = emb.flatten()
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            bbox, center_point, bbox_w, bbox_h, tracker_id, confidence_score = crop_meta[i]

            if tracker_id in track_to_customer:
                customer_id = track_to_customer[tracker_id]
                request_id = f"dist_{cam_id}_{tracker_id}_{time.time()}"
                db_queue.put((
                    "min_dist_to_customer",
                    emb, customer_id, request_id, cam_id
                ))
                # Drain until we find OUR response, bounded by a total deadline.
                # Avoids the for/else + 10-iteration bug where a stale-response
                # flood silently discards the real reply.
                min_dist = 0.0
                _dist_deadline = time.time() + 5.0
                _dist_matched = False
                while time.time() < _dist_deadline:
                    _remain = _dist_deadline - time.time()
                    try:
                        _drid, _dval = response_queue.get(timeout=_remain)
                    except queue.Empty:
                        break
                    if _drid == request_id:
                        min_dist = _dval
                        _dist_matched = True
                        break
                    # stale reply meant for a different tracker — discard and keep waiting
                    logger.debug(f"min_dist stale drained: {_drid} != {request_id}")
                if not _dist_matched:
                    logger.warning(f"min_dist timeout for {request_id} — skipping frame update")
                    continue

                if min_dist > settings.DIVERSITY_THRESHOLD:
                    logger.debug(f"Storing new embedding for customer {customer_id} (dist={min_dist:.3f})")
                    db_queue.put(("store_embedding", customer_id, cam_id, emb,
                                  time.time(), center_point, bbox_w, bbox_h,
                                  confidence_score, int(tracker_id), settings.EMA_ALPHA))
                else:
                    logger.debug(f"Customer {customer_id} matched (dist={min_dist:.3f})")
                    db_queue.put(("update_customer_last_seen", customer_id, time.time()))

                _tdist = getattr(process_frame, "_track_dist", {})
                _tdist[int(tracker_id)] = float(min_dist)
                process_frame._track_dist = _tdist
                # Track visit count (same visit — not a new registration).
                _customer_visits[customer_id] = _customer_visits.get(customer_id, 1) + 1
            else:
                # Fresh registration or re-match: db_writer replies with
                # (rid, customer_id, is_new, match_dist). is_new is ONLY
                # bound on this path — the known-customer path above uses
                # min_dist instead.
                logger.info(f"Registering new person for cam {cam_id}, tracker {tracker_id}")
                request_id = f"match_{cam_id}_{tracker_id}_{time.time()}"
                # Exclude customers already owned by live trackers on THIS
                # camera — the final disambiguator for two strangers in the
                # same outfit standing near each other (both alive, one spot):
                # an owned customer can't be claimed by a second tracker.
                owned_ids = {
                    cid for tid, cid in track_to_customer.items() if tid != tracker_id
                }
                db_queue.put((
                    "match_or_register",
                    emb, cam_id, time.time(), request_id,
                    center_point, bbox_w, bbox_h, tracker_id, confidence_score,
                    owned_ids,
                ))
                # Wait for OUR response, draining stale replies from prior
                # pipeline runs along the way. The old code used a bounded
                # for-loop with a `for/else: continue` that silently dropped
                # the request when >10 stale messages were in the queue, and
                # a `break` on `queue.Empty` that fell through with a STALE
                # rid — binding the tracker to the wrong customer. Both
                # caused the persistent "identifying..." label.
                customer_id = None
                is_new = False
                match_dist = float("inf")
                _match_deadline = time.time() + 5.0
                while time.time() < _match_deadline:
                    _remain = _match_deadline - time.time()
                    try:
                        _mrid, _cid, _isnew, _mdist = response_queue.get(timeout=_remain)
                    except queue.Empty:
                        break
                    if _mrid == request_id:
                        customer_id = _cid
                        is_new = _isnew
                        match_dist = _mdist
                        break
                    logger.debug(f"match stale drained: {_mrid} != {request_id}")

                if customer_id is None:
                    logger.warning(
                        f"match_or_register TIMEOUT for {request_id} — will retry next frame"
                    )
                    continue

                logger.info(
                    f"Tracker {tracker_id} cam={cam_id} bound to customer #{customer_id} "
                    f"(is_new={is_new}, dist={match_dist:.3f})")

                # Upper-body fallback (Fix 4): when the full-body match was
                # weak (dist > REID_THRESHOLD, meaning we only accepted via a
                # loose tier) or created a brand-new customer, retry once
                # with a TORSO-ONLY crop. When a person bends, the legs fold
                # but the shirt/torso stays visible and stable — the upper-
                # body embedding often matches the standing gallery even when
                # the full-body one doesn't. Only retry for re-matches (not
                # new registrations with no history to match against).
                if not is_new and match_dist > settings.REID_THRESHOLD:
                    _t_tensor, _t_box, _t_ctr, _tw, _th, _t_flag = preprocess_crop(
                        frame, det_box, model_input_size=(256, 128), torso_ratio=settings.TORSO_RATIO)
                    if not _t_flag and embedder_session is not None:
                        try:
                            _t_emb = embedder_session.run(
                                None, {"input": _t_tensor[np.newaxis]})[0][0].flatten()
                            _t_emb = _t_emb / (np.linalg.norm(_t_emb) + 1e-8)
                            _t_req = f"tmatch_{cam_id}_{tracker_id}_{time.time()}"
                            db_queue.put((
                                "match_or_register",
                                _t_emb, cam_id, time.time(), _t_req,
                                center_point, _tw, _th, tracker_id,
                                confidence_score, owned_ids))
                            _t_deadline = time.time() + 3.0
                            while time.time() < _t_deadline:
                                try:
                                    _trid, _tcid, _tnew, _tdist = \
                                        response_queue.get(timeout=_t_deadline - time.time())
                                except queue.Empty:
                                    break
                                if _trid == _t_req:
                                    if _tcid is not None and not _tnew \
                                            and _tdist < match_dist:
                                        logger.info(
                                            f"Torso fallback: tracker {tracker_id} "
                                            f"re-bound #{customer_id} -> #{_tcid} "
                                            f"(dist {match_dist:.3f} -> {_tdist:.3f})")
                                        customer_id = _tcid
                                        match_dist = _tdist
                                        track_to_customer[tracker_id] = _tcid
                                    break
                        except Exception as e:
                            logger.debug(f"Torso fallback failed for {tracker_id}: {e}")

                # Crop dump: mark this tracker as identity-changed so its crop
                # is always saved (the "ID just changed" moments are the whole
                # point of the dump). Stored as a function attribute — the
                # embedder_worker caller reads it after process_frame returns.
                _changed = getattr(process_frame, "_identity_changed", set())
                _changed.add(int(tracker_id))
                process_frame._identity_changed = _changed
                _tdist = getattr(process_frame, "_track_dist", {})
                _tdist[int(tracker_id)] = float(match_dist)
                process_frame._track_dist = _tdist
                track_to_customer[tracker_id] = customer_id
                if not is_new and match_dist > settings.DIVERSITY_THRESHOLD:
                    db_queue.put(("store_embedding", customer_id, cam_id, emb,
                                  time.time(), center_point, bbox_w, bbox_h,
                                  0.0, int(tracker_id), settings.EMA_ALPHA))
                else:
                    db_queue.put(("update_customer_last_seen", customer_id, time.time()))

                # Visit count from the db_writer reply: is_new=True means
                # first-ever registration (visit 1); a re-match keeps or
                # starts its running count.
                _customer_visits[customer_id] = (
                    1 if is_new else _customer_visits.get(customer_id, 1)
                )

            label_map[tracker_id] = (
                f"#Track:{int(tracker_id)} {confidence_score:.2f} ID:{customer_id}")

    # ── 5. Build labels aligned to detections ──
    # One label per detection, in the same order as detections.
    # This is the ONLY place labels list is built — guarantees len(labels) == len(detections).
    now_ts = time.time()
    zone0_dwell_start = dwell_start.get(0, {})
    _tdist = getattr(process_frame, "_track_dist", {})
    labels = []
    for det in detections:
        _, _, det_conf, _, tracker_id, _ = det

        if tracker_id is None:
            labels.append("?")
            continue

        customer_id = track_to_customer.get(tracker_id)
        dist = _tdist.get(int(tracker_id)) if tracker_id is not None else None
        dist_str = f" • d={dist:.3f}" if dist is not None else ""

        if not SHOW_DEBUG_INFO and customer_id is not None:
            # Client view — the shopkeeper label: stable customer identity,
            # visit number (3rd visit), live dwell in current zone.
            visits = _customer_visits.get(customer_id, 1)
            visit_str = "new" if visits <= 1 else f"{visits} visits"
            dwell_str = ""
            if tracker_id in zone0_dwell_start:
                dwell_str = f" • {now_ts - zone0_dwell_start[tracker_id]:.0f}s in zone"
            labels.append(f"ID# {customer_id} • {visit_str}{dwell_str}")
        elif tracker_id in label_map:
            # Debug view — raw ops detail: tracker id, confidence, db id, distance
            labels.append(label_map[tracker_id] + dist_str)
        elif customer_id is not None:
            # Known from a previous frame, no fresh embedding this frame
            if SHOW_DEBUG_INFO:
                labels.append(f"#Track: {int(tracker_id)} ID# {customer_id} Conf# {det_conf:.2f}")
                
            else:
                visits = _customer_visits.get(customer_id, 1)
                visit_str = "new" if visits <= 1 else f"{visits} visits"
                dwell_str = ""
                if tracker_id in zone0_dwell_start:
                    dwell_str = f" • {now_ts - zone0_dwell_start[tracker_id]:.0f}s in zone"
                labels.append(f"ID# {customer_id} • {visit_str}{dwell_str}")
                
        else:
            # Tracker exists but not yet identified (first appearance, crop was bad)
            labels.append(f"#Track:{int(tracker_id)} Conf# {det_conf:.2f}")

    if SHOW_DEBUG_INFO:
        # Append live dwell time + loiter flag to each label. zone 0 is the
        # only zone right now (see note above about it covering the whole
        # frame) so dwell here effectively means "time visible in frame."
        augmented = []
        for det, label in zip(detections, labels):
            _, _, _, _, tracker_id, _ = det
            suffix = ""
            if tracker_id is not None:
                if tracker_id in zone0_dwell_start:
                    suffix += f" {now_ts - zone0_dwell_start[tracker_id]:.0f}s"
                if tracker_id in loitering_tracker_ids:
                    suffix += " LOITER"   # plain ASCII — cv2's Hershey font can't render symbols
            augmented.append(label + suffix)
        labels = augmented

    # ── 6. Annotate ──
    # Build a display-resolution copy of detections for drawing only — crop
    # and zone/dwell logic above already ran against the original native-
    # resolution `detections` and is untouched by this.
    if len(detections) > 0:
        display_xyxy = detections.xyxy.astype(np.float32) * np.array(
            [scale_x, scale_y, scale_x, scale_y], dtype=np.float32) - np.array(
            [offset_x, offset_y, offset_x, offset_y], dtype=np.float32)
    else:
        display_xyxy = detections.xyxy
    display_detections = sv.Detections(
        xyxy=display_xyxy,
        confidence=detections.confidence,
        class_id=detections.class_id,
        tracker_id=detections.tracker_id,
    )

    annotated = render_base.copy()

    if len(detections) > 0:
        if SHOW_DEBUG_INFO:
            # Old ops view: solid boxes + tracker id / confidence / customer id
            annotated = trace_annotator.annotate(annotated, display_detections)
            annotated = box_annotator.annotate(annotated, display_detections)
            annotated = label_annotator.annotate(annotated, display_detections, labels)
        else:
            # Client view: one STABLE COLOR PER CUSTOMER (identity signal —
            # same person = same color across cameras and tracker switches),
            # amber for anyone flagged as loitering, and the shopkeeper label
            # ("Customer #12 • 3 visits • 42s in zone") drawn under the box.
            tracker_ids = display_detections.tracker_id
            is_loitering = np.array(
                [tid is not None and tid in loitering_tracker_ids for tid in tracker_ids]
            )

            normal_dets = display_detections[~is_loitering]
            loiter_dets = display_detections[is_loitering]

            if len(normal_dets) > 0:
                # Per-customer color: build a per-detection annotator view by
                # splitting detections by customer color group.
                tids = normal_dets.tracker_id
                normal_labels = [lab for lab, keep in zip(labels, ~is_loitering) if keep]
                by_color: dict[str, list[int]] = defaultdict(list)
                for i, tid in enumerate(tids):
                    if tid is None:
                        continue
                    cid = track_to_customer.get(tid)
                    key = _customer_color_hex(cid) if cid is not None else UNIDENTIFIED_COLOR_HEX
                    by_color[key].append(i)

                for hex_color, idxs in by_color.items():
                    sel = sv.Color.from_hex(hex_color)
                    sub = normal_detections_subset(normal_dets, idxs)
                    corner = sv.BoxCornerAnnotator(
                        color=sel, thickness=corner_annotator.thickness,
                        corner_length=corner_annotator.corner_length,
                    )
                    # NOTE: TraceAnnotator stores its length inside
                    # self.trace.max_size (no .trace_length attribute).
                    trace = sv.TraceAnnotator(
                        color=sel,
                        trace_length=getattr(
                            trace_annotator.trace, "max_size", 30),
                        thickness=trace_annotator.thickness,
                    )
                    annotated = trace.annotate(annotated, sub)
                    annotated = corner.annotate(annotated, sub)

                # Labels under boxes (per-customer text)
                label_ann = sv.LabelAnnotator(
                    color=sv.Color.WHITE, text_color=sv.Color.BLACK,
                    text_position=sv.Position.BOTTOM_CENTER,
                )
                annotated = label_ann.annotate(
                    annotated, normal_dets, normal_labels)

            if len(loiter_dets) > 0:
                annotated = loiter_trace_annotator.annotate(annotated, loiter_dets)
                annotated = loiter_corner_annotator.annotate(annotated, loiter_dets)
                loiter_labels = [lab for lab, keep in zip(labels, is_loitering) if keep]
                label_ann = sv.LabelAnnotator(
                    color=sv.Color.from_hex(LOITER_COLOR_HEX),
                    text_color=sv.Color.BLACK,
                    text_position=sv.Position.BOTTOM_CENTER,
                )
                annotated = label_ann.annotate(annotated, loiter_dets, loiter_labels)

    fps_monitor.tick()

    if SHOW_DEBUG_INFO:
        annotated = draw_debug_hud(
            annotated, cam_id, fps_monitor.fps,
            in_frame_count=len(detections),
            unique_visitor_count=len(unique_visitors),
            loiter_count=len(loitering_tracker_ids),
        )
    else:
        annotated = draw_hud(
            annotated,
            cam_label,
            in_store_count=len(detections),
            alert_count=len(loitering_tracker_ids),
        )

    # Heatmap overlay — rendered after HUD, before blur
    if heatmap_accumulator is not None and settings.HEATMAP_ENABLED:
        annotated = heatmap_accumulator.render_overlay(annotated)

    # Privacy blur — applied last so it covers all annotations on person regions
    if blur_annotator is not None and settings.PRIVACY_BLUR and len(display_detections) > 0:
        annotated = blur_annotator.annotate(scene=annotated, detections=display_detections)


    return annotated

# How the backoff works:
# First failure → wait 1 s, then retry.
# Second failure → wait 2 s, then retry.
# Third failure → wait 4 s, then retry.
# … up to a maximum of 60 s.
# As soon as a frame is read successfully, consecutive_failures resets to 0.
# During the wait, the thread is sleeping – it consumes almost zero CPU.
def reader_worker(rtsp_url,
                  cam_id,
                  shm_name,
                  native_shm_name,
                  frame_shape,
                  frame_bytes,
                  display_shape,
                  display_bytes,
                  free_slots,
                  frame_ready_queue,
                  det_queue,
                  stop_event,
                  has_frame,
                  alert_queue=None):
    pin_process([0])
    shm = shared_memory.SharedMemory(name=shm_name)
    native_shm = shared_memory.SharedMemory(name=native_shm_name)

    # frame_shape is (H, W, C) — e.g. (1080, 1920, 3)
    # Resolution requests omitted — RTSP via FFmpeg backend ignores them;
    # _write_frame_to_slot handles resizing to inference resolution.

    cap = None
    first_attempt = True
    online = False
    consecutive_failures = 0
    max_backoff = 60.0
    FREEZE_TIMEOUT = 5.0   # seconds without a new frame → treat as failure
    last_frame_time = time.time()

    def _open_capture(url):
        """Open VideoCapture with minimal buffering for real-time RTSP streaming.

        Key: CAP_PROP_BUFFERSIZE=1 minimizes internal buffer latency.
        Resolution requests omitted — RTSP via FFmpeg backend ignores them.
        """
        c = cv2.VideoCapture(url)
        if not c.isOpened():
            return None
        # Keep OpenCV internal buffer at 1 frame so we always read the newest frame,
        # not a frame that was decoded 200 ms ago sitting in a 10-frame buffer.
        # This is the critical setting for real-time RTSP playback speed.
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return c
    
    # One-time — must use the camera's REAL native resolution (yours is
    # 1280x720). Fix settings.NATIVE_HEIGHT/NATIVE_WIDTH to 720/1280 first —
    # this transform is silently wrong if that still says 1080/1920.
    letterbox_params = _letterbox_transform(
        settings.NATIVE_HEIGHT, settings.NATIVE_WIDTH,
        frame_shape[0], frame_shape[1]
    )

    # NOTE: pred recording lives in embedder_worker (opt-in via PRED_RECORD_ENABLED),
    # not here — reader only moves bytes.
        
    while not stop_event.is_set():
        if not online:
            if cap is not None:
                cap.release()
                cap = None

            if first_attempt and consecutive_failures < 6:
                first_attempt = False
                sleep_time = 0
            else:
                sleep_time = min(1.0 * (2 ** consecutive_failures), max_backoff)

            stop_event.wait(sleep_time)
            if stop_event.is_set():
                break

            cap = _open_capture(rtsp_url)
            if cap is None:
                consecutive_failures += 1
                try:
                    det_queue.put_nowait((None, None, None, None))
                except queue.Full:
                    pass
                continue

            online = True
            consecutive_failures = 0
            last_frame_time = time.time()

        # Stall guard — if cap.read() blocks or the stream freezes, reconnect.
        if time.time() - last_frame_time > FREEZE_TIMEOUT:
            logger.warning(f"Camera {cam_id}: stream frozen for {FREEZE_TIMEOUT}s, reconnecting")
            online = False
            consecutive_failures += 1
            # Emit camera offline alert
            if consecutive_failures == 3 and alert_queue is not None:
                from src.engine.alerts import AlertRateLimiter, emit_camera_offline_alert
                _offline_limiter = AlertRateLimiter(cooldown_seconds=300)
                emit_camera_offline_alert(alert_queue, cam_id, 15, _offline_limiter)
            try:
                det_queue.put_nowait((None, None, None, None))
            except queue.Full:
                pass
            continue

        ret, frame = cap.read()
        if not ret:
            online = False
            consecutive_failures += 1
            try:
                det_queue.put_nowait((None, None, None, None))
            except queue.Full:
                pass
            continue

        last_frame_time = time.time()
        consecutive_failures = 0
        # Signal to generate() in main.py that at least one real frame
        # arrived — switches the MJPEG stream from the offline image to live.
        if not has_frame.value:
            has_frame.value = 1

        # Every decoded frame goes to the detector.
        # If no slot is free, the detector is backed up — drop this frame and
        # keep reading so the reader never blocks the capture loop.
        try:
            idx = free_slots.get_nowait()
        except queue.Empty:
            continue   # drop frame; don't stall


        _write_frame_to_slot_letterboxed(shm, idx, frame, frame_shape, frame_bytes, letterbox_params)
        # Same source frame, resized (usually downscaled, since `frame` is
        # most likely the stream's real resolution — see note above) to
        # display resolution instead of inference resolution. This is what
        # lets the embedder draw on real captured detail instead of
        # upscaling the tiny inference copy. Adds one resize + one shm copy
        # here in the reader; costs the detector nothing.
        _write_frame_to_slot(native_shm, idx, frame, display_shape, display_bytes)
        try:
            frame_ready_queue.put_nowait((cam_id, idx))
        except queue.Full:
            # Detector input queue full — return slot immediately.
            free_slots.put_nowait(idx)

    if cap is not None:
        cap.release()
    shm.close()
    native_shm.close()

def embedder_worker(
    input_shm_name,
    native_shm_name,
    output_shm_name,
    frame_shape,
    frame_bytes,
    display_shape,
    display_bytes,
    det_queue,
    free_slots,
    stop_event,
    db_queue,
    response_queue,
    cam_id,
    has_frame,
    analytics_queue=None,
    alert_queue=None,
    embed_input_queue=None,
    embed_output_queue=None,
):
    pin_process([4,5])
    input_shm = shared_memory.SharedMemory(name=input_shm_name)
    native_shm = shared_memory.SharedMemory(name=native_shm_name)
    output_shm = shared_memory.SharedMemory(name=output_shm_name)
    # NOTE: OSNet session is now in shared_embedder_worker — no local session needed
    # TODO: swap for a real store/location name once that's configurable
    # per camera (e.g. settings.CAMERA_LABELS[cam_id]) — "CAM 1" is a
    # placeholder that's still better than nothing on a client-facing feed.
    cam_label = f"CAM {cam_id}"
    track_to_customer = {}
    unique_visitors = set()   # persists across frames — counts unique tracker IDs seen
    track_positions = defaultdict(list)   # local to this process — not shared
    tracker = sv.ByteTrack(lost_track_buffer=120) # 120 frames ==> This stops the tracker from killing a track when a person is briefly occluded or missed by the detector.

    # Heatmap accumulator — one per camera, accumulates person positions over time
    heatmap_accumulator = HeatmapAccumulator(
        width=settings.DISPLAY_SHAPE[1],
        height=settings.DISPLAY_SHAPE[0]
    )
    fps_monitor = sv.FPSMonitor()

    # Line/text weight scaled to display resolution — thickness=1 is fine at
    # 512×512 but reads as a hairline once the frame is at 1920×1080.
    dh_px, dw_px, _ = display_shape
    line_thickness = max(2, round(dh_px * 0.0028))
    corner_len = round(dh_px * 0.025)

    palette = sv.ColorPalette.from_hex(
            [_customer_color_hex(i) for i in range(8)])
    loiter_color = sv.Color.from_hex(LOITER_COLOR_HEX)

    # Old ops/debug annotators (SHOW_DEBUG_INFO=True) — now colored by track
    # too instead of by class, so even the debug view doesn't paint every
    # person the same magenta.
    color = palette
    box_annotator = sv.BoxAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK,
                                     thickness=line_thickness)
    trace_annotator = sv.TraceAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK,
                                         trace_length=30, thickness=line_thickness)
    label_annotator = sv.LabelAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK,
                                         text_color=sv.Color.BLACK)

    # Client-facing annotators — corner brackets instead of solid boxes read
    # as a modern "tracking" indicator rather than a debug bounding box, and
    # they don't visually collide with each other in crowded frames the way
    # filled/labeled boxes did in your screenshots.
    corner_annotator = sv.BoxCornerAnnotator(
        color=palette, color_lookup=sv.ColorLookup.TRACK,
        thickness=line_thickness, corner_length=corner_len,
    )
    loiter_corner_annotator = sv.BoxCornerAnnotator(
        color=loiter_color, thickness=line_thickness + 1, corner_length=corner_len,
    )
    loiter_trace_annotator = sv.TraceAnnotator(
        color=loiter_color, trace_length=30, thickness=line_thickness,
    )

    # Privacy blur annotator — blurs faces when PRIVACY_BLUR is enabled
    blur_annotator = sv.BlurAnnotator(
        kernel_size=settings.PRIVACY_BLUR_KERNEL if settings.PRIVACY_BLUR else None
    )

    colors = sv.ColorPalette.DEFAULT
    # Zones must be defined in DISPLAY resolution coordinates — the annotated
    # frame written to output_shm is at display_shape, not frame_shape.
    # Using frame_shape (512×512) here caused zones and box annotations to
    # appear only in the top-left corner of the 1920×1080 output frame.
    dh, dw, _ = display_shape

    # Load zones from database
    from src.engine.zones import ZoneManager
    from src.core.database import get_connection
    zone_mgr = ZoneManager()
    with get_connection() as conn:
        db_zones = zone_mgr.load_from_db(conn, cam_id)
    zone_mgr.init_zones_for_camera(cam_id, dw, dh)

    if db_zones:
        zones = [z._sv_zone for z in db_zones if z._sv_zone is not None]
        zone_ids = [z.zone_id for z in db_zones if z._sv_zone is not None]
        logger.info(f"Loaded {len(zones)} zones for camera {cam_id}")
    else:
        # Fallback: full-frame polygon (current behavior)
        polygons = [np.array([[0,0],[dw,0],[dw,dh],[0,dh]], dtype=np.int32)]
        zones = [sv.PolygonZone(polygon=polygon) for polygon in polygons]
        zone_ids = [0]
        logger.info(f"No zones for camera {cam_id}, using full-frame fallback")

    # Line zones (Phase 2) — entry/exit counting. Loaded alongside area zones;
    # each line zone produces crossing events written to line_crossings.
    line_zones = [z for z in db_zones if z.zone_type == "line" and z._line_zone is not None]
    if line_zones:
        logger.info(f"Loaded {len(line_zones)} line zone(s) for camera {cam_id}")

    # Phase 4 — queue zones (zone_kind='queue'): one QueueDetector per zone
    from src.engine.alerts import QueueDetector
    queue_zones = [
        (z, QueueDetector(threshold=3, sustained_sec=60.0, cooldown_sec=600.0))
        for z in db_zones if getattr(z, "zone_kind", "general") == "queue" and z._sv_zone is not None
    ]
    if queue_zones:
        logger.info(f"Loaded {len(queue_zones)} queue zone(s) for camera {cam_id}")

    zone_annotators = [
        sv.PolygonZoneAnnotator(
            zone=zone,
            color=colors.by_idx(index),
            thickness=1,
            text_thickness=2,
            text_scale=1
        ) for index, zone in enumerate(zones)]

    zone_box_annotators = [
        sv.BoxAnnotator(
            color=colors.by_idx(index),
            thickness=1,
        ) for index in range(len(zones))]

    # Zone reload tracking
    last_zone_reload = time.time()
    ZONE_RELOAD_INTERVAL = 30  # seconds
    _frame_count = 0

    # ── Track-before-match gating state (Step 3) ──
    # tracker_id -> last time we sent its crop for embedding. Bound tracks
    # re-embed only once per REEMBED_INTERVAL; unbound tracks embed every frame.
    REEMBED_INTERVAL = 1.0  # seconds
    _reembed_last: dict = {}

    # ── Crop dump (Step 1) state ──
    crop_dump_enabled = settings.CROP_DUMP_ENABLED
    crop_dump_dir = settings.CROP_DUMP_DIR
    crop_dump_every_n = max(1, settings.CROP_DUMP_EVERY_N)
    crop_dump_max = max(1000, settings.CROP_DUMP_MAX_PER_TRACK)
    _crop_dump_counts: dict = {}   # (cam_id, tracker_id) -> images saved
    if crop_dump_enabled:
        _dump_root = os.path.join(crop_dump_dir, f"cam{cam_id}")
        os.makedirs(_dump_root, exist_ok=True)
        logger.info(f"CROP DUMP enabled → {_dump_root} "
                    f"(every {crop_dump_every_n} frames, max {crop_dump_max}/track)")

    # Pred recording (opt-in eval) — scoped to embedder_worker, not reader.
    # gt_store lives in scripts/, not src/ — import tolerantly so a missing
    # module can never crash the pipeline (was ModuleNotFoundError in prod).
    pred_recording_enabled: bool = settings.PRED_RECORD_ENABLED
    pred_store = None  # type: ignore[assignment]
    if pred_recording_enabled:
        try:
            try:
                from src.engine.gt_store import GroundTruthStore  # type: ignore
            except ModuleNotFoundError:
                from scripts.gt_store import GroundTruthStore  # type: ignore
            pred_store = GroundTruthStore(f"comparison_outputs/pred_cam_{cam_id}.sqlite")
            logger.debug(f"[PRED RECORD] cam={cam_id} recording enabled")
        except Exception as e:
            logger.warning(f"[PRED RECORD] disabled — gt_store unavailable: {e}")
            pred_recording_enabled = False
            pred_store = None

    # Alert rate limiter
    from src.engine.alerts import AlertRateLimiter
    alert_limiter = AlertRateLimiter(cooldown_seconds=300)
    letterbox_params = _letterbox_transform(
    settings.NATIVE_HEIGHT, settings.NATIVE_WIDTH,
    frame_shape[0], frame_shape[1]
    )
    render_transform = _render_transform(
        letterbox_params, settings.NATIVE_HEIGHT, settings.NATIVE_WIDTH, display_shape
    )
    
    # dwell time tracking
    dwell_start = {}   # tracker_id -> enter_time
    dwell_total = defaultdict(float)  # tracker_id -> total accumulated seconds
    _last_valid_detections = sv.Detections.empty()
    while not stop_event.is_set():
        try:
            item = det_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if item is None:
            break  # shutdown signal

        idx, xyxy, confidence, class_id = item  # always 4 values now

        # Skipped frame path — output_shm already holds the last annotated frame.
        # Do NOT re-run process_frame: that caused the 120fps spin (embedder racing
        # through skipped frames, re-annotating the same pixels repeatedly) which
        # made FPSMonitor report inflated numbers while the browser received a
        # frozen image that only jumped when a real detection batch arrived.
        # Simply skip — the MJPEG generator reads output_shm directly and will
        # keep streaming the last good frame until a new one arrives.
        if idx is None:
            continue

        else:
            # Real frame path
            frame = frame_view(input_shm, frame_shape, frame_bytes, idx).copy()
            # Real captured detail for display — written by the reader from
            # the same source frame, just resized to display resolution
            # instead of inference resolution. This is what replaced the old
            # "upscale the tiny inference frame" step and is why boxes/text
            # look sharp now instead of blurry.
            native_frame = frame_view(native_shm, display_shape, display_bytes, idx).copy()
            if xyxy is not None:
                raw_detections = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
            else:
                raw_detections = sv.Detections.empty()

            if raw_detections.class_id is not None:
                raw_detections = raw_detections[raw_detections.class_id == settings.PERSON_CLASS_ID]
            
            # The ONLY tracker.update_with_detections() call in the whole pipeline now.
            # process_frame() must not call it again — see step 3.
            detections = tracker.update_with_detections(raw_detections)
            if pred_recording_enabled and pred_store is not None:
                try:
                    try:
                        from src.engine.gt_store import DetectionRecord  # type: ignore
                    except ModuleNotFoundError:
                        from scripts.gt_store import DetectionRecord  # type: ignore

                    frame_num = _frame_count + 1  # same alignment caveat: use file-replay, not live RTSP
                    scale, pad_x, pad_y, _, _ = letterbox_params
                    if len(detections) > 0:
                        native_xyxy = detections.xyxy.astype(float).copy()
                        native_xyxy[:, [0, 2]] = (native_xyxy[:, [0, 2]] - pad_x) / scale
                        native_xyxy[:, [1, 3]] = (native_xyxy[:, [1, 3]] - pad_y) / scale
                    else:
                        native_xyxy = detections.xyxy

                    image_id = pred_store.insert_image(
                        video_path="clip.mp4",  # cosmetic, just match your GT --video name
                        frame_num=frame_num, width=settings.NATIVE_WIDTH, height=settings.NATIVE_HEIGHT,
                    )
                    pred_store.ensure_category(settings.PERSON_CLASS_ID, "person")
                    pred_store.insert_annotations(image_id, settings.NATIVE_WIDTH, settings.NATIVE_HEIGHT, [
                        DetectionRecord(
                            category_id=int(detections.class_id[i]),
                            bbox_xyxy=tuple(native_xyxy[i]),
                            score=float(detections.confidence[i]) if detections.confidence is not None else None,
                            extra={"tracker_id": int(detections.tracker_id[i])} if detections.tracker_id is not None else {},
                        ) for i in range(len(detections))
                    ])
                except Exception as e:
                    logger.warning(f"[PRED RECORD] write failed, disabling: {e}")
                    pred_recording_enabled = False
            _last_valid_detections = detections
            run_embedding = len(detections) > 0

        # Free the slot ONLY if it was a real frame — both frame and
        # native_frame have already been copied out above, so it's safe to
        # let the reader reuse this slot's memory in both rings now.
        if idx is not None:
            try:
                free_slots.put_nowait(idx)
            except queue.Full:
                pass  # should never happen but don't crash

        # Detections still come from inference on the small frame_shape
        # frame, so their coordinates need scaling to line up with
        # native_frame (display resolution) for drawing.
        render_frame = native_frame
        # Extract crops for embedding (before calling process_frame)
        precomputed_embeddings = None
        precomputed_crop_meta = None

        # ── Track-before-match gating (Step 3) ──
        # Real CCTV systems treat the tracker ID as the identity WITHIN a
        # camera and only re-run Re-ID when a track is NEW or its binding is
        # stale. Re-embedding a bound track every frame wastes OSNet cycles
        # AND lets pose jitter churn bindings. Policy:
        #   - unbound tracker (never matched)        → embed every frame
        #   - bound tracker, <REEMBED_INTERVAL since → SKIP embedding this frame
        #   - bound tracker, interval elapsed        → re-embed (gallery refresh)
        _now_gate = time.time()
        _gated_detections = []
        for det in detections:
            _det_box, _dm, _dc, _cls, _tid, _data = det
            if _tid is None:
                continue
            _last = _reembed_last.get(_tid, 0.0)
            if _tid in track_to_customer and (_now_gate - _last) < REEMBED_INTERVAL:
                continue  # bound and fresh — skip re-embedding
            _gated_detections.append(det)
            _reembed_last[_tid] = _now_gate

        if run_embedding and embed_input_queue is not None and embed_output_queue is not None:
            crops_onnx = []
            crop_meta_list = []
            for det in _gated_detections:
                det_box, det_mask, det_conf, class_id, tracker_id, data = det
                input_tensor, crop_box, center_point, bbox_w, bbox_h, crop_flag = preprocess_crop(
                    frame, det_box,
                    model_input_size=(256, 128),
                    torso_ratio=settings.TORSO_RATIO)
                
                if not crop_flag:
                    unique_visitors.add(tracker_id)
                    crops_onnx.append(input_tensor)
                    crop_meta_list.append((
                        crop_box, center_point, bbox_w, bbox_h,
                        int(tracker_id), det_conf))





            # ── Crop dump (Step 1) — save exactly what OSNet sees ──
            # (dump happens AFTER process_frame below, when we know which
            #  tracker_ids got new customer bindings this frame)
            if crops_onnx:
                logger.info(f"Shared embedder: sending {len(crops_onnx)} crops for cam {cam_id}")
                # Send crops to shared embedding worker
                request_id = f"emb_{cam_id}_{time.time()}"
                try:
                    embed_input_queue.put_nowait((request_id, cam_id, crops_onnx, crop_meta_list))
                    # Wait for embeddings from shared worker.
                    # OSNet takes 200-600ms per batch on CPU; use a generous
                    # timeout so the model doesn't race the frame timer. A too-
                    # short timeout silently kills identification (precomputed_
                    # embeddings stays None → Section 4 never runs → labels
                    # stay "identifying..." forever).
                    result_id, embeddings, crop_meta = embed_output_queue.get(timeout=10.0)
                    if result_id == request_id:
                        precomputed_embeddings = embeddings
                        precomputed_crop_meta = crop_meta
                        logger.info(f"Shared embedder: got {len(embeddings)} embeddings back")
                    else:
                        # Stale result (belongs to an older request): drain any
                        # additional stale entries, then treat as a miss — the
                        # next frame will re-request fresh embeddings.
                        logger.warning(
                            f"Shared embedder stale result for cam {cam_id}: "
                            f"{result_id} != {request_id}")
                        try:
                            while True:
                                embed_output_queue.get_nowait()
                        except queue.Empty:
                            pass
                except queue.Empty:
                    logger.warning(f"Shared embedder TIMEOUT (2s) for camera {cam_id} — "
                                   f"worker busy or dead")
                except queue.Full:
                    logger.warning(f"embed_input_queue FULL for camera {cam_id}")

        # ── Line-crossing detection (Phase 2) ──
        # Runs BEFORE process_frame so each ByteTrack trigger() sees fresh
        # detections. For each line zone, supervision's LineZone.trigger()
        # returns the new in/out counters since the last call — we diff the
        # counter and write one row per crossing. The customer_id bound at
        # crossing time is attached when Re-ID has already identified the
        # track (NULL otherwise; the join on customer_id in analytics
        # degrades gracefully for unidentified visitors).
        if line_zones and len(detections) > 0:
            for lz in line_zones:
                try:
                    in_count, out_count, in_dets, out_dets = lz.trigger_line(detections)
                    # trigger_line normalizes both supervision APIs to
                    # CUMULATIVE totals; diff against last-seen values.
                    _prev = getattr(lz, "_prev_in", 0), getattr(lz, "_prev_out", 0)
                    new_in  = in_count  - _prev[0]
                    new_out = out_count - _prev[1]
                    lz._prev_in = in_count     # type: ignore[attr-defined]
                    lz._prev_out = out_count   # type: ignore[attr-defined]
                    if new_in > 0 or new_out > 0:
                        now_ts = time.time()
                        for direction, dets_ in (("in", in_dets), ("out", out_dets)):
                            n = len(dets_) if hasattr(dets_, "__len__") else 0
                            # Per-crossing row; customer_id attached per crossing
                            # detection when the track is already identified.
                            for i in range(min(n, 10)):  # cap burst writes
                                cid = None
                                if hasattr(dets_, "tracker_id") and dets_.tracker_id is not None:
                                    tid = dets_.tracker_id[i]
                                    cid = track_to_customer.get(tid)
                                db_queue.put(("record_crossing",
                                              lz.zone_id, cam_id, direction, now_ts, cid))
                        logger.debug(
                            f"Line '{lz.name}' cam={cam_id}: +{new_in} in, +{new_out} out")
                except Exception as e:
                    logger.warning(f"Line zone '{lz.name}' trigger failed: {e}")

        # ── Crop dump (Step 1) — AFTER process_frame so the freshly bound
        # tracker_ids are visible in track_to_customer. Reads the function
        # attribute set by process_frame when a tracker binds to a new customer.
        _dump_crops(cam_id, frame, crop_meta_list, crop_dump_dir,
                            track_to_customer, _frame_count, crop_dump_every_n,
                            crop_dump_max, _crop_dump_counts,
                            identity_changed=True,
                            track_dist=True)
        
        # if crop_dump_enabled:
        #     _id_changed = getattr(process_frame, "_identity_changed", set())
        #     _tdist = getattr(process_frame, "_track_dist", {})
        #     if crops_onnx or _id_changed:
        #         _dump_crops(cam_id, frame, crop_meta_list, crop_dump_dir,
        #                     track_to_customer, _frame_count, crop_dump_every_n,
        #                     crop_dump_max, _crop_dump_counts,
        #                     identity_changed=_id_changed,
        #                     track_dist=_tdist)
        #         process_frame._identity_changed = set()  # consumed
        #     # _track_dist persists across frames — pruned inside process_frame

        annotated = process_frame(
            frame=frame,
            display_frame=render_frame,
            # scale=render_scale,
            scale=render_transform,
            detections=detections,
            tracker=tracker,
            embedder_session=None,  # No local session — using shared worker
            track_to_customer=track_to_customer,
            db_queue=db_queue,
            cam_id=cam_id,
            cam_label=cam_label,
            unique_visitors=unique_visitors,
            zones=zones,
            zone_annotators=zone_annotators,
            dwell_start=dwell_start,
            dwell_total=dwell_total,
            fps_monitor=fps_monitor,
            box_annotator=box_annotator,
            corner_annotator=corner_annotator,
            loiter_corner_annotator=loiter_corner_annotator,
            loiter_trace_annotator=loiter_trace_annotator,
            zone_box_annotators=zone_box_annotators,
            track_positions=track_positions,
            response_queue=response_queue,
            trace_annotator=trace_annotator,
            label_annotator=label_annotator,
            run_embedding=run_embedding,
            blur_annotator=blur_annotator,
            heatmap_accumulator=heatmap_accumulator,
            analytics_queue=analytics_queue,
            zone_ids=zone_ids,
            alert_queue=alert_queue,
            alert_limiter=alert_limiter,
            precomputed_embeddings=precomputed_embeddings,
            precomputed_crop_meta=precomputed_crop_meta,
            queue_detectors={z.zone_id: d for z, d in queue_zones} if queue_zones else None,
            queue_zone_names={z.zone_id: z.name for z, _ in queue_zones} if queue_zones else None,
        )

        # annotated is already at display resolution — process_frame drew
        # directly onto render_frame, no second resize needed here.
        output_buf = np.ndarray(display_shape, dtype=np.uint8, buffer=output_shm.buf)
        np.copyto(output_buf, annotated)

        # Signal generate() in main.py that a real annotated frame exists in
        # output_shm — switches the MJPEG stream from offline image to live.
        if not has_frame.value:
            has_frame.value = 1

        # Periodic zone reload (every 30 seconds)
        _frame_count += 1
        ssspath = os.path.join(crop_dump_dir,'cam3', f"{_frame_count}.jpg")
        cv2.imwrite(ssspath, annotated)
        
        
        
        if _frame_count % 300 == 0:  # ~300 frames at 10fps = 30 seconds
            now = time.time()
            if now - last_zone_reload > ZONE_RELOAD_INTERVAL:
                try:
                    with get_connection() as conn:
                        new_db_zones = zone_mgr.load_from_db(conn, cam_id)
                    zone_mgr.init_zones_for_camera(cam_id, dw, dh)
                    new_zones = [z._sv_zone for z in new_db_zones if z._sv_zone is not None]
                    new_zone_ids = [z.zone_id for z in new_db_zones if z._sv_zone is not None]
                    if new_zone_ids != zone_ids:
                        zones = new_zones
                        zone_ids = new_zone_ids
                        # Recreate annotators
                        zone_annotators = [
                            sv.PolygonZoneAnnotator(
                                zone=zone,
                                color=colors.by_idx(index),
                                thickness=1,
                                text_thickness=2,
                                text_scale=1
                            ) for index, zone in enumerate(zones)]
                        zone_box_annotators = [
                            sv.BoxAnnotator(
                                color=colors.by_idx(index),
                                thickness=1,
                            ) for index in range(len(zones))]
                        logger.info(f"Reloaded {len(zones)} zones for camera {cam_id}")
                except Exception as e:
                    logger.error(f"Zone reload failed for camera {cam_id}: {e}")
                last_zone_reload = now

    if pred_store is not None:
        pred_store.commit()
        pred_store.export_coco_json(f"comparison_outputs/pred_cam_{cam_id}.json")
        pred_store.close()

    input_shm.close()
    native_shm.close()
    output_shm.close()

def batched_detector_worker(
    frame_ready_queue,   # mp.Queue of (cam_id, idx)  — frames ready for detection
    det_queues,          # dict[cam_id -> mp.Queue]   — where to send results
    free_slots_queues,
    shm_names,           # dict[cam_id -> str]        — shared memory names
    frame_shape,         # (H, W, C) — same for all cameras
    frame_bytes,         # int
    stop_event,
    batch_timeout=0.15,  # 150ms — enough for 3 unsynchronized RTSP cameras
):
    """
    Single process that owns ONE YOLO session.
    Collects frames from all cameras, runs one batched inference,
    routes detections back to each camera's det_queue.
    """
    # Attach to all shared memory blocks
    shm_blocks = {
        cam_id: shared_memory.SharedMemory(name=name)
        for cam_id, name in shm_names.items()
    }
    # n_cams is read at spawn time from the dict snapshot — this is the correct
    # number of cameras this detector instance was started for. Do NOT use
    # len(shm_blocks) inside the loop as a wait target; use it only as the
    # max batch size. Waiting for exactly n_cams frames would deadlock if a
    # camera is removed and its reader stops producing — but since we restart
    # the batched detector on every add/remove, n_cams is always accurate for
    # the lifetime of this process.
    n_cams     = len(shm_blocks)
    detector   = get_detector()   # one YOLO session for ALL cameras
    max_batch  = min(n_cams, int(os.getenv("MAX_BATCH_SIZE", "8")))

    while not stop_event.is_set():

        # ── Collect a batch: wait up to batch_timeout for frames ──────────
        pending = {}   # cam_id -> slot_idx
        deadline = time.time() + batch_timeout

        while len(pending) < max_batch:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                cam_id, idx = frame_ready_queue.get(timeout=remaining)
                pending[cam_id] = idx
            except queue.Empty:
                break

        if not pending:
            continue

        # ── Build frame list in a stable order ───────────────────────────
        cam_order = list(pending.keys())
        frames    = []
        for cam_id in cam_order:
            idx  = pending[cam_id]
            shm  = shm_blocks[cam_id]
            frame = frame_view(shm, frame_shape, frame_bytes, idx)
            frames.append(frame.copy())   # copy out of shm before inference

        # ── Single batched inference ──────────────────────────────────────
        detections_list = detector.predict_batch(frames)   # list[sv.Detections]

        # ── Route results back to each camera's det_queue ─────────────────
        logger.debug(f"Batch inference: {len(detections_list)} results from {len(frames)} frames")
        for cam_id, det, frame in zip(cam_order, detections_list, frames):
            idx = pending[cam_id]
            xyxy       = det.xyxy        if len(det) > 0 else None
            confidence = det.confidence  if len(det) > 0 else None
            class_id   = det.class_id   if len(det) > 0 else None
            logger.debug(f"  cam={cam_id} idx={idx} detections={len(det) if det else 0}")
            try:
                # idx is always a real int here — batched detector only
                # receives real frames from frame_ready_queue
                det_queues[cam_id].put_nowait((idx, xyxy, confidence, class_id))
            except queue.Full:
                # Embedder backed up — we must free the slot here
                # or it leaks and free_slots empties permanently
                # We need the free_slots queue for this camera
                # (see Step 4 below for how to pass it)
                free_slots_queues[cam_id].put_nowait(idx)

    for shm in shm_blocks.values():
        shm.close()