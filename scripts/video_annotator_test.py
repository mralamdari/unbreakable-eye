import argparse
import cv2
import numpy as np
import supervision as sv

# PERSON_CLASS_ID = 1   # RFDetr - openvino
PERSON_CLASS_ID = 0   # Others

def build_annotators(line_thickness: int):
    palette = sv.ColorPalette.from_hex([
        "#2EC4B6", "#5C6BC0", "#FF7F66", "#66BB6A",
        "#AB47BC", "#26C6DA", "#EC7063", "#42A5F5",
    ])
    return dict(
        box=sv.BoxAnnotator(
            color=palette,
            color_lookup=sv.ColorLookup.TRACK,
            thickness=line_thickness,
        ),
        label=sv.LabelAnnotator(
            color=palette,
            color_lookup=sv.ColorLookup.TRACK,
            text_color=sv.Color.BLACK,
            text_scale=0.55,
            text_thickness=1,
            text_padding=4,
        ),
        trace=sv.TraceAnnotator(
            color=palette,
            color_lookup=sv.ColorLookup.TRACK,
            trace_length=40,
            thickness=max(1, line_thickness - 1),
        ),
    )


def build_label(tracker_id, confidence, class_id, dwell_seconds: float) -> str:
    """
    What gets printed on each bounding box:
        T:7  cls:0  conf:0.82  dwell:4s
    T          = ByteTrack tracker ID
    cls        = raw class_id from the model
    conf       = detector confidence (not tracker confidence)
    dwell      = seconds this tracker ID has been continuously visible
    """
    parts = []
    if tracker_id is not None:
        parts.append(f"T:{int(tracker_id)}")
    parts.append(f"cls:{int(class_id)}")
    if confidence is not None:
        parts.append(f"conf:{float(confidence):.2f}")
    parts.append(f"dwell:{dwell_seconds:.0f}s")
    return "  ".join(parts)


def draw_stats_panel(frame: np.ndarray, stats: dict) -> np.ndarray:
    """
    Top-left semi-transparent panel with per-frame aggregate numbers.
    Drawn with plain cv2 so there is no PIL/font dependency.
    """
    lines = [
        f"Frame:      {stats['frame_num']}",
        f"FPS:        {stats['fps']:.1f}",
        f"Raw dets:   {stats['raw_dets']}   (all classes before filter)",
        f"Person det: {stats['person_dets']}   (after class filter)",
        f"Tracks:     {stats['tracks']}   (ByteTrack active)",
        f"Unique IDs: {stats['unique_ids']}   (cumulative)",
        f"Conf  min:  {stats['conf_min']:.2f}",
        f"Conf  max:  {stats['conf_max']:.2f}",
        f"Conf  avg:  {stats['conf_avg']:.2f}",
    ]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    fscale     = 0.5
    fthick     = 1
    pad        = 8
    line_h     = 20
    panel_w    = 340
    panel_h    = pad * 2 + line_h * len(lines)

    # Dark semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(lines):
        y = 10 + pad + (i + 1) * line_h
        # First line (frame number) in white, rest in light gray
        color = (255, 255, 255) if i == 0 else (180, 200, 210)
        cv2.putText(frame, line, (18, y), font, fscale, color, fthick, cv2.LINE_AA)

    return frame


# def run(model, video_path: str, output_path: str):
#     tracker = sv.ByteTrack(lost_track_buffer=90)
#     fps_mon = sv.FPSMonitor()

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise FileNotFoundError(f"Cannot open video: {video_path}")

#     src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
#     total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

#     line_thickness = max(2, round(src_h * 0.003))
#     annotators = build_annotators(line_thickness)

#     writer = cv2.VideoWriter(
#         output_path,
#         cv2.VideoWriter_fourcc(*"mp4v"),
#         src_fps,
#         (src_w, src_h),
#     )

#     # Per-tracker dwell tracking: tracker_id -> first_seen timestamp
#     dwell_start: dict[int, float] = {}
#     unique_ids:  set[int]         = set()
#     frame_num = 0
#     import time

#     print(f"Processing {total} frames  ({src_w}×{src_h} @ {src_fps:.1f} fps)")
#     print(f"Output → {output_path}\n")

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         frame_num += 1
#         now = time.time()
#         fps_mon.tick()

#         # ── 1. Detect ────────────────────────────────────────────────────
#         raw_dets = model.predict(frame)
#         raw_count = len(raw_dets)

#         # ── 2. Filter to persons only ────────────────────────────────────
#         if raw_dets.class_id is not None:
#             person_dets = raw_dets[raw_dets.class_id == PERSON_CLASS_ID]
#         else:
#             person_dets = raw_dets
#         person_count = len(person_dets)

#         # ── 3. Track ─────────────────────────────────────────────────────
#         tracked = tracker.update_with_detections(person_dets)

#         # ── 4. Dwell + unique ID bookkeeping ─────────────────────────────
#         active_ids = set()
#         for tid in (tracked.tracker_id if len(tracked.tracker_id) > 0 else []):
#             if tid is None:
#                 continue
#             active_ids.add(int(tid))
#             unique_ids.add(int(tid))
#             if int(tid) not in dwell_start:
#                 dwell_start[int(tid)] = now

#         # Clean up dwell for IDs that left
#         gone = set(dwell_start) - active_ids
#         for tid in gone:
#             del dwell_start[tid]

#         # ── 5. Build per-box labels ───────────────────────────────────────
#         labels = []
#         for det in tracked:
#             _, _, conf, cls, tid, _ = det
#             dwell = now - dwell_start.get(int(tid), now) if tid is not None else 0.0
#             labels.append(build_label(tid, conf, cls, dwell))

#         # ── 6. Annotate ───────────────────────────────────────────────────
#         annotated = frame.copy()
#         if len(tracked) > 0:
#             annotated = annotators["trace"].annotate(annotated, tracked)
#             annotated = annotators["box"].annotate(annotated, tracked)
#             annotated = annotators["label"].annotate(annotated, tracked, labels)

#         # ── 7. Stats panel ────────────────────────────────────────────────
#         confs = list(tracked.confidence) if tracked.confidence is not None else []
#         stats = dict(
#             frame_num   = frame_num,
#             fps         = fps_mon.fps,
#             raw_dets    = raw_count,
#             person_dets = person_count,
#             tracks      = len(tracked),
#             unique_ids  = len(unique_ids),
#             conf_min    = min(confs) if confs else 0.0,
#             conf_max    = max(confs) if confs else 0.0,
#             conf_avg    = sum(confs) / len(confs) if confs else 0.0,
#         )
#         annotated = draw_stats_panel(annotated, stats)

#         writer.write(annotated)

#         if frame_num % 30 == 0 or frame_num == 1:
#             print(
#                 f"  frame {frame_num:>5}/{total}  "
#                 f"raw={raw_count}  persons={person_count}  "
#                 f"tracks={len(tracked)}  fps={fps_mon.fps:.1f}"
#             )

#     cap.release()
#     writer.release()
#     print(f"\nDone. {frame_num} frames written to {output_path}")

import time
import threading
import cv2
import supervision as sv
from collections import deque

# Thread-safe frame buffer — generator reads from here
_frame_buffer: deque = deque(maxlen=2)   # maxlen=2: always keep only the latest frame
_stream_active = threading.Event()

def run(model, rtsp_url: str, output_path: str, duration_seconds: int = 60*4):
    tracker    = sv.ByteTrack(lost_track_buffer=90)
    fps_mon    = sv.FPSMonitor()
    annotators = build_annotators(line_thickness=2)

    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        raise ConnectionError(f"Cannot open stream: {rtsp_url}")

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    line_thickness = max(2, round(src_h * 0.003))
    annotators = build_annotators(line_thickness)

    # ── VideoWriter — saves every annotated frame to disk ────────────────
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        src_fps,
        (src_w, src_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video at: {output_path}")

    dwell_start: dict[int, float] = {}
    unique_ids:  set[int]         = set()
    frame_num = 0

    deadline = time.time() + duration_seconds
    _stream_active.set()

    print(f"Streaming from {rtsp_url}")
    print(f"Saving annotated output → {output_path}")
    print(f"Will stop after {duration_seconds}s\n")

    try:
        while time.time() < deadline:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or frame read failed — stopping.")
                break

            frame_num += 1
            now = time.time()
            fps_mon.tick()

            # ── 1. Detect ────────────────────────────────────────────────
            raw_dets  = model.predict(frame)
            raw_count = len(raw_dets)

            # ── 2. Filter to persons ─────────────────────────────────────
            person_dets = (
                raw_dets[raw_dets.class_id == PERSON_CLASS_ID]
                if raw_dets.class_id is not None
                else raw_dets
            )
            person_count = len(person_dets)

            # ── 3. Track ─────────────────────────────────────────────────
            tracked = tracker.update_with_detections(person_dets)

            # ── 4. Dwell + unique ID bookkeeping ─────────────────────────
            active_ids = set()
            for tid in (tracked.tracker_id if len(tracked.tracker_id) > 0 else []):
                if tid is None:
                    continue
                tid = int(tid)
                active_ids.add(tid)
                unique_ids.add(tid)
                dwell_start.setdefault(tid, now)

            for tid in set(dwell_start) - active_ids:
                del dwell_start[tid]

            # ── 5. Labels ────────────────────────────────────────────────
            labels = []
            for det in tracked:
                _, _, conf, cls, tid, _ = det
                dwell = now - dwell_start.get(int(tid), now) if tid is not None else 0.0
                labels.append(build_label(tid, conf, cls, dwell))

            # ── 6. Annotate ───────────────────────────────────────────────
            annotated = frame.copy()
            if len(tracked) > 0:
                annotated = annotators["trace"].annotate(annotated, tracked)
                annotated = annotators["box"].annotate(annotated, tracked)
                annotated = annotators["label"].annotate(annotated, tracked, labels)

            # ── 7. Stats panel ────────────────────────────────────────────
            confs = list(tracked.confidence) if tracked.confidence is not None else []
            stats = dict(
                frame_num   = frame_num,
                fps         = fps_mon.fps,
                raw_dets    = raw_count,
                person_dets = person_count,
                tracks      = len(tracked),
                unique_ids  = len(unique_ids),
                conf_min    = min(confs) if confs else 0.0,
                conf_max    = max(confs) if confs else 0.0,
                conf_avg    = sum(confs) / len(confs) if confs else 0.0,
            )
            annotated = draw_stats_panel(annotated, stats)

            # ── 8. Save frame to disk + push to stream buffer ─────────────
            writer.write(annotated)   # ← saves to output_path every frame

            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                _frame_buffer.append(buf.tobytes())

            if frame_num % 30 == 0 or frame_num == 1:
                elapsed = time.time() - (deadline - duration_seconds)
                print(
                    f"  frame {frame_num:>5}  "
                    f"elapsed={elapsed:.0f}s/{duration_seconds}s  "
                    f"raw={raw_count}  persons={person_count}  "
                    f"tracks={len(tracked)}  fps={fps_mon.fps:.1f}"
                )

    finally:
        cap.release()
        writer.release()   # ← flushes and closes the file
        _stream_active.clear()
        print(f"\nDone. {frame_num} frames written to {output_path}")

def generate():
    """
    MJPEG generator for FastAPI StreamingResponse or Flask Response.

    Usage (FastAPI):
        @app.get("/stream")
        def stream():
            t = threading.Thread(target=run, args=(model, rtsp_url), daemon=True)
            t.start()
            return StreamingResponse(generate(),
                                     media_type="multipart/x-mixed-replace; boundary=frame")
    """
    while _stream_active.is_set() or _frame_buffer:
        if _frame_buffer:
            frame_bytes = _frame_buffer[-1]   # always grab the newest
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
        time.sleep(0.033)   # ~30 fps ceiling to the browser





















from loguru import logger
from src.core.config import settings, ModelType
from src.vision.detectors.yolox import YOLOXDetector
from src.vision.model_resolver import resolve_model_path
from src.vision.detectors.hf import HFTransformerDetector
from src.vision.detectors.openvino import OpenVinoDetector
from src.vision.detectors.ultralytics_yolo import UltralyticsDetector
from src.vision.detectors.ultralytics_yolo_onnx import UltralyticsONNXDetector
import time

arch = settings.MODEL_ARCH
conf = settings.CONF_THRESHOLD
device = settings.DEVICE.value # Get the string value from Enum
iou_thres = settings.IOU_THRES
nms_thres = settings.NMS_THRESHOLD
t0 = time.time()
model_local_path = resolve_model_path()
t1 = time.time()
print(f"1: Model Path Accuaired in : {t1- t0:.4f} Seconds, {model_local_path}")
model = YOLOXDetector(model_path=model_local_path,
                      conf_thresh=conf,
                      nms_thresh=nms_thres)
# model = HFTransformerDetector(
#     model_path=model_local_path,
#     conf_thresh=conf,
#     model_name=arch,
#     input_dim=(640,640),
#     # input_dim=(540,540),
#     )

# model =  OpenVinoDetector(
#         model_path=model_local_path, 
#         conf_thresh=conf, 
#         device=device.upper()
#     )
# model =  UltralyticsDetector(
#         model_path=model_local_path, 
#         conf_thresh=conf, 
#         device=device
#     )
# model = UltralyticsONNXDetector(
#         model_path=model_local_path, 
#         conf_thresh=conf,
#         iou_thres=iou_thres, 
#         device=device
#     )

# run(model, 'data/cr.mp4', 'data/annotated_videos/openvino_STREAM.mp4')
run(model, 'rtsp://localhost:8554/live.stream', 'data/annotated_videos/yolox_m_STREAM.mp4', 60)



        
        
        
# # 1. You already have this:
# python scripts/generate_ground_truth.py --video data/cr.mp4 --db data/annotated_videos/gt.sqlite --export-coco data/MY_ground_truth.json

# # 2. New — same clip, your production detector this time:
# python scripts/generate_predictions.py --video data/cr.mp4 --db pred.sqlite --export-coco data/MY_predictions.json

# # 3. Diff them:
# python scripts/compare_gt_predictions.py --gt data/MY_ground_truth.json --pred data/MY_predictions.json --out-mismatches data/MY_mismatches.jsonl        
        
        
        
        
        
        