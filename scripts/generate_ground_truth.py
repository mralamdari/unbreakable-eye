"""
generate_ground_truth.py
-------------------------
Runs your "biggest/most accurate" model over a RECORDED CLIP (not the RTSP
stream — GT needs a fixed, replayable source with stable frame indices),
frame by frame, with NO tracker, and writes every raw detection to a
GroundTruthStore (SQLite, COCO-style schema).

This is deliberately the "standalone script" from the plan we discussed:
clean preprocess -> model.predict() -> store. No filtering to person-only,
no NMS-across-classes tricks, no tracker smoothing — we want the fullest
possible detection set so the pipeline diff isn't fighting config
mismatches. Filter by class/score later, at comparison time, from the
stored data.

Usage:
    python generate_ground_truth.py \
        --video data/cr.mp4 \
        --db comparison_outputs/ground_truth.sqlite \
        --conf 0.10

Notes on the --conf default:
    We default to a LOWER confidence threshold than your pipeline's
    settings.CONF_THRESHOLD on purpose. Ground truth should catch
    borderline cases too; the `score` column lets you filter to
    "GT @ conf >= 0.5" etc. at comparison time without re-running the
    oracle model. If you want strict parity instead, pass --conf to match
    your pipeline exactly.
"""

from __future__ import annotations

import time

import cv2
from gt_store import DetectionRecord, GroundTruthStore

# ID -> class name for your model's label space. Edit this to match
# whatever the oracle model actually outputs (fill in the rest of your
# classes here). Unmapped ids fall back to str(id) automatically.
CLASS_NAMES = {
    0: "person",
}


def build_oracle_model():
    """
    Instantiate the "biggest model you have" as the ground-truth oracle.

    Uses the SAME factory as production (get_detector) so the oracle is
    selected by MODEL_ARCH/MODEL_ID env vars — no hardcoded detector class.
    Run it with env overrides for a bigger-than-production model + low conf:

        MODEL_ARCH=yolo_onnx MODEL_ID=models/yolo_onnx/yolo12m.onnx \
        CONF_THRESHOLD=0.10 python scripts/generate_ground_truth.py

    (A previous version hardcoded YOLOXDetector here — which crashed with a
    shape mismatch whenever MODEL_ID pointed at a YOLOv8-layout ONNX.)
    """
    from src.vision.factory import get_detector

    return get_detector()


def class_name_for(class_id: int) -> str:
    return CLASS_NAMES.get(int(class_id), str(int(class_id)))


def process_video(
    model,
    video_path: str,
    db_path: str,
    frame_stride: int = 1,
    resume: bool = True,
    max_frames: int | None = None,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Ground-truth pass: {video_path}")
    print(f"  {src_w}x{src_h} @ {src_fps:.1f} fps, {total} frames")
    print(f"  DB: {db_path}  (frame_stride={frame_stride}, resume={resume})\n")

    store = GroundTruthStore(db_path)
    existing_frames = set(store.get_frame_numbers(video_path)) if resume else set()
    if existing_frames:
        print(f"  Resuming: {len(existing_frames)} frames already in DB, will skip those.\n")

    frame_num = 0
    written = 0
    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1

            if max_frames is not None and frame_num > max_frames:
                break
            if (frame_num - 1) % frame_stride != 0:
                continue
            if frame_num in existing_frames:
                continue

            dets = model.predict(frame)  # sv.Detections, ALL classes, no filtering

            image_id = store.insert_image(
                video_path=video_path,
                frame_num=frame_num,
                width=src_w,
                height=src_h,
                timestamp_sec=frame_num / src_fps,
            )

            records = []
            n = len(dets)
            for i in range(n):
                x1, y1, x2, y2 = [float(v) for v in dets.xyxy[i]]
                cls_id = int(dets.class_id[i]) if dets.class_id is not None else -1
                score = float(dets.confidence[i]) if dets.confidence is not None else None
                store.ensure_category(cls_id, class_name_for(cls_id))
                records.append(
                    DetectionRecord(
                        category_id=cls_id,
                        bbox_xyxy=(x1, y1, x2, y2),
                        score=score,
                        extra={},  # room for model-specific extras later
                    )
                )

            store.insert_annotations(image_id, src_w, src_h, records)
            written += 1

            if written % 50 == 0:
                store.commit()

            if frame_num % 30 == 0 or frame_num == 1:
                elapsed = time.time() - t_start
                fps_proc = frame_num / elapsed if elapsed > 0 else 0.0
                print(f"  frame {frame_num:>6}/{total}  dets={n:<3}  processed_fps={fps_proc:.1f}")
    finally:
        store.commit()
        store.close()
        cap.release()

    print(f"\nDone. {written} frames written to {db_path} in {time.time() - t_start:.1f}s")


model = build_oracle_model()
process_video(
    model=model,
    video_path="data/cr.mp4",
    db_path="comparison_outputs/gt_match.db",
    frame_stride=1,
    resume=False,
    max_frames=10000,
)

store = GroundTruthStore("comparison_outputs/gt_match.db")
store.export_coco_json("comparison_outputs/gt_match.json", video_path="data/cr.mp4")
store.close()
print(f"Also exported COCO JSON -> {'data'}")
