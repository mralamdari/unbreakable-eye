"""
generate_predictions.py
------------------------
Structurally identical to generate_ground_truth.py, but runs your
PRODUCTION detector (src.vision.factory.get_detector()) instead of the
oracle model, and writes to its own SQLite/JSON — same schema as GT, via
the same GroundTruthStore.

Why a separate offline script instead of hooking into the live
embedder_worker (what we tried before): the live pipeline path involves
shared memory, multiprocessing, and a letterbox->display coordinate
transform, all of which are easy to get subtly wrong and hard to debug
when the output is "nothing." This script reads the clip directly with
cv2.VideoCapture — same as the GT script did — so predictions.json ends
up in the exact same coordinate space as ground_truth.json by
construction, no transform-matching required.

IMPORTANT — mirroring production preprocessing:
Your batched_detector_worker receives frames that were already resized
+ letterboxed to settings.FRAME_SHAPE by the reader before the detector
ever sees them (see _write_frame_to_slot_letterboxed in pipeline.py).
So this script does the same letterbox step before calling
detector.predict_batch([...]), then undoes JUST that letterbox (not a
display-resolution rescale — there's no "display" here) to get boxes
back into the frame's native pixel coordinates, i.e. exactly the space
cv2.VideoCapture read the frame in, i.e. exactly what ground_truth.json
uses. If your production reader does anything else to the frame before
detection (color conversion, different padding color, etc.), mirror
that here too or the numbers won't be representative.

Usage:
    python generate_predictions.py \
        --video data/cr.mp4 \
        --db data/predictions.sqlite \
        --export-coco data/predictions.json
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
from gt_store import DetectionRecord, GroundTruthStore

CLASS_NAMES = {
    0: "person",
}

PERSON_CLASS_ID = 0


def _letterbox_transform(src_h, src_w, dst_h, dst_w):
    """Copied verbatim from pipeline.py's _letterbox_transform — keep in
    sync if that changes. Duplicated (not imported) so this script has
    no dependency on the multiprocess pipeline module."""
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = round(src_w * scale)
    new_h = round(src_h * scale)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    return scale, pad_x, pad_y, new_w, new_h


def _letterbox_frame(frame, dst_h, dst_w, letterbox_params):
    scale, pad_x, pad_y, new_w, new_h = letterbox_params
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    out = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
    out[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return out


def _undo_letterbox_xyxy(xyxy, letterbox_params):
    """Inverse of _letterbox_transform — maps inference-space boxes back
    to the original frame's pixel coordinates (NOT a display rescale)."""
    scale, pad_x, pad_y, _, _ = letterbox_params
    xyxy = xyxy.astype(float).copy()
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / scale
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / scale
    return xyxy


def build_production_detector():
    """Your actual production detector, built the same way batched_detector_worker
    builds it. If get_detector() takes args in your codebase, add them here."""
    from src.vision.factory import get_detector

    return get_detector()


def class_name_for(class_id: int) -> str:
    return CLASS_NAMES.get(int(class_id), str(int(class_id)))


def process_video(
    detector,
    video_path: str,
    db_path: str,
    frame_shape_hw: tuple[int, int],
    frame_stride: int = 1,
    resume: bool = True,
    max_frames: int | None = None,
    with_tracker: bool = False,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    dst_h, dst_w = frame_shape_hw
    letterbox_params = _letterbox_transform(src_h, src_w, dst_h, dst_w)

    tracker = None
    if with_tracker:
        import supervision as sv

        tracker = sv.ByteTrack(lost_track_buffer=180)  # match embedder_worker's config

    print(f"Predictions pass: {video_path}")
    print(f"  {src_w}x{src_h} @ {src_fps:.1f} fps, {total} frames")
    print(f"  Letterboxing to {dst_w}x{dst_h} before detection (matches production reader)")
    print(
        f"  DB: {db_path}  (frame_stride={frame_stride}, resume={resume}, tracker={with_tracker})\n"
    )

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

            letterboxed = _letterbox_frame(frame, dst_h, dst_w, letterbox_params)
            dets_list = detector.predict_batch([letterboxed])  # same call production uses
            dets = dets_list[0]

            if len(dets) > 0:
                if dets.class_id is not None:
                    pass
                # keep all classes stored (symmetry with GT script) — filter at compare time
                native_xyxy = _undo_letterbox_xyxy(dets.xyxy, letterbox_params)
            else:
                native_xyxy = dets.xyxy

            if with_tracker and len(dets) > 0:
                # Track in inference space (consistent with production), then
                # undo letterbox on the tracked result for storage.
                tracked = tracker.update_with_detections(dets)
                native_xyxy = (
                    _undo_letterbox_xyxy(tracked.xyxy, letterbox_params)
                    if len(tracked) > 0
                    else tracked.xyxy
                )
                class_ids = tracked.class_id
                confidences = tracked.confidence
                tracker_ids = tracked.tracker_id
            else:
                class_ids = dets.class_id
                confidences = dets.confidence
                tracker_ids = [None] * len(dets)

            image_id = store.insert_image(
                video_path=video_path,
                frame_num=frame_num,
                width=src_w,
                height=src_h,
                timestamp_sec=frame_num / src_fps,
            )

            records = []
            n = len(native_xyxy)
            for i in range(n):
                x1, y1, x2, y2 = [float(v) for v in native_xyxy[i]]
                cls_id = int(class_ids[i]) if class_ids is not None else -1
                score = float(confidences[i]) if confidences is not None else None
                tid = tracker_ids[i] if with_tracker else None
                store.ensure_category(cls_id, class_name_for(cls_id))
                records.append(
                    DetectionRecord(
                        category_id=cls_id,
                        bbox_xyxy=(x1, y1, x2, y2),
                        score=score,
                        extra={"tracker_id": int(tid)} if tid is not None else {},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", required=True, help="Same recorded clip you ran generate_ground_truth.py on"
    )
    parser.add_argument("--db", required=True, help="Output SQLite path")
    parser.add_argument(
        "--frame-h",
        type=int,
        default=None,
        help="Inference height (defaults to settings.FRAME_SHAPE[0])",
    )
    parser.add_argument(
        "--frame-w",
        type=int,
        default=None,
        help="Inference width (defaults to settings.FRAME_SHAPE[1])",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--with-tracker",
        action="store_true",
        help="Run ByteTrack too (off by default — GT is untracked, keep this apples-to-apples first)",
    )
    parser.add_argument("--export-coco", default=None)
    args = parser.parse_args()

    if args.frame_h is None or args.frame_w is None:
        from src.core.config import settings

        dst_h, dst_w = settings.FRAME_SHAPE[0], settings.FRAME_SHAPE[1]
    else:
        dst_h, dst_w = args.frame_h, args.frame_w

    detector = build_production_detector()
    process_video(
        detector=detector,
        video_path=args.video,
        db_path=args.db,
        frame_shape_hw=(dst_h, dst_w),
        frame_stride=args.frame_stride,
        resume=not args.no_resume,
        max_frames=args.max_frames,
        with_tracker=args.with_tracker,
    )

    if args.export_coco:
        store = GroundTruthStore(args.db)
        store.export_coco_json(args.export_coco, video_path=args.video)
        store.close()
        print(f"Also exported COCO JSON -> {args.export_coco}")


if __name__ == "__main__":
    main()
