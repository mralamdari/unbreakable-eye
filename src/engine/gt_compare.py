"""
gt_compare.py
-------------
Per-frame ground-truth diff for the live pipeline. Loads the COCO-style
JSON produced by gt_store.export_coco_json() and, for each processed
frame, IoU-matches the pipeline's raw (pre-tracker) person detections
against the oracle's ground truth for that frame.

Any GT box the pipeline didn't match is logged as `missed_by_pipeline` —
that's the "pipeline bug, full stop, no manual labeling needed" signal
from the plan. `extra_by_pipeline` (pipeline found something GT didn't)
is NOT automatically a false positive — the oracle model has its own
misses, so treat that list as "worth a look," not as gospel.

Designed to be loaded once per long-running worker process (module-level
cache keyed by file path) since embedder_worker is a per-camera process
that lives for the life of the stream, not per-frame.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict

import numpy as np
from loguru import logger

_GT_CACHE: dict[str, dict] = {}
_GT_LOCK = threading.Lock()


def load_ground_truth(coco_json_path: str, category_id: int = 0) -> dict:
    """Load + cache a COCO-style GT file.
    Returns {frame_num: [(x1, y1, x2, y2, score), ...]} filtered to category_id.
    """
    with _GT_LOCK:
        if coco_json_path in _GT_CACHE:
            return _GT_CACHE[coco_json_path]

        with open(coco_json_path) as f:
            coco = json.load(f)

        image_id_to_frame = {img["id"]: img["frame_num"] for img in coco["images"]}
        by_frame = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["category_id"] != category_id:
                continue
            frame_num = image_id_to_frame.get(ann["image_id"])
            if frame_num is None:
                continue
            x, y, w, h = ann["bbox"]
            by_frame[frame_num].append((x, y, x + w, y + h, ann.get("score")))

        by_frame = dict(by_frame)
        _GT_CACHE[coco_json_path] = by_frame
        logger.info(
            f"[GT] loaded {len(by_frame)} frames / "
            f"{sum(len(v) for v in by_frame.values())} boxes from {coco_json_path}"
        )
        return by_frame


def _iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compare_frame_to_gt(
    frame_num: int,
    pred_xyxy_native,
    gt_by_frame: dict,
    iou_threshold: float = 0.5,
    min_gt_score: float = 0.0,
) -> dict:
    """
    Greedy IoU match, one frame.

    pred_xyxy_native: Nx4 array — pipeline boxes ALREADY converted into the
        same pixel space the ground truth was generated in (see the
        embedder_worker patch — this is native/display resolution, not
        inference resolution).
    """
    gt_boxes = [b for b in gt_by_frame.get(frame_num, []) if (b[4] is None or b[4] >= min_gt_score)]
    pred_boxes = list(pred_xyxy_native) if pred_xyxy_native is not None else []

    matched_gt, matched_pred = set(), set()
    pairs = []
    for gi, gb in enumerate(gt_boxes):
        for pi, pb in enumerate(pred_boxes):
            iou = _iou(gb, pb)
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)  # highest IoU first
    for iou, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)

    return {
        "frame_num": frame_num,
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "matched": len(matched_gt),
        "missed_by_pipeline": [gt_boxes[gi] for gi in range(len(gt_boxes)) if gi not in matched_gt],
        "extra_by_pipeline": [
            pred_boxes[pi] for pi in range(len(pred_boxes)) if pi not in matched_pred
        ],
    }


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} not serializable")


class MismatchLogger:
    """One JSONL file per camera (path includes cam_id), flushed every
    write — safe across the multiprocessing workers since each process
    owns its own file, no shared-write contention."""

    def __init__(self, out_path: str):
        self.out_path = out_path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self._fh = open(out_path, "a")

    def log(self, cam_id, result: dict) -> None:
        if not result["missed_by_pipeline"]:
            return
        self._fh.write(
            json.dumps({"cam_id": cam_id, **result}, default=convert_to_serializable) + "\n"
        )

        self._fh.flush()
        logger.warning(
            f"[GT DIFF] cam={cam_id} frame={result['frame_num']}: "
            f"pipeline missed {len(result['missed_by_pipeline'])} GT person(s) "
            f"(gt={result['gt_count']}, pred={result['pred_count']})"
        )

    def close(self) -> None:
        self._fh.close()
