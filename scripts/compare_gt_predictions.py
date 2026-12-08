"""
compare_gt_predictions.py
---------------------------
Direct offline diff of two COCO-style JSON files (produced by
gt_store.export_coco_json — ground_truth.json from generate_ground_truth.py,
predictions.json from generate_predictions.py). Both are already in the
same native-pixel coordinate space by construction, so this is a plain
frame-by-frame IoU match — no live pipeline, no shared memory, no
transform-guessing.

This replaces the earlier live-hook approach (gt_compare.py / MismatchLogger)
for getting real numbers: since both inputs are complete files (not a
miss-only log), precision, recall, and F1 are all directly computable —
no "clean frames weren't logged" gap.

Usage:
    python compare_gt_predictions.py \
        --gt ground_truth.json \
        --pred predictions.json \
        --category-id 0 \
        --iou 0.5 \
        --out-mismatches mismatches.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict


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


def _area(box):
    x1, y1, x2, y2 = box[:4]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _size_bucket(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def load_by_frame(coco_path, category_id):
    """Returns {frame_num: [(x1,y1,x2,y2,score), ...]} for one COCO file."""
    coco = json.load(open(coco_path))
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
    all_frame_nums = set(image_id_to_frame.values())
    return dict(by_frame), all_frame_nums


def match_frame(gt_boxes, pred_boxes, iou_threshold):
    matched_gt, matched_pred = set(), set()
    pairs = []
    for gi, gb in enumerate(gt_boxes):
        for pi, pb in enumerate(pred_boxes):
            iou = _iou(gb, pb)
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)
    for iou, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
    missed = [gt_boxes[gi] for gi in range(len(gt_boxes)) if gi not in matched_gt]
    extra = [pred_boxes[pi] for pi in range(len(pred_boxes)) if pi not in matched_pred]
    return matched_gt, matched_pred, missed, extra


def compare(gt_path, pred_path, category_id=0, iou_threshold=0.5, out_mismatches=None):
    gt_by_frame, gt_frame_nums = load_by_frame(gt_path, category_id)
    pred_by_frame, pred_frame_nums = load_by_frame(pred_path, category_id)

    # ── Coverage check first — this matters as much as the metrics ──
    missing_from_pred = gt_frame_nums - pred_frame_nums
    missing_from_gt = pred_frame_nums - gt_frame_nums
    if missing_from_pred:
        print(
            f"WARNING: {len(missing_from_pred)} frames are in GT but NOT in predictions "
            f"(predictions.json run didn't cover them — their GT boxes count as missed "
            f"below, but that's a coverage gap, not necessarily a detection bug)."
        )
    if missing_from_gt:
        print(
            f"NOTE: {len(missing_from_gt)} frames are in predictions but not in GT "
            f"(ignored — can't validate frames GT never covered)."
        )

    total_tp = total_fp = total_fn = 0
    missed_size_dist = defaultdict(int)
    gt_size_dist = defaultdict(int)
    extra_size_dist = defaultdict(int)
    worst_frames = []  # (n_missed, frame_num)
    mismatch_rows = []

    for frame_num in sorted(gt_frame_nums):
        gt_boxes = gt_by_frame.get(frame_num, [])
        pred_boxes = pred_by_frame.get(frame_num, [])

        for gb in gt_boxes:
            gt_size_dist[_size_bucket(_area(gb))] += 1

        matched_gt, _matched_pred, missed, extra = match_frame(gt_boxes, pred_boxes, iou_threshold)

        total_tp += len(matched_gt)
        total_fn += len(missed)
        total_fp += len(extra)

        for box in missed:
            missed_size_dist[_size_bucket(_area(box))] += 1
        for box in extra:
            extra_size_dist[_size_bucket(_area(box))] += 1

        if missed or extra:
            worst_frames.append((len(missed), frame_num))
            mismatch_rows.append(
                {
                    "frame_num": frame_num,
                    "gt_count": len(gt_boxes),
                    "pred_count": len(pred_boxes),
                    "matched": len(matched_gt),
                    "missed_by_pipeline": missed,
                    "extra_by_pipeline": extra,
                }
            )

    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else float("nan")
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) == (precision + recall) and (precision + recall) > 0
        else float("nan")
    )

    print("=" * 60)
    print(f"COMPARISON: {gt_path}  vs  {pred_path}")
    print(f"category_id={category_id}  iou_threshold={iou_threshold}")
    print("=" * 60)
    print(f"  GT frames:          {len(gt_frame_nums)}")
    print(f"  Total GT boxes:     {total_tp + total_fn}")
    print(f"  Total pred boxes:   {total_tp + total_fp}")
    print(f"  Matched (TP):       {total_tp}")
    print(f"  Missed (FN):        {total_fn}")
    print(f"  Extra (FP):         {total_fp}")
    print(f"  RECALL:             {recall:.3f}")
    print(f"  PRECISION:          {precision:.3f}")
    print(f"  F1:                 {f1:.3f}")
    print()
    print("  Size breakdown (misses vs GT population per bucket):")
    for bucket in ("small", "medium", "large"):
        m, g = missed_size_dist.get(bucket, 0), gt_size_dist.get(bucket, 0)
        pct = (m / g * 100) if g else 0.0
        print(f"    {bucket:7s}: {m:5d} missed / {g:5d} GT total  ({pct:.1f}% missed)")
    print()
    print("  Worst frames (most misses first):")
    worst_frames.sort(reverse=True)
    for n_missed, frame_num in worst_frames[:15]:
        print(f"    frame={frame_num}  missed={n_missed}")

    if out_mismatches:
        with open(out_mismatches, "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in mismatch_rows)
        print(f"\nPer-frame mismatch detail written to {out_mismatches}")

    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "missing_frames_in_pred": len(missing_from_pred),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--category-id", type=int, default=0)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out-mismatches", default=None)
    args = parser.parse_args()

    compare(args.gt, args.pred, args.category_id, args.iou, args.out_mismatches)


if __name__ == "__main__":
    main()
