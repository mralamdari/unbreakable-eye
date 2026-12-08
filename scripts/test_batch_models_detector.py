#!/usr/bin/env python3
"""
Test detector models on evenly spaced frames from a video.
Produces SEPARATE comparison images for EACH model (one grid per model).
Each grid contains 20 frames arranged in 4 rows × 5 cols for that model.

CONFIGURATION — edit these variables directly:
"""

VIDEO_PATH = "data/cr-mini.mp4"
OUTPUT_DIR = "data/annotations"  # folder for per-model grids
CONF_THRESH = 0.3
NUM_FRAMES = 20
DISPLAY_W, DISPLAY_H = 480, 270  # grid cell size (16:9)
COLS_PER_ROW = 5  # frames per row in grid (20 frames = 4 rows × 5 cols)

import gc
import os
import sys

import cv2
import numpy as np
import psutil
import supervision as sv

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.config import settings
from src.vision.detectors.hf import HFTransformerDetector
from src.vision.detectors.ultralytics_yolo_onnx import UltralyticsONNXDetector
from src.vision.detectors.yolox import YOLOXDetector

# Model configurations: (name, detector_class, model_path, kwargs, is_transformer)
MODELS = [
    (
        "YOLOv11n_ONNX",
        UltralyticsONNXDetector,
        "models/yolo_onnx/yolo11n.onnx",
        {"device": "cpu", "conf_thresh": CONF_THRESH, "iou_thres": 0.45},
        False,
    ),
    (
        "YOLOX_Nano_ONNX",
        YOLOXDetector,
        "models/yolox/yolox_nano.onnx",
        {"conf_thresh": CONF_THRESH, "nms_thresh": 0.45, "class_agnostic": True},
        False,
    ),
    (
        "RFDETR_Nano_ONNX",
        HFTransformerDetector,
        "models/onnx-community/rfdetr_nano-ONNX/onnx/model_quantized.onnx",
        {
            "model_name": "rfdetr",
            "input_dim": (640, 640),
            "conf_thresh": CONF_THRESH,
            "device": "cpu",
        },
        True,  # transformer model - process in chunks
    ),
    (
        "D-FINE_Nano_ONNX",
        HFTransformerDetector,
        "models/onnx-community/dfine_n_coco-ONNX/onnx/model_quantized.onnx",
        {
            "model_name": "dfine",
            "input_dim": (640, 640),
            "conf_thresh": CONF_THRESH,
            "device": "cpu",
        },
        True,  # transformer model - process in chunks
    ),
]

# Chunk size for transformer models (to avoid OOM)
TRANSFORMER_CHUNK_SIZE = 10

# Colors for each model (BGR) — only used for box drawing
MODEL_COLORS = [
    (0, 255, 0),  # Green
    (255, 165, 0),  # Orange
    (0, 165, 255),  # Gold
    (255, 0, 255),  # Magenta
]


def get_memory_gb():
    """Return available memory in GB."""
    return psutil.virtual_memory().available / (1024**3)


def check_memory(min_gb=2.0):
    """Check if enough memory available, exit if not."""
    avail = get_memory_gb()
    if avail < min_gb:
        print(f"⚠ Low memory: {avail:.1f} GB available (need {min_gb} GB)")
        print("  Consider closing other apps or reducing NUM_FRAMES/DISPLAY_W")
        return False
    print(f"✓ Memory OK: {avail:.1f} GB available")
    return True


def extract_even_frames(video_path: str, num_frames: int) -> list[np.ndarray]:
    """Extract evenly spaced frames from video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise ValueError("Video has 0 frames")

    if num_frames >= total_frames:
        indices = list(range(total_frames))
    else:
        indices = [int(i * total_frames / num_frames) for i in range(num_frames)]

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    print(f"Extracted {len(frames)} frames from {video_path} ({total_frames} total)")
    return frames


def draw_detections(
    frame: np.ndarray, detections: sv.Detections, model_name: str, color: tuple
) -> np.ndarray:
    """Draw bounding boxes with class ID and confidence on frame."""
    annotated = frame.copy()
    if len(detections) == 0:
        cv2.putText(
            annotated,
            f"{model_name}: 0 detections",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
        return annotated

    boxes = detections.xyxy.astype(int)
    confs = detections.confidence
    class_ids = (
        detections.class_id
        if detections.class_id is not None
        else np.zeros(len(detections), dtype=int)
    )  # type: ignore

    for i, (box, conf, cls_id) in enumerate(zip(boxes, confs, class_ids)):
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{cls_id} {conf:.3f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(annotated, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    # Model name label at top
    cv2.putText(annotated, model_name, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return annotated


def build_detector(name: str, detector_cls, model_path: str, kwargs: dict):
    """Initialize a single detector instance."""
    full_path = os.path.join(settings.BASE_DIR, model_path)
    if not os.path.exists(full_path):
        print(f"  ✗ Model not found: {full_path}")
        return None
    try:
        detector = detector_cls(model_path=full_path, **kwargs)
        print(f"  ✓ Loaded: {name}")
        return detector
    except Exception as e:
        print(f"  ✗ Failed to load {name}: {e}")
        return None


def run_model_on_frames(
    detector, frames: list[np.ndarray], model_name: str, is_transformer: bool = False
) -> list[sv.Detections]:
    """Run inference on all frames, using batch if available. Transformers process in chunks."""
    print(f"  Running inference on {len(frames)} frames...")
    if is_transformer:
        # Process transformer models in small chunks to avoid OOM
        chunk_size = TRANSFORMER_CHUNK_SIZE
        all_detections = []
        for i in range(0, len(frames), chunk_size):
            chunk = frames[i : i + chunk_size]
            print(
                f"    Chunk {i // chunk_size + 1}/{(len(frames) + chunk_size - 1) // chunk_size} ({len(chunk)} frames)..."
            )
            if hasattr(detector, "predict_batch"):
                try:
                    chunk_dets = detector.predict_batch(chunk)
                except Exception as e:
                    print(f"    Batch failed ({e}), falling back to single-frame...")
                    chunk_dets = [detector.predict(f) for f in chunk]
            else:
                chunk_dets = [detector.predict(f) for f in chunk]
            all_detections.extend(chunk_dets)
            gc.collect()  # Clean up between chunks
        return all_detections

    # Non-transformer: use batch if available
    if hasattr(detector, "predict_batch"):
        try:
            return detector.predict_batch(frames)
        except Exception as e:
            print(f"  Batch failed ({e}), falling back to single-frame...")
    return [detector.predict(f) for f in frames]


def build_grid_for_model(
    frames: list[np.ndarray],
    detections_list: list[sv.Detections],
    model_name: str,
    color: tuple,
    output_path: str,
) -> None:
    """Build and save a single model's comparison grid."""
    num_frames = len(frames)
    print(f"  Building grid for {model_name} ({num_frames} frames)...")

    # Resize all frames
    resized_frames = [cv2.resize(f, (DISPLAY_W, DISPLAY_H)) for f in frames]

    # Annotate each frame
    annotated_frames = []
    total_dets = 0
    for fi, (frame, dets) in enumerate(zip(resized_frames, detections_list)):
        annotated = draw_detections(frame, dets, model_name, color)
        annotated_frames.append(annotated)
        total_dets += len(dets)

    # Arrange in grid: COLS_PER_ROW columns per row
    n_cols = COLS_PER_ROW
    n_rows = (num_frames + n_cols - 1) // n_cols

    # Pad last row if needed
    while len(annotated_frames) < n_rows * n_cols:
        blank = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
        cv2.putText(
            blank,
            "empty",
            (DISPLAY_W // 2 - 30, DISPLAY_H // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (128, 128, 128),
            1,
        )
        annotated_frames.append(blank)

    # Build rows
    grid_rows = []
    for r in range(n_rows):
        row_frames = annotated_frames[r * n_cols : (r + 1) * n_cols]
        grid_rows.append(cv2.hconcat(row_frames))

    grid = cv2.vconcat(grid_rows)

    # Add frame index labels at top
    label_h = 30
    labeled_grid = np.zeros((grid.shape[0] + label_h, grid.shape[1], 3), dtype=np.uint8)
    labeled_grid[label_h:, :] = grid

    for fi in range(num_frames):
        col = fi % n_cols
        row = fi // n_cols
        x = col * DISPLAY_W + DISPLAY_W // 2 - 15
        y = row * (DISPLAY_H + label_h) + 20
        cv2.putText(
            labeled_grid, f"F{fi:02d}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )

    cv2.imwrite(output_path, labeled_grid)
    print(
        f"  ✓ Saved: {output_path} ({labeled_grid.shape[1]}×{labeled_grid.shape[0]}, {total_dets} total detections)"
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    video_path = os.path.join(settings.BASE_DIR, VIDEO_PATH)
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        sys.exit(1)

    print("=" * 60)
    print("UNBREAKABLE EYE — Per-Model Detector Comparison")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Frames: {NUM_FRAMES} (evenly spaced)")
    print(f"Confidence: {CONF_THRESH}")
    print(f"Output dir: {OUTPUT_DIR}/")
    print(f"Models to test: {len(MODELS)}")
    for i, (name, _, path, _, _) in enumerate(MODELS):
        print(f"  {i + 1}. {name} — {path}")
    print("=" * 60)

    # Initial memory check
    if not check_memory(min_gb=2.0):
        sys.exit(1)

    # Extract frames ONCE (shared across all models)
    frames = extract_even_frames(video_path, NUM_FRAMES)
    if not frames:
        print("No frames extracted!")
        sys.exit(1)

    print(f"Frame size: {frames[0].shape[1]}×{frames[0].shape[0]}")
    print()

    # Process each model SEQUENTIALLY
    for model_idx, (name, detector_cls, model_path, kwargs, is_transformer) in enumerate(MODELS):
        print(f"\n{'=' * 60}")
        print(f"MODEL {model_idx + 1}/{len(MODELS)}: {name}")
        print(f"{'=' * 60}")

        # Memory check before each model
        if not check_memory(min_gb=1.5):
            print(f"  Skipping {name} due to low memory")
            continue

        # Load detector
        detector = build_detector(name, detector_cls, model_path, kwargs)
        if detector is None:
            continue

        # Run inference
        try:
            detections_list = run_model_on_frames(
                detector, frames, name, is_transformer=is_transformer
            )
        except Exception as e:
            print(f"  ✗ Inference failed: {e}")
            # Cleanup
            del detector
            gc.collect()
            continue

        # Build and save grid for this model
        color = MODEL_COLORS[model_idx % len(MODEL_COLORS)]
        output_name = f"{name}_grid.png"
        output_path = os.path.join(settings.BASE_DIR, OUTPUT_DIR, output_name)

        try:
            build_grid_for_model(frames, detections_list, name, color, output_path)
        except Exception as e:
            print(f"  ✗ Grid building failed: {e}")

        # Explicit cleanup before next model
        del detector
        del detections_list
        gc.collect()
        print(f"  Cleaned up, memory: {get_memory_gb():.1f} GB available")

    print(f"\n{'=' * 60}")
    print("DONE — Check output folder:")
    print(f"  {os.path.join(settings.BASE_DIR, OUTPUT_DIR)}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
