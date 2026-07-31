"""
Standalone detector test — no Docker, no pipeline, no queues.

Tests the YOLO ONNX detector directly on a video file.
Shows exactly how many detections per frame and draws boxes.

Usage:
    cd /home/esi/unbreakable-eye
    python scripts/test_detector.py --video path/to/video.mp4 --model models/yolo_onnx/yolo12s.onnx

Options:
    --video     Path to video file or 0 for webcam
    --model     Path to .onnx model file (default: uses MODEL_ID from .env)
    --conf      Confidence threshold (default: 0.45)
    --max-frames Max frames to process (default: 0 = all)
    --show      Show visualization window (requires display)
    --openvino  Use OpenVINO backend instead of ONNX
"""

import argparse
import os
import sys
import cv2
import numpy as np

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vision.detectors.ultralytics_yolo_onnx import UltralyticsONNXDetector
from src.vision.detectors.openvino import OpenVinoDetector
from src.core.config import settings
from src.vision.utils import create_session


def main():
    parser = argparse.ArgumentParser(description="Test YOLO detector standalone")
    parser.add_argument("--video", default="0", help="Video path or 0 for webcam")
    parser.add_argument("--model", default=None, help="Path to .onnx or .xml model")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process")
    parser.add_argument("--show", action="store_true", help="Show visualization window")
    parser.add_argument("--openvino", action="store_true", help="Use OpenVINO backend")
    args = parser.parse_args()

    # ── Load detector ─────────────────────────────────────────────────────
    print("=" * 60)
    model_path = args.model or os.path.join(settings.BASE_DIR, settings.MODEL_ID)
    print(f"Model: {model_path}")
    print(f"Backend: {'OpenVINO' if args.openvino else 'ONNX Runtime'}")
    print(f"Confidence: {args.conf}")
    print("=" * 60)

    if args.openvino:
        if not model_path.endswith(".xml"):
            # Auto-resolve .xml from .onnx name
            model_path = model_path.replace(".onnx", ".xml")
        detector = OpenVinoDetector(model_path=model_path, conf_thresh=args.conf)
    else:
        detector = UltralyticsONNXDetector(model_path=model_path, conf_thresh=args.conf)

    # ── Open video ────────────────────────────────────────────────────────
    video_source = int(args.video) if args.video == "0" else args.video
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {fps:.1f} fps, {total} frames\n")

    # ── Process frames ────────────────────────────────────────────────────
    frame_count = 0
    det_count = 0
    person_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run inference
        detections = detector.predict(frame)

        frame_count += 1
        det_count += len(detections)

        # Count person detections (class_id == 0)
        if len(detections) > 0 and detections.class_id is not None:
            persons = (detections.class_id == 0).sum()
            person_count += persons
        else:
            persons = 0

        # Log every frame
        if detections and len(detections) > 0:
            boxes = detections.xyxy
            confs = detections.confidence
            classes = detections.class_id
            print(f"Frame {frame_count:5d} | {len(detections):2d} detections ({persons} persons)")
            for i in range(len(detections)):
                x1, y1, x2, y2 = boxes[i]
                c = confs[i]
                cls = classes[i] if classes is not None else -1
                label = "person" if cls == 0 else f"class_{cls}"
                print(f"         [{i}] {label} conf={c:.3f} box=({int(x1)},{int(y1)},{int(x2)},{int(y2)}) "
                      f"size={int(x2-x1)}x{int(y2-y1)}")

        # Visualization
        if args.show:
            annotated = frame.copy()
            if len(detections) > 0:
                for i in range(len(detections)):
                    x1, y1, x2, y2 = map(int, detections.xyxy[i])
                    c = detections.confidence[i]
                    cls = detections.class_id[i] if detections.class_id is not None else -1
                    color = (0, 255, 0) if cls == 0 else (0, 0, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"person {c:.2f}" if cls == 0 else f"class_{cls} {c:.2f}"
                    cv2.putText(annotated, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.imshow("Detector Test", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames and frame_count >= args.max_frames:
            break

    # ── Summary ───────────────────────────────────────────────────────────
    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    avg = det_count / frame_count if frame_count > 0 else 0
    print("\n" + "=" * 60)
    print(f"SUMMARY: {frame_count} frames processed")
    print(f"         {det_count} total detections ({avg:.1f} avg per frame)")
    print(f"         {person_count} person detections")
    print("=" * 60)


if __name__ == "__main__":
    main()
