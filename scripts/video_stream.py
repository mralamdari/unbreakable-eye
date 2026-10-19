#!/usr/bin/env python3
"""
Turn a video file into a looping "fake CCTV" stream with a URL.

MODES
  mjpeg : HTTP MJPEG stream (Python + OpenCV only)
          URL -> http://<host>:<port>/video
  rtsp  : RTSP stream via ffmpeg pushing to a MediaMTX server
          URL -> rtsp://<host>:8554/<name>

USAGE
  pip install flask opencv-python

  # MJPEG
  python video_stream.py --video cam.mp4 --mode mjpeg --port 8000

  # RTSP (requires ffmpeg + MediaMTX running, see README in chat)
  python video_stream.py --video cam.mp4 --mode rtsp --name cam1
"""
import argparse
import shutil
import socket
import subprocess
import sys
import time


def local_ip() -> str:
    """Best-effort LAN IP so other machines can reach the stream."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# --------------------------------------------------------------------------
# MJPEG over HTTP
# --------------------------------------------------------------------------
def run_mjpeg(video_path: str, host: str, port: int, width: int | None, quality: int):
    import cv2
    from flask import Flask, Response

    app = Flask(__name__)

    def frames():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        delay = 1.0 / fps
        try:
            while True:
                start = time.time()
                ok, frame = cap.read()
                if not ok:  # end of file -> loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if width:
                    h = int(frame.shape[0] * width / frame.shape[1])
                    frame = cv2.resize(frame, (width, h))
                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
                )
                if not ok:
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buf.tobytes()
                    + b"\r\n"
                )
                # keep real-time speed
                time.sleep(max(0, delay - (time.time() - start)))
        finally:
            cap.release()

    @app.route("/video")
    def video():
        return Response(
            frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/")
    def index():
        return '<img src="/video" style="max-width:100%">'

    print("\n=== MJPEG stream ready ===")
    print(f"Local : http://127.0.0.1:{port}/video")
    print(f"LAN   : http://{local_ip()}:{port}/video\n")
    app.run(host=host, port=port, threaded=True)


# --------------------------------------------------------------------------
# RTSP via ffmpeg -> MediaMTX
# --------------------------------------------------------------------------
def run_rtsp(video_path: str, name: str, rtsp_port: int, host: str):
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it first (apt install ffmpeg / brew install ffmpeg).")

    target = f"rtsp://127.0.0.1:{rtsp_port}/{name}"
    cmd = [
        "ffmpeg",
        "-re",                    # read at native frame rate (real-time)
        "-stream_loop", "-1",     # loop forever
        "-i", video_path,
        "-an",                    # drop audio (most CCTV tests don't need it)
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-f", "rtsp",
        "-rtsp_transport", "tcp",
        target,
    ]

    print("\n=== RTSP stream ===")
    print(f"Publishing to MediaMTX at {target}")
    print(f"Use this URL in your system: rtsp://{local_ip()}:{rtsp_port}/{name}")
    print("(MediaMTX must be running. Ctrl+C to stop.)\n")

    while True:  # auto-restart if the server wasn't up yet
        proc = subprocess.run(cmd)
        if proc.returncode in (130, -2):
            break
        print("ffmpeg exited, retrying in 3s (is MediaMTX running?)...")
        time.sleep(3)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Stream a video file as a CCTV-style URL")
    p.add_argument("--video", required=True, help="Path to video file")
    p.add_argument("--mode", choices=["mjpeg", "rtsp"], default="mjpeg")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (mjpeg)")
    p.add_argument("--port", type=int, default=8000, help="HTTP port (mjpeg)")
    p.add_argument("--width", type=int, default=None, help="Resize width (mjpeg)")
    p.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100 (mjpeg)")
    p.add_argument("--name", default="cam1", help="Stream path name (rtsp)")
    p.add_argument("--rtsp-port", type=int, default=8554, help="MediaMTX RTSP port")
    a = p.parse_args()

    if a.mode == "mjpeg":
        run_mjpeg(a.video, a.host, a.port, a.width, a.quality)
    else:
        run_rtsp(a.video, a.name, a.rtsp_port, a.host)


if __name__ == "__main__":
    main()