"""
gt_store.py
-----------
SQLite-backed, COCO-style storage for per-frame ground-truth detections
produced by the "biggest model" oracle run.

Why SQLite instead of a raw JSON dict as originally sketched:
- resumable: re-running on the same video skips frames already written
  (important for long / high-res clips where the oracle model is slow)
- queryable: the pipeline can pull "give me GT for frame 4231" in O(log n)
  instead of loading a multi-GB JSON into memory
- exportable: `export_coco_json()` dumps a standard COCO file if you want
  to point pycocotools / FiftyOne / Voxel51 at it later

Schema (deliberately flat, not "clever"):
    images       (id, video_path, frame_num, timestamp_sec, width, height, file_name)
    categories   (id, name)
    annotations  (id, image_id, category_id, bbox_x, bbox_y, bbox_w, bbox_h,
                  area, score, aspect_ratio, norm_cx, norm_cy, norm_w, norm_h, extra_json)

`extra_json` is a free-form escape hatch for anything model-specific you
want to keep (e.g. raw logits, mask presence, embedding id) without a
schema migration every time.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    video_path    TEXT NOT NULL,
    frame_num     INTEGER NOT NULL,
    timestamp_sec REAL,
    width         INTEGER,
    height        INTEGER,
    file_name     TEXT,
    UNIQUE(video_path, frame_num)
);

CREATE TABLE IF NOT EXISTS categories (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS annotations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES images(id),
    category_id   INTEGER NOT NULL,
    bbox_x        REAL NOT NULL,
    bbox_y        REAL NOT NULL,
    bbox_w        REAL NOT NULL,
    bbox_h        REAL NOT NULL,
    area          REAL NOT NULL,
    score         REAL,
    aspect_ratio  REAL,
    norm_cx       REAL,
    norm_cy       REAL,
    norm_w        REAL,
    norm_h        REAL,
    extra_json    TEXT
);

CREATE INDEX IF NOT EXISTS idx_ann_image_id ON annotations(image_id);
CREATE INDEX IF NOT EXISTS idx_images_video_frame ON images(video_path, frame_num);
"""


@dataclass
class DetectionRecord:
    """One detection, already computed and ready to insert."""

    category_id: int
    bbox_xyxy: tuple  # (x1, y1, x2, y2) in pixel coords
    score: float | None = None
    extra: dict = field(default_factory=dict)


class GroundTruthStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")  # crash-safe, concurrent-read friendly
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self):
        self.conn.commit()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #

    def get_existing_image_id(self, video_path: str, frame_num: int) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM images WHERE video_path = ? AND frame_num = ?",
            (video_path, frame_num),
        ).fetchone()
        return row[0] if row else None

    def insert_image(
        self,
        video_path: str,
        frame_num: int,
        width: int,
        height: int,
        timestamp_sec: float | None = None,
        file_name: str | None = None,
    ) -> int:
        """Insert an image row. If (video_path, frame_num) already exists,
        returns the existing id instead of failing — this is what makes
        re-running the oracle on a partially-processed video safe/cheap."""
        existing = self.get_existing_image_id(video_path, frame_num)
        if existing is not None:
            return existing
        cur = self.conn.execute(
            "INSERT INTO images (video_path, frame_num, timestamp_sec, width, height, file_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (video_path, frame_num, timestamp_sec, width, height, file_name),
        )
        return cur.lastrowid

    def ensure_category(self, category_id: int, name: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO categories (id, name) VALUES (?, ?)",
            (category_id, name),
        )

    def insert_annotations(
        self, image_id: int, image_w: int, image_h: int, detections: Iterable[DetectionRecord]
    ) -> None:
        rows = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            w, h = x2 - x1, y2 - y1
            area = max(w, 0) * max(h, 0)
            cx, cy = x1 + w / 2, y1 + h / 2
            rows.append(
                (
                    image_id,
                    det.category_id,
                    float(x1),
                    float(y1),
                    float(w),
                    float(h),
                    float(area),
                    float(det.score) if det.score is not None else None,
                    float(w / h) if h else None,
                    float(cx / image_w) if image_w else None,
                    float(cy / image_h) if image_h else None,
                    float(w / image_w) if image_w else None,
                    float(h / image_h) if image_h else None,
                    json.dumps(det.extra) if det.extra else None,
                )
            )
        self.conn.executemany(
            """INSERT INTO annotations
               (image_id, category_id, bbox_x, bbox_y, bbox_w, bbox_h, area, score,
                aspect_ratio, norm_cx, norm_cy, norm_w, norm_h, extra_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )

    def commit(self):
        self.conn.commit()

    # ------------------------------------------------------------------ #
    # reads (this is what the pipeline will call during comparison)
    # ------------------------------------------------------------------ #

    def get_frame_numbers(self, video_path: str) -> list[int]:
        rows = self.conn.execute(
            "SELECT frame_num FROM images WHERE video_path = ? ORDER BY frame_num",
            (video_path,),
        ).fetchall()
        return [r[0] for r in rows]

    def get_annotations_for_frame(self, video_path: str, frame_num: int) -> list[dict]:
        row = self.conn.execute(
            "SELECT id, width, height FROM images WHERE video_path = ? AND frame_num = ?",
            (video_path, frame_num),
        ).fetchone()
        if row is None:
            return []
        image_id, _width, _height = row
        ann_rows = self.conn.execute(
            """SELECT category_id, bbox_x, bbox_y, bbox_w, bbox_h, area, score,
                      aspect_ratio, norm_cx, norm_cy, norm_w, norm_h, extra_json
               FROM annotations WHERE image_id = ?""",
            (image_id,),
        ).fetchall()
        results = []
        for r in ann_rows:
            results.append(
                {
                    "category_id": r[0],
                    "bbox_xyxy": (r[1], r[2], r[1] + r[3], r[2] + r[4]),
                    "bbox_xywh": (r[1], r[2], r[3], r[4]),
                    "area": r[5],
                    "score": r[6],
                    "aspect_ratio": r[7],
                    "norm_cx": r[8],
                    "norm_cy": r[9],
                    "norm_w": r[10],
                    "norm_h": r[11],
                    "extra": json.loads(r[12]) if r[12] else {},
                }
            )
        return results

    # ------------------------------------------------------------------ #
    # export
    # ------------------------------------------------------------------ #

    def export_coco_json(self, out_path: str, video_path: str | None = None) -> None:
        """Dump to a standard COCO-format JSON (images/annotations/categories).
        `score` is kept per-annotation (non-standard for GT, standard for
        detection *results* files) since this is a pseudo-label set, not
        hand-labeled truth — keeping it lets you threshold-filter later."""
        img_query = (
            "SELECT id, video_path, frame_num, timestamp_sec, width, height, file_name FROM images"
        )
        params = ()
        if video_path:
            img_query += " WHERE video_path = ?"
            params = (video_path,)
        images = self.conn.execute(img_query, params).fetchall()

        coco = {"images": [], "annotations": [], "categories": []}
        cats = self.conn.execute("SELECT id, name FROM categories").fetchall()
        coco["categories"] = [{"id": c[0], "name": c[1]} for c in cats]

        for img_id, vpath, frame_num, ts, w, h, fname in images:
            coco["images"].append(
                {
                    "id": img_id,
                    "video_path": vpath,
                    "frame_num": frame_num,
                    "timestamp_sec": ts,
                    "width": w,
                    "height": h,
                    "file_name": fname or f"frame_{frame_num:08d}.jpg",
                }
            )
            ann_rows = self.conn.execute(
                """SELECT id, category_id, bbox_x, bbox_y, bbox_w, bbox_h, area, score
                   FROM annotations WHERE image_id = ?""",
                (img_id,),
            ).fetchall()
            for a in ann_rows:
                coco["annotations"].append(
                    {
                        "id": a[0],
                        "image_id": img_id,
                        "category_id": a[1],
                        "bbox": [a[2], a[3], a[4], a[5]],
                        "area": a[6],
                        "score": a[7],
                        "iscrowd": 0,
                    }
                )

        Path(out_path).write_text(json.dumps(coco, indent=2))
