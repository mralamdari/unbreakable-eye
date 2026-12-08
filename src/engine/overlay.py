import functools
import os

import cv2
import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

# Amber — extended-dwell flag, deliberately not alarming red.
LOITER_COLOR_HEX = "#FFB627"
UNIDENTIFIED_COLOR_HEX = "#9E9E9E"  # neutral gray — tracker with no customer yet


def _pill(draw, xy, radius, fill):
    draw.rounded_rectangle(xy, radius=radius, fill=fill)


# Bundle a real font with the repo — headless Docker images have no system
# fonts, and cv2's built-in Hershey font is what was making labels look
# "robotic"/blurry. Get e.g. Inter or Poppins SemiBold (Google Fonts, free)
# and drop it at this path. If it's missing we fall back to a basic PIL
# bitmap font and log a warning instead of crashing the pipeline.
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
FONT_PATH = os.path.join(FONT_DIR, "Inter-SemiBold.ttf")


@functools.lru_cache(maxsize=8)
def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        logger.warning(
            f"Overlay font not found at {path} — using low-quality fallback font. "
            f"Add a .ttf there for production-quality text rendering."
        )
        return ImageFont.load_default()


def draw_hud(frame_bgr, cam_label, in_store_count, alert_count):
    """
    Client-facing HUD: two small rounded pills instead of raw debug text
    floating at fixed pixel coordinates. Sized relative to frame width so
    it holds up if display resolution ever changes.

    Left pill  : live indicator + camera/store label
    Right pill : how many people are in frame right now
    Below-right: amber alert pill, only shown when someone trips the
                 extended-dwell check (loitering_tracker_ids)
    """
    h, w = frame_bgr.shape[:2]
    font_size = max(16, int(h * 0.02))
    font = _load_font(FONT_PATH, font_size)

    pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    pad_x, pad_y = int(font_size * 0.9), int(font_size * 0.55)
    margin = int(w * 0.015)
    dot_r = max(4, font_size // 5)

    # ── Left pill: live dot + camera label ──
    left_text = cam_label
    tb = draw.textbbox((0, 0), left_text, font=font)
    text_w, text_h = tb[2] - tb[0], tb[3] - tb[1]
    pill_w = pad_x * 3 + dot_r * 2 + text_w
    pill_h = text_h + pad_y * 2
    x0, y0 = margin, margin
    x1, y1 = x0 + pill_w, y0 + pill_h
    _pill(draw, [x0, y0, x1, y1], radius=pill_h // 2, fill=(18, 18, 22, 150))
    dot_cx = x0 + pad_x + dot_r
    dot_cy = y0 + pill_h // 2
    draw.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=(52, 199, 89, 255),  # green
    )
    draw.text(
        (dot_cx + dot_r + pad_x * 0.6, y0 + pill_h // 2 - text_h // 2 - tb[1]),
        left_text,
        font=font,
        fill=(255, 255, 255, 255),
    )

    # ── Right pill: live in-store count ──
    right_text = f"{in_store_count} IN STORE" if in_store_count != 1 else "1 IN STORE"
    tb2 = draw.textbbox((0, 0), right_text, font=font)
    text_w2, text_h2 = tb2[2] - tb2[0], tb2[3] - tb2[1]
    pill_w2 = pad_x * 2 + text_w2
    pill_h2 = text_h2 + pad_y * 2
    rx1 = w - margin
    rx0 = rx1 - pill_w2
    ry0 = margin
    ry1 = ry0 + pill_h2
    _pill(draw, [rx0, ry0, rx1, ry1], radius=pill_h2 // 2, fill=(18, 18, 22, 150))
    draw.text(
        (rx0 + pad_x, ry0 + pill_h2 // 2 - text_h2 // 2 - tb2[1]),
        right_text,
        font=font,
        fill=(255, 255, 255, 255),
    )

    # ── Optional alert pill, directly under the count pill ──
    if alert_count > 0:
        alert_text = f"{alert_count} EXTENDED DWELL" if alert_count != 1 else "EXTENDED DWELL"
        tb3 = draw.textbbox((0, 0), alert_text, font=font)
        text_w3, text_h3 = tb3[2] - tb3[0], tb3[3] - tb3[1]
        pill_w3 = pad_x * 2 + text_w3
        pill_h3 = text_h3 + pad_y * 2
        ax1 = w - margin
        ax0 = ax1 - pill_w3
        ay0 = ry1 + int(pad_y * 0.7)
        ay1 = ay0 + pill_h3
        r, g, b = tuple(int(LOITER_COLOR_HEX.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        _pill(draw, [ax0, ay0, ax1, ay1], radius=pill_h3 // 2, fill=(r, g, b, 210))
        draw.text(
            (ax0 + pad_x, ay0 + pill_h3 // 2 - text_h3 // 2 - tb3[1]),
            alert_text,
            font=font,
            fill=(20, 20, 20, 255),
        )

    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def draw_debug_hud(frame_bgr, cam_id, fps, in_frame_count, unique_visitor_count, loiter_count):
    """
    Dev/ops stats panel (SHOW_DEBUG_INFO=True) — dense on purpose, this is
    for you, not a client. Per-box tracker id / confidence / customer id /
    dwell seconds are drawn separately by label_annotator (see process_frame
    step 5); this is just the global numbers in one place.
    """
    h, w = frame_bgr.shape[:2]
    font_size = max(16, int(h * 0.02))
    font = _load_font(FONT_PATH, font_size)

    pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    lines = [
        f"CAM {cam_id}  |  FPS {fps:.1f}",
        f"In frame: {in_frame_count}",
        f"Unique visitors (cumulative): {unique_visitor_count}",
        f"Loitering now: {loiter_count}",
    ]

    pad_x, pad_y = int(font_size * 0.8), int(font_size * 0.5)
    line_gap = int(font_size * 0.35)
    margin = int(w * 0.015)

    line_sizes = []
    max_w = 0
    total_h = 0
    for line in lines:
        tb = draw.textbbox((0, 0), line, font=font)
        lw, lh = tb[2] - tb[0], tb[3] - tb[1]
        line_sizes.append((lh, tb))
        max_w = max(max_w, lw)
        total_h += lh + line_gap
    total_h -= line_gap

    panel_w = max_w + pad_x * 2
    panel_h = total_h + pad_y * 2
    x0, y0 = margin, margin
    x1, y1 = x0 + panel_w, y0 + panel_h
    _pill(draw, [x0, y0, x1, y1], radius=int(font_size * 0.4), fill=(15, 15, 18, 165))

    cy = y0 + pad_y
    for line, (lh, tb) in zip(lines, line_sizes):
        draw.text((x0 + pad_x, cy - tb[1]), line, font=font, fill=(255, 255, 255, 255))
        cy += lh + line_gap

    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)
