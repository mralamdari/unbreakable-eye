from multiprocessing import shared_memory

import cv2
import numpy as np


def frame_view(shm: shared_memory.SharedMemory, frame_shape, frame_bytes: int, idx: int):
    offset = idx * frame_bytes
    return np.ndarray(frame_shape, dtype=np.uint8, buffer=shm.buf, offset=offset)


def _letterbox_transform(src_h, src_w, dst_h, dst_w):
    """
    Pure function — call once at process startup, never per-frame.
    Native resolution is fixed for a running camera, so this doesn't change
    frame to frame.
    Returns (scale, pad_x, pad_y, new_w, new_h).
    """
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = round(src_w * scale)
    new_h = round(src_h * scale)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    return scale, pad_x, pad_y, new_w, new_h


def _write_frame_to_slot_letterboxed(shm, idx, frame, frame_shape, frame_bytes, letterbox_params):
    """
    Inference-path write only — native_shm keeps using the old
    _write_frame_to_slot unchanged, since 1280x720 -> 1920x1080 is already
    the same aspect ratio and doesn't need letterboxing.
    """
    dst = frame_view(shm, frame_shape, frame_bytes, idx)
    scale, pad_x, pad_y, new_w, new_h = letterbox_params

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    dst.fill(0)  # black bars, written straight into the shm slot
    dst[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized


# shared memory write helper
def _write_frame_to_slot(shm, idx, frame, frame_shape, frame_bytes):
    dst = frame_view(shm, frame_shape, frame_bytes, idx)
    if frame.shape != frame_shape:
        # INTER_AREA is the standard choice for shrinking (less aliasing than
        # linear); only matters when frame is larger than the target slot.
        interp = cv2.INTER_AREA if frame.shape[0] > frame_shape[0] else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (frame_shape[1], frame_shape[0]), interpolation=interp)
    np.copyto(dst, frame)


def _render_transform(letterbox_params, native_h, native_w, display_shape):
    """
    One-time — composes "undo the letterbox" with "scale native to display"
    into a single multiply-subtract per axis:
        display_x = inference_x * scale_x - offset_x
        display_y = inference_y * scale_y - offset_y
    """
    letterbox_scale, pad_x, pad_y, _, _ = letterbox_params
    display_h, display_w, _ = display_shape

    native_scale_x = display_w / native_w
    native_scale_y = display_h / native_h

    scale_x = native_scale_x / letterbox_scale
    scale_y = native_scale_y / letterbox_scale
    offset_x = pad_x * scale_x
    offset_y = pad_y * scale_y

    return scale_x, scale_y, offset_x, offset_y
