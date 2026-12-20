"""Smooth frame display for the Streamlit pages (imported by app.py and live.py).

Why this exists: st.image() stores every frame in Streamlit's media file manager and the
browser then fetches it by URL, so a fast stream of st.image() calls shows up as stills with
gaps. Here each frame is downscaled (<= 640 px wide), JPEG-encoded once (quality 70) and sent
inline as a data URL in a single placeholder; the <img> keeps its size, so frames replace each
other in place without blank flashes. Processing runs in a worker thread and the page shows
the frames at a steady pace (Pacer), independent of how fast the detector goes.
"""
from __future__ import annotations

import base64
import time

import cv2
import numpy as np

DISPLAY_W = 640
JPEG_Q = 70


def small(img: np.ndarray, width: int = DISPLAY_W) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def jpeg(img: np.ndarray, width: int = DISPLAY_W, quality: int = JPEG_Q) -> bytes:
    return cv2.imencode(".jpg", small(img, width), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def frame_html(jpg: bytes, caption: str = "", motion: bool | None = None) -> str:
    """An <img> with the frame inline (data URL) and a one-line console caption under it."""
    b64 = base64.b64encode(jpg).decode("ascii")
    dot = "" if motion is None else (
        f'<span style="display:inline-block;width:.55rem;height:.55rem;border-radius:50%;margin-right:.45rem;'
        f'background:{"#FFB020" if motion else "#5C6B7A"}"></span>')
    return (f'<div style="max-width:{DISPLAY_W}px">'
            f'<img src="data:image/jpeg;base64,{b64}" alt="annotated frame" '
            f'style="display:block;width:100%;height:auto;border:1px solid #243040;border-radius:4px;'
            f'background:#0B0F14"/>'
            f'<div style="font:12px monospace;color:#7D8B99;margin-top:.3rem">{dot}{caption}</div></div>')


class Pacer:
    """Steady display clock: wait() sleeps until the next tick at `fps` and never bunches up
    after a slow tick. ticks/elapsed gives the displayed frame rate."""

    def __init__(self, fps: float):
        self.period = 1.0 / fps
        self.t0 = self.next = time.perf_counter()
        self.ticks = 0

    def wait(self) -> None:
        self.next += self.period
        delay = self.next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:                       # running late: restart the clock instead of rushing to catch up
            self.next = time.perf_counter()

    def shown(self) -> None:
        self.ticks += 1

    @property
    def fps(self) -> float:
        el = time.perf_counter() - self.t0
        return self.ticks / el if el > 0 else 0.0


class FrameStore:
    """Frames kept for the frame inspector, with a hard cap so a long upload cannot exhaust memory
    (Render free has 512 MB). Every frame is kept until `cap` is reached; then every 2nd, every 4th...
    wants(idx) tells the producer whether to bother encoding frame idx at all."""

    def __init__(self, cap: int = 900):
        self.cap, self.stride, self.items = cap, 1, {}

    def wants(self, idx: int) -> bool:
        return idx % self.stride == 0

    def add(self, idx: int, item) -> None:
        if not self.wants(idx):
            return
        self.items[idx] = item
        if len(self.items) > self.cap:
            self.stride *= 2
            self.items = {k: v for k, v in self.items.items() if k % self.stride == 0}

    def nbytes(self) -> int:
        def size(v):
            return len(v) if isinstance(v, (bytes, bytearray)) else sum(size(x) for x in
                                                                          (v.values() if isinstance(v, dict) else v))
        return sum(size(v) for v in self.items.values())
