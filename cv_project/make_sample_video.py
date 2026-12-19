"""Generate a synthetic test clip with known motion (ground truth for tests/demos).

Static textured background at 30 fps, 240 frames (8 s). A 120x120 block moves
across the scene in frames [60, 120) and again in [150, 210); it is NOT drawn
in any other frame, so motion should be reported exactly in those ranges.
"""
import sys

import cv2
import numpy as np

FPS, N, W, H = 30, 240, 640, 360
MOTION_RANGES = [(60, 120), (150, 210)]


def make(path="synthetic_motion.avi"):
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.integers(60, 200, (H, W, 3), dtype=np.uint8), (9, 9), 0)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(N):
        f = bg.copy()
        for a, b in MOTION_RANGES:
            if a <= i < b:
                x = int(20 + (W - 160) * (i - a) / (b - a))
                cv2.rectangle(f, (x, 120), (x + 120, 240), (20, 20, 230), -1)
        f = cv2.add(f, rng.integers(0, 4, f.shape, dtype=np.uint8))   # sensor noise
        w.write(f)
    w.release()
    return path


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "synthetic_motion.avi"))
