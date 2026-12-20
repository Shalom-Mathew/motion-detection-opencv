"""Motion detection with OpenCV.

Pipeline per frame: grayscale -> Gaussian blur -> compare with a background model
-> threshold -> dilate -> external contours; every contour of at least --min-area
px² is a moving object (boxed in amber). A motion event runs from the first frame
with an object to the first frame without one; events go to CSV.

  * sources: a video file or a webcam index (webcam warm-up, retries, one reopen)
  * background models (--bg): first frame, running average, or OpenCV MOG2
  * --proc-width: detect on a downscaled copy; boxes and areas stay in full-frame units
  * decoding runs in a reader thread (bounded queue, no frame dropped)
  * OpenCV worker threads: MOTION_CV_THREADS (set to 1 on small CPU quotas, see set_threads)
  * outputs: events CSV, optional per-frame timeline CSV and annotated video

Usage:
  python motion_detection.py                                   # webcam 0, windows, press q
  python motion_detection.py --source ../sample_data/vtest.avi --no-display \
         --csv Time_of_movements.csv --timeline timeline.csv --out annotated.mp4
"""
from __future__ import annotations

import argparse
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import cv2
import pandas as pd


AUTO = -1                     # proc_width: downscale only large frames
AUTO_WIDTH, AUTO_ABOVE = 640, 1280


def set_threads(n: int | None = None) -> int:
    """Number of OpenCV worker threads. OpenCV uses every core by default: on a 12-thread laptop that is
    about 4x the CPU time per frame for 1.4x the speed, and on a host with a small CPU quota (Render free:
    0.1 CPU) the extra threads only queue up. n=None reads MOTION_CV_THREADS (unset: OpenCV's default)."""
    if n is None:
        env = os.environ.get("MOTION_CV_THREADS", "").strip()
        if not env:
            return cv2.getNumThreads()
        n = int(env)
    cv2.setNumThreads(n)
    return cv2.getNumThreads()


set_threads()


@dataclass
class MotionResult:
    events: pd.DataFrame          # Start, End, Duration_s, Start_frame, End_frame, Peak_area
    timeline: pd.DataFrame        # frame, time, motion, motion_area, regions
    fps: float
    frames: int
    meta: dict = field(default_factory=dict)


def _open(source, is_cam: bool):
    """Open a file or webcam. On Windows the default (MSMF) backend sometimes fails
    for webcams where DirectShow works, so fall back to it."""
    cap = cv2.VideoCapture(int(source) if is_cam else str(source))
    if is_cam and not cap.isOpened() and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    return cap


def _to_bgr(frame):
    """Accept gray / BGRA frames from unusual cameras or files."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class MotionDetector:
    """Frame-by-frame motion detector: the core of detect_motion(), usable on any frame
    source (OpenCV capture, frames sent by a browser, a replayed file).

    process(frame) returns (annotated_bgr, row, stages), or None for the frame that only
    becomes the background. Events are tracked across calls; call finish() at the end.
    clock(idx) gives the timestamp of a frame (default: wall-clock time).
    """

    BG_MODELS = ("first", "running", "mog2")

    def __init__(self, min_area: int = 10000, threshold: int = 30, blur: int = 21,
                 bg: str = "first", alpha: float = 0.05, clock=None, proc_width: int = 0):
        if bg not in self.BG_MODELS:
            raise ValueError(f"bg must be one of {self.BG_MODELS}, got {bg!r}")
        self.min_area, self.threshold, self.blur, self.bg, self.alpha = min_area, threshold, blur, bg, alpha
        # 0 = full size; N = downscale wider frames to N px; AUTO (-1) = 640 px only for frames wider than 1280 px
        # (measured: on 768 px video the resize costs more than the smaller blur saves)
        self.proc_width = proc_width
        self.annotate = True              # False: skip drawing boxes / banner (nobody looks at the frames)
        self._mog = None
        self._bg8 = None                  # uint8 copy of the float background, refreshed when it changes
        self.clock = clock or (lambda idx: datetime.now())
        self.background = None
        self.idx = -1
        self.prev_motion = 0
        self.current = None           # open event dict
        self.events: list[dict] = []
        self.timeline: list[dict] = []

    def process(self, frame):
        self.idx += 1
        idx = self.idx
        tic = time.perf_counter()
        frame = _to_bgr(frame)
        blur = self.blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pw = self.proc_width if self.proc_width >= 0 else (AUTO_WIDTH if frame.shape[1] > AUTO_ABOVE else 0)
        if pw and gray.shape[1] > pw:                                # detect on a smaller copy
            gray = cv2.resize(gray, (pw, round(gray.shape[0] * pw / gray.shape[1])), interpolation=cv2.INTER_AREA)
            blur = max(3, round(blur * pw / frame.shape[1]) | 1)   # same blur in scene units
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
        if self.background is None:
            self.background = gray.astype("float32")
            if self.bg == "mog2":
                self._start_mog(gray)
            return None
        background = self.background
        if gray.shape != background.shape[:2]:   # resolution changed mid-stream
            gray = cv2.resize(gray, (background.shape[1], background.shape[0]))
            if not pw:
                frame = cv2.resize(frame, (background.shape[1], background.shape[0]))

        if self.bg == "mog2":
            if self._mog is None:             # switched to mog2 mid-stream (live UI): learn from the background
                self._start_mog(cv2.convertScaleAbs(background))
            diff = self._mog.apply(gray)
            thresh = cv2.dilate(cv2.threshold(diff, 200, 255, cv2.THRESH_BINARY)[1], None, iterations=2)
        else:
            if self._bg8 is None or self._bg8.shape != gray.shape:
                self._bg8 = cv2.convertScaleAbs(background)
            diff = cv2.absdiff(self._bg8, gray)
            thresh = cv2.dilate(cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)[1], None, iterations=2)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        sx, sy = frame.shape[1] / gray.shape[1], frame.shape[0] / gray.shape[0]   # 1.0 unless downscaled
        min_area = self.min_area / (sx * sy)                  # min_area and reported area are full-frame px²
        area, regions = 0.0, 0
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area:
                continue
            regions += 1
            area += a * sx * sy
            if not self.annotate:
                continue
            x, y, w, h = cv2.boundingRect(c)
            x, y, w, h = round(x * sx), round(y * sy), round(w * sx), round(h * sy)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (20, 15, 11), 4)     # dark edge +
            cv2.rectangle(frame, (x, y), (x + w, y + h), (32, 176, 255), 2)   # amber box (#FFB020)
        motion = int(regions > 0)
        now = self.clock(idx)

        if motion and not self.prev_motion:
            self.current = {"Start": now, "Start_frame": idx, "Peak_area": area}
        elif motion and self.current is not None:
            self.current["Peak_area"] = max(self.current["Peak_area"], area)
        elif not motion and self.prev_motion and self.current is not None:
            self.current.update(End=now, End_frame=idx)
            self.events.append(self.current)
            self.current = None
        self.prev_motion = motion
        row = {"frame": idx, "time": now, "motion": motion, "motion_area": area, "regions": regions}
        self.timeline.append(row)

        if self.bg == "running":   # slowly absorb the scene, so "ghosts" of objects in frame 0 fade
            cv2.accumulateWeighted(gray, background, self.alpha)
            self._bg8 = None
        if not self.annotate:
            row["proc_ms"] = round((time.perf_counter() - tic) * 1e3, 3)
            return frame, row, {"gray": gray, "diff": diff, "thresh": thresh}

        status = "MOTION" if motion else "no motion"
        text = f"{status}  {now:%H:%M:%S.%f}"[:-4]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        # motion = amber banner with dark text, still = slate banner with light text
        bg_col, fg_col = ((32, 176, 255), (20, 15, 11)) if motion else ((36, 27, 20), (201, 167, 127))
        cv2.rectangle(frame, (4, 4), (16 + tw, 14 + th), bg_col, -1)
        cv2.putText(frame, text, (10, 9 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fg_col, 2)
        row["proc_ms"] = round((time.perf_counter() - tic) * 1e3, 3)
        return frame, row, {"gray": gray, "diff": diff, "thresh": thresh}

    def _start_mog(self, gray) -> None:
        # varThreshold is a squared distance in std-devs; threshold/2 gives 15 at the default 30,
        # close to OpenCV's default 16. Shadow detection is off: on gray frames it marks dark moving
        # objects as "shadow" (127) and they would be missed.
        self._mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=max(4, self.threshold / 2),
                                                       detectShadows=False)
        self._mog.apply(gray, learningRate=1.0)

    def finish(self) -> None:
        """Close an event that is still open when the stream ends."""
        if self.current is not None:
            self.current.update(End=self.clock(self.idx), End_frame=self.idx)
            self.events.append(self.current)
            self.current = None

    def events_frame(self, include_open: bool = False) -> pd.DataFrame:
        rows = list(self.events)
        if include_open and self.current is not None:   # live view: show the ongoing event too
            rows.append({**self.current, "End": self.clock(self.idx), "End_frame": self.idx})
        ev = pd.DataFrame(rows, columns=["Start", "End", "Start_frame", "End_frame", "Peak_area"])
        ev.insert(2, "Duration_s", (ev["End"] - ev["Start"]).dt.total_seconds().round(3) if len(ev) else [])
        return ev


def list_cameras(max_index: int = 4) -> list[dict]:
    """Probe camera indices 0..max_index-1 and return the ones that deliver a frame:
    [{"index": 0, "width": 640, "height": 480}, ...]. Empty on a server without cameras."""
    found = []
    for i in range(max_index):
        cap = _open(i, True)
        try:
            if not cap.isOpened():
                continue
            ok, frame = False, None
            for _ in range(5):            # some cameras return a few empty frames first
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
            if ok and frame is not None:
                found.append({"index": i, "width": int(frame.shape[1]), "height": int(frame.shape[0])})
        finally:
            cap.release()
    return found


def detect_motion(source=0, min_area: int = 10000, threshold: int = 30, blur: int = 21,
                  bg: str = "first", alpha: float = 0.05, display: bool = False,
                  out_video: str | None = None, max_frames: int = 0,
                  start_time: datetime | None = None, on_frame=None,
                  warmup: int | None = None, max_read_failures: int | None = None,
                  realtime: bool = False, detector: MotionDetector | None = None,
                  proc_width: int = 0, threaded: bool = True, queue_size: int = 8) -> MotionResult:
    """Run motion detection over a webcam index or a video file path.

    on_frame(idx, annotated_bgr, row, stages) is called after every processed frame
    (row = the timeline entry, stages = gray/diff/thresh images); return False to stop.

    Robustness: webcams get `warmup` frames (default 10) to settle auto-exposure before
    the background is taken, transient read failures are retried (default 30 in a row,
    then one reopen), and frames whose size changes mid-stream are resized.
    realtime=True paces a video file at its own frame rate (replaying a file as a live feed).
    detector: pass your own MotionDetector to read its events while the run is going on
    (its clock is replaced by this source's clock; min_area etc. then come from it).
    proc_width: detect on frames downscaled to this width (0 = full size, -1 = auto: 640 px above 1280 px).
    threaded: decode in a reader thread (bounded queue of queue_size frames, no frames dropped),
    so decoding overlaps detection. threaded=False reads inline (same results, slower).
    The camera / file is always released, also when on_frame raises.
    """
    is_cam = isinstance(source, int) or str(source).isdigit()
    warmup = (10 if is_cam else 0) if warmup is None else warmup
    max_read_failures = (30 if is_cam else 0) if max_read_failures is None else max_read_failures
    cap = _open(source, is_cam)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    t0 = start_time or datetime.now()

    def stamp(idx: int) -> datetime:
        # webcam: real wall-clock time; file: position inside the video
        return datetime.now() if is_cam else t0 + timedelta(seconds=idx / fps)

    det = detector or MotionDetector(min_area, threshold, blur, bg, alpha, proc_width=proc_width)
    det.clock = stamp
    if detector is None:              # nothing looks at the frames: skip drawing boxes and banner
        det.annotate = bool(on_frame or out_video or display)
    stats = {"dropped": 0, "reopened": False, "skipped": 0}
    stop = threading.Event()
    frames: queue.Queue = queue.Queue(maxsize=queue_size)
    END = object()

    def read_frames():
        """Owns the capture: read / retry / reopen / warm-up; yields the frames to analyse."""
        nonlocal cap
        fails = 0
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    # file: end of video. webcam: often a transient hiccup -> retry, then reopen once
                    fails += 1
                    stats["dropped"] += 1
                    if fails <= max_read_failures:
                        time.sleep(0.01)
                        continue
                    if is_cam and not stats["reopened"]:
                        cap.release()
                        cap = _open(source, is_cam)
                        stats["reopened"], fails = True, 0
                        continue
                    return
                fails = 0
                if stats["skipped"] < warmup:    # let webcam exposure / white balance settle
                    stats["skipped"] += 1
                    continue
                yield frame
        finally:
            cap.release()

    def reader():
        """Reader thread: decode ahead into a bounded queue (waits for the detector, never drops a frame)."""
        try:
            for frame in read_frames():
                while not stop.is_set():
                    try:
                        frames.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except BaseException as e:               # surfaced in the calling thread
            frames.put(e)
        finally:
            frames.put(END)

    def queued_frames():
        while True:
            item = frames.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    th = None
    if threaded:
        th = threading.Thread(target=reader, name="motion-reader", daemon=True)
        th.start()
    source_frames = queued_frames() if threaded else read_frames()
    writer = None
    started = time.perf_counter()
    try:
        for frame in source_frames:
            if max_frames > 0 and det.idx + 1 >= max_frames:
                break
            out = det.process(frame)
            if realtime and not is_cam:   # hold each frame until its time in the video
                lag = (det.idx / fps) - (time.perf_counter() - started)
                if lag > 0:
                    time.sleep(lag)
            if out is None:               # this frame became the background
                continue
            frame, row, stages = out
            if on_frame is not None and on_frame(det.idx, frame, row, stages) is False:
                break
            if out_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if display:
                cv2.imshow("Gray Frame", stages["gray"])
                cv2.imshow("Difference Frame", stages["diff"])
                cv2.imshow("Threshold Frame", stages["thresh"])
                cv2.imshow("Color Frame", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stop.set()
        if not threaded:
            source_frames.close()         # releases the capture
        if th is not None:
            while th.is_alive():          # unblock the reader if it waits on a full queue
                try:
                    frames.get(timeout=0.05)
                except queue.Empty:
                    pass
            th.join()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    det.finish()                  # stream ended while motion was ongoing
    return MotionResult(det.events_frame(), pd.DataFrame(det.timeline), fps, det.idx + 1,
                        {"source": str(source), "min_area": det.min_area, "threshold": det.threshold, "bg": det.bg,
                         "dropped_reads": stats["dropped"] if is_cam else 0, "warmup_frames": stats["skipped"],
                         "reopened": stats["reopened"]})


def main(argv=None):
    ap = argparse.ArgumentParser(description="OpenCV motion detector")
    ap.add_argument("--source", default="0", help="webcam index or video file path")
    ap.add_argument("--min-area", type=int, default=10000, help="min contour area in px")
    ap.add_argument("--threshold", type=int, default=30, help="pixel difference threshold")
    ap.add_argument("--bg", choices=list(MotionDetector.BG_MODELS), default="first",
                    help="background model: first frame, running average, or OpenCV MOG2")
    ap.add_argument("--proc-width", type=int, default=0,
                    help="detect on frames downscaled to this width (0 = full size, -1 = auto)")
    ap.add_argument("--csv", default="Time_of_movements.csv", help="motion events CSV")
    ap.add_argument("--timeline", help="optional per-frame CSV")
    ap.add_argument("--out", help="optional annotated output video (.mp4)")
    ap.add_argument("--no-display", action="store_true", help="do not open OpenCV windows")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)

    res = detect_motion(a.source, a.min_area, a.threshold, bg=a.bg, display=not a.no_display, proc_width=a.proc_width,
                        out_video=a.out, max_frames=a.max_frames)
    res.events.to_csv(a.csv)
    if a.timeline:
        res.timeline.to_csv(a.timeline, index=False)
    moving = int(res.timeline["motion"].sum()) if len(res.timeline) else 0
    print(f"Processed {res.frames} frames @ {res.fps:.1f} fps; motion in {moving} frames; "
          f"{len(res.events)} event(s) -> {a.csv}")
    if len(res.events):
        print(res.events.to_string())
    return res


if __name__ == "__main__":
    main()
