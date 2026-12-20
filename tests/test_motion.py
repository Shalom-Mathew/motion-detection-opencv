"""Checks for motion_detection on a synthetic clip with known ground truth.

Run:  venv\\Scripts\\python.exe tests\\test_motion.py
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cv_project"))
import make_sample_video as gen  # noqa: E402
from motion_detection import detect_motion, main  # noqa: E402


def test_synthetic_ground_truth():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        res = detect_motion(clip, min_area=5000)
        assert res.frames == gen.N
        got = list(zip(res.events.Start_frame, res.events.End_frame))
        assert got == gen.MOTION_RANGES, got
        # durations in video time: 60 frames / 30 fps = 2.0 s
        assert list(res.events.Duration_s) == [2.0, 2.0]
        moving = set(res.timeline.frame[res.timeline.motion == 1])
        truth = {i for a, b in gen.MOTION_RANGES for i in range(a, b)}
        assert moving == truth


def test_open_event_closed_at_end_of_stream():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        res = detect_motion(clip, min_area=5000, max_frames=90)   # cut mid-motion
        assert list(zip(res.events.Start_frame, res.events.End_frame)) == [(60, 89)]


def test_no_motion_and_running_bg():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        res = detect_motion(clip, min_area=5000, max_frames=60)
        assert len(res.events) == 0 and res.timeline.motion.sum() == 0
        run = detect_motion(clip, min_area=5000, bg="running")
        assert list(zip(run.events.Start_frame, run.events.End_frame)) == gen.MOTION_RANGES


def test_mog2_downscale_and_reader_thread():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        base = detect_motion(clip, min_area=5000)
        inline = detect_motion(clip, min_area=5000, threaded=False)      # same frames, same results
        assert base.timeline.drop(columns=["proc_ms", "time"]).equals(inline.timeline.drop(columns=["proc_ms", "time"]))
        auto = detect_motion(clip, min_area=5000, proc_width=-1)          # 640 px clip: auto = full size
        assert base.timeline.drop(columns=["proc_ms", "time"]).equals(auto.timeline.drop(columns=["proc_ms", "time"]))
        for kw in (dict(bg="mog2"), dict(proc_width=320), dict(proc_width=320, bg="mog2")):
            res = detect_motion(clip, min_area=5000, **kw)
            got = list(zip(res.events.Start_frame, res.events.End_frame))
            assert got == gen.MOTION_RANGES, (kw, got)
        # areas stay in full-frame px² when detecting on a downscaled copy (block = 120x120 = 14,400)
        small = detect_motion(clip, min_area=5000, proc_width=320)
        assert abs(small.timeline.motion_area.max() - base.timeline.motion_area.max()) / base.timeline.motion_area.max() < 0.1


def test_threads_setting():
    import motion_detection as md
    before = md.cv2.getNumThreads()
    try:
        assert md.set_threads(1) == 1
    finally:
        md.cv2.setNumThreads(before)


def test_stop_early_releases_capture():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        res = detect_motion(clip, min_area=5000, on_frame=lambda *a: a[0] < 20)
        assert res.frames == 21
        Path(clip).unlink()            # Windows refuses this while the reader thread still holds the file


def test_cli_writes_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        clip = gen.make(str(t / "clip.avi"))
        main(["--source", clip, "--no-display", "--min-area", "5000", "--csv", str(t / "ev.csv"),
              "--timeline", str(t / "tl.csv"), "--out", str(t / "ann.mp4")])
        assert len((t / "ev.csv").read_text().strip().splitlines()) == 3   # header + 2 events
        assert len((t / "tl.csv").read_text().strip().splitlines()) == gen.N  # header + N-1 frames
        assert (t / "ann.mp4").stat().st_size > 10_000


# ---- webcam robustness (fake camera, no hardware needed) -------------------
import numpy as np  # noqa: E402
import motion_detection as md  # noqa: E402


class FakeCam:
    """Scripted capture: items are frames or None (a failed read)."""
    def __init__(self, items):
        self.items = list(items)

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0 if prop == md.cv2.CAP_PROP_FPS else 0

    def read(self):
        if not self.items:
            return False, None
        f = self.items.pop(0)
        return (f is not None), (None if f is None else f.copy())   # real cameras give fresh buffers

    def release(self):
        pass


def _scene(block=None, shape=(240, 320)):
    f = np.full((*shape, 3), 90, np.uint8)
    if block is not None:
        f[80:160, block:block + 80] = 230
    return f


def _run_fake(first, second=(), **kw):
    caps = [FakeCam(first), FakeCam(second)]
    orig = md._open
    md._open = lambda source, is_cam: caps.pop(0) if caps else FakeCam([])
    try:
        return md.detect_motion(0, min_area=2000, **kw)
    finally:
        md._open = orig


def test_webcam_warmup_dropouts_and_reopen():
    dark = [np.zeros((240, 320, 3), np.uint8)] * 10            # exposure settling
    still = [_scene()] * 20
    moving = [_scene(20 + 8 * i) for i in range(20)]
    hiccups = [None] * 5                                         # transient failures
    first = dark + still + hiccups + moving + [None] * 31        # then the camera "drops"
    second = [_scene()] * 15                                     # reopened camera, still scene
    res = _run_fake(first, second)
    assert res.meta["warmup_frames"] == 10
    assert res.meta["reopened"] is True and res.meta["dropped_reads"] >= 36
    # background = first still frame, so events = the 20 moving frames only
    assert len(res.events) == 1, res.events
    e = res.events.iloc[0]
    assert (e.Start_frame, e.End_frame) == (20, 40), e


def test_size_change_and_gray_frames():
    frames = [_scene()] * 5 + [_scene(shape=(480, 640))] * 5 + \
             [md.cv2.cvtColor(_scene(100), md.cv2.COLOR_BGR2GRAY)] * 5 + [_scene()] * 5
    res = _run_fake(frames, warmup=0, max_read_failures=0)
    assert res.frames == 20
    assert list(zip(res.events.Start_frame, res.events.End_frame)) == [(10, 15)], res.events


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
