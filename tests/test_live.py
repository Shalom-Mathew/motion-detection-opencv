"""Headless tests of the Live camera mode (Streamlit AppTest).

Run:  venv\\Scripts\\python.exe tests\\test_live.py

* replay: the sample video replayed in real time through the live page
* browser: the synthetic ground-truth clip fed frame by frame as browser JPEG messages,
  exactly as the browser component sends them, checked against the known motion ranges
* local camera: a short run on camera 0, skipped when the machine has no camera
"""
import sys
import tempfile
from pathlib import Path

import cv2
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cv_project"))
sys.path.insert(0, str(ROOT))
import make_sample_video as gen  # noqa: E402
from browser_camera import encode_frame  # noqa: E402
from motion_detection import list_cameras  # noqa: E402

BROWSER = "Browser camera (also works on the hosted app)"
REPLAY = "Replay: recorded sample as a live feed"


def live_app(timeout=120):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=timeout).run()
    at.radio(key="mode").set_value("Live camera").run()
    assert not at.exception, at.exception
    return at


def btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_replay_as_live_feed():
    at = live_app()
    at.radio(key="live_source").set_value(REPLAY).run()
    at.slider(key="live_secs").set_value(10).run()
    btn(at, "Start").click().run()
    assert not at.exception, at.exception
    assert any("Run finished" in s.value for s in at.success), [s.value for s in at.success]
    ev = [d.value for d in at.dataframe][0]
    assert len(ev) >= 1, ev                       # pedestrians are moving from the start
    m = {x.label: x.value for x in at.metric}
    print("replay:", m, "| events", len(ev))


def test_browser_frames_match_ground_truth():
    with tempfile.TemporaryDirectory() as tmp:
        clip = gen.make(str(Path(tmp) / "clip.avi"))
        cap = cv2.VideoCapture(clip)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(encode_frame(f, 75))
        cap.release()
    at = live_app()
    at.radio(key="live_source").set_value(BROWSER).run()
    at.slider(key="live_area").set_value(5000).run()
    seq = 1
    at.session_state["bcam"] = {"session": "t1", "seq": seq, "event": "start"}
    at.run()
    for jpg in frames:
        seq += 1
        at.session_state["bcam"] = {"session": "t1", "seq": seq, "jpg": jpg, "w": 640, "h": 480}
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["bcam_ack"] == seq        # every frame answered with an annotated image
    det = at.session_state["bcam_det"]
    det.finish()
    # warm-up frames + background frame shift the index: browser frame k = clip frame k-1
    shift = 3 + 1 - 1
    got = [(a + shift, b + shift) for a, b in zip(det.events_frame().Start_frame, det.events_frame().End_frame)]
    print("browser: events (clip frames)", got, "truth", gen.MOTION_RANGES)
    assert got == gen.MOTION_RANGES, got
    assert at.session_state["bcam_out"].startswith("data:image/jpeg;base64,")


def test_browser_no_camera_offers_replay():
    at = live_app()
    at.radio(key="live_source").set_value(BROWSER).run()
    at.session_state["bcam"] = {"session": "t2", "seq": 1, "error": "NoCamera",
                                "message": "No camera was found by this browser."}
    at.run()
    assert any("recorded sample" in w.value for w in at.warning), [w.value for w in at.warning]
    btn(at, "Play the recorded sample").click().run()
    assert at.radio(key="live_source").value == REPLAY


def test_local_camera():
    cams = list_cameras(2)
    if not cams:
        print("SKIP test_local_camera: no camera on this machine")
        return
    at = live_app()
    label = next(o for o in at.radio(key="live_source").options if o.startswith("Camera 0"))
    at.radio(key="live_source").set_value(label).run()
    at.slider(key="live_secs").set_value(10).run()
    btn(at, "Start").click().run()
    assert not at.exception, at.exception
    assert any("Run finished" in s.value for s in at.success)
    det = at.session_state["live_det"]
    n = len(det.timeline)
    print(f"local camera 0: {n} frames in 10 s ({n / 10:.1f} fps), "
          f"detector median {sorted(r['proc_ms'] for r in det.timeline)[n // 2]:.2f} ms, events {len(det.events)}")
    assert n > 50
    cap = cv2.VideoCapture(0)                     # camera was released after the run
    assert cap.isOpened()
    cap.release()


if __name__ == "__main__":
    for t in (test_browser_frames_match_ground_truth, test_browser_no_camera_offers_replay,
              test_replay_as_live_feed, test_local_camera):
        t()
        print("PASS", t.__name__)
