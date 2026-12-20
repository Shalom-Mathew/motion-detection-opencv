"""Headless UI test of app.py with Streamlit's AppTest.

Run:  venv\\Scripts\\python.exe tests\\test_app.py
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def btn(at, label):
    return next(b for b in at.button if b.label.startswith(label))


def test_synthetic_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    at.radio(key="video").set_value("Synthetic clip with known ground truth").run()
    btn(at, "Detect motion").click().run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Motion events"] == "2" and m["Frame precision"] == "100.0%" and m["Frame recall"] == "100.0%", m
    assert m["Boundary error"] == "0 frames", m
    at.radio(key="view").set_value("Background models").run()
    btn(at, "Compare the three").click().run()
    assert not at.exception, at.exception
    print("synthetic:", {k: m[k] for k in ("Video", "Processing", "Throughput", "Detector cost", "Time in motion")})


def test_pedestrian_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
    btn(at, "Detect motion").click().run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Video"] == "79.5 s" and m["Motion events"] == "1", m
    at.radio(key="view").set_value("Background models").run()
    btn(at, "Compare the three").click().run()
    assert not at.exception, at.exception
    assert at.radio(key="view").value == "Background models"   # view survives the rerun
    summ = [d.value for d in at.dataframe if "mean_boxes" in d.value.columns][0]
    assert summ.loc["running", "mean_boxes"] < summ.loc["first", "mean_boxes"], summ
    assert set(summ.index) == {"first", "running", "mog2"}, summ
    print("pedestrians:", {k: m[k] for k in ("Video", "Processing", "Throughput", "Detector cost")})
    print(summ.round(2).to_string())


def test_frame_store_cap():
    import sys
    sys.path.insert(0, str(ROOT))
    from smooth_view import FrameStore
    fs = FrameStore(cap=10)
    for i in range(1, 101):
        if fs.wants(i):
            fs.add(i, b"x" * 10)
    assert len(fs.items) <= 10 and fs.stride == 16, (len(fs.items), fs.stride)
    assert all(k % fs.stride == 0 for k in fs.items) and fs.nbytes() == 10 * len(fs.items)


if __name__ == "__main__":
    test_frame_store_cap(); print("PASS test_frame_store_cap")
    test_synthetic_flow(); print("PASS test_synthetic_flow")
    test_pedestrian_flow(); print("PASS test_pedestrian_flow")
