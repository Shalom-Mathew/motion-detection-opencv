"""Record REAL results from motion_detection into docs/ for the static replay site.

    venv\\Scripts\\python.exe tools\\record_demo.py

    venv\\Scripts\\python.exe tools\\record_demo.py --videos-only   # only (re)encode the two mp4s

Writes docs/data.js (window.DEMO = {...}), small JPEGs under docs/assets/, and the annotated
clips as H.264 mp4 (docs/assets/pedestrians.mp4, synthetic.mp4: every frame, source frame rate,
640 px). The replay page plays those in a <video> element, so playback is smooth.
Every number and frame comes from running detect_motion() on the sample videos.
Encoding needs the ffmpeg command line tool (libx264) on PATH.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cv_project"))
import make_sample_video as gen  # noqa: E402
from motion_detection import detect_motion  # noqa: E402

DOCS, ASSETS = ROOT / "docs", ROOT / "docs" / "assets"
VTEST = ROOT / "sample_data" / "vtest.avi"
SYN = ROOT / "sample_data" / "synthetic_motion.avi"
VTEST_URL = "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi"


def jpg(img, name, width, q=62):
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ASSETS / name), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return f"assets/{name}"


VIDEO_W = 640


def encode_video(path, out, params, bg="running"):
    """Annotated clip -> H.264 mp4 (yuv420p, faststart: plays in every browser). Video frame k is
    detector frame k (frame 0, the background, is written unannotated)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH (needed to encode the replay videos)")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, first = cap.read()
    cap.release()
    h = int(first.shape[0] * VIDEO_W / first.shape[1]) // 2 * 2
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{VIDEO_W}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "slow",
                             "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)],
                            stdin=subprocess.PIPE)
    put = lambda img: proc.stdin.write(cv2.resize(img, (VIDEO_W, h), interpolation=cv2.INTER_AREA).tobytes())
    put(first)
    detect_motion(str(path), bg=bg, on_frame=lambda idx, frame, row, st: put(frame), **params)
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f"ffmpeg failed on {out}")
    return f"assets/{Path(out).name}"


def videos():
    out = {"pedestrians": encode_video(VTEST, ASSETS / "pedestrians.mp4", {"min_area": 1500, "threshold": 30}),
           "synthetic": encode_video(SYN, ASSETS / "synthetic.mp4", {"min_area": 5000, "threshold": 30})}
    for k, v in out.items():
        print(f"{k}: {v} {(DOCS / v).stat().st_size / 1e6:.2f} MB")
    return out


def record(path, tag, every, params, bg="running", keep=True):
    frames = []

    def on_frame(idx, frame, row, st):
        if keep and idx % every == 0:
            frames.append({"frame": idx,             # the annotated frames themselves are in the mp4
                           "mask": jpg(st["thresh"], f"{tag}_{idx:04d}_mask.jpg", 200, 50),
                           "diff": jpg(cv2.normalize(st["diff"], None, 0, 255, cv2.NORM_MINMAX),
                                       f"{tag}_{idx:04d}_diff.jpg", 200, 50)})
    t0 = time.perf_counter()
    res = detect_motion(str(path), bg=bg, on_frame=on_frame, **params)
    wall = time.perf_counter() - t0
    tl = res.timeline
    ev = [{"start_frame": int(r.Start_frame), "end_frame": int(r.End_frame), "duration_s": float(r.Duration_s),
           "peak_area": float(r.Peak_area)} for r in res.events.itertuples()]
    return {
        "file": path.name, "fps": res.fps, "frames": res.frames, "length_s": round(res.frames / res.fps, 2),
        "wall_s": round(wall, 2), "params": dict(params, bg=bg),
        "timeline": {"frame": tl.frame.tolist(), "area": tl.motion_area.round(0).astype(int).tolist(),
                     "regions": tl.regions.astype(int).tolist(), "motion": tl.motion.astype(int).tolist(),
                     "proc_ms": tl.proc_ms.round(2).tolist()},
        "events": ev, "samples": frames,
        "proc_ms": {"p50": round(float(tl.proc_ms.median()), 2), "p95": round(float(tl.proc_ms.quantile(.95)), 2),
                    "max": round(float(tl.proc_ms.max()), 2)},
    }


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    if "--videos-only" in sys.argv:          # same detector settings as the recorded run: frames match data.js
        if not SYN.exists():
            gen.make(str(SYN))
        videos()
        return
    for old in ASSETS.glob("*.jpg"):
        old.unlink()
    if not VTEST.exists():
        import urllib.request
        VTEST.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(VTEST_URL, VTEST)
    gen.make(str(SYN))

    ped = record(VTEST, "ped", 10, {"min_area": 1500, "threshold": 30})
    first = record(VTEST, "pedfirst", 10, {"min_area": 1500, "threshold": 30}, bg="first", keep=False)
    syn = record(SYN, "syn", 10, {"min_area": 5000, "threshold": 30})

    # ghost comparison: same frame with both background models
    cmp_frames = {}
    for mode in ("first", "running"):
        def grab(idx, frame, row, st, mode=mode):
            if idx in (150, 400):
                cmp_frames.setdefault(idx, {})[mode] = {"src": jpg(frame, f"cmp_{mode}_{idx}.jpg", 400),
                                                         "regions": int(row["regions"])}
        detect_motion(str(VTEST), min_area=1500, threshold=30, bg=mode, on_frame=grab, max_frames=401)

    truth = np.zeros(syn["frames"], bool)
    for a, b in gen.MOTION_RANGES:
        truth[a:b] = True
    pred = np.zeros(syn["frames"], bool)
    pred[[f for f, m in zip(syn["timeline"]["frame"], syn["timeline"]["motion"]) if m]] = True
    tp, fp, fn = int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())
    syn["truth"] = [list(r) for r in gen.MOTION_RANGES]
    syn["accuracy"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                       "exact_boundaries": [[e["start_frame"], e["end_frame"]] for e in syn["events"]]
                       == [list(r) for r in gen.MOTION_RANGES]}

    data = {
        "recorded_at": datetime.now().isoformat(timespec="minutes"),
        "machine": f"{platform.system()} laptop, {platform.machine()} CPU only (no GPU) · "
                   f"Python {platform.python_version()} · OpenCV {cv2.__version__}",
        "pedestrians": ped, "synthetic": syn,
        "compare": {"first": {"regions": first["timeline"]["regions"], "mean": round(float(np.mean(first["timeline"]["regions"])), 2)},
                    "running": {"regions": ped["timeline"]["regions"], "mean": round(float(np.mean(ped["timeline"]["regions"])), 2)},
                    "frames": cmp_frames},
    }
    vids = videos()
    data["pedestrians"]["video"], data["synthetic"]["video"] = vids["pedestrians"], vids["synthetic"]
    (DOCS / "data.js").write_text("// Generated by tools/record_demo.py from a real run. Do not edit.\n"
                                  "window.DEMO = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file() and "screenshots" not in f.parts)
    print(f"pedestrians: {ped['frames']} frames in {ped['wall_s']} s, {len(ped['events'])} event(s); "
          f"synthetic: {syn['events']} acc {syn['accuracy']}")
    print(f"ghost boxes mean first={data['compare']['first']['mean']} running={data['compare']['running']['mean']}")
    print(f"wrote docs/data.js + {len(list(ASSETS.glob('*.jpg')))} images, site size {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
