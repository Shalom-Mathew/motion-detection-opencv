"""Streamlit demo for the OpenCV motion detector.

    venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cv_project"))
import make_sample_video as gen  # noqa: E402
from motion_detection import detect_motion  # noqa: E402
sys.path.insert(0, str(ROOT))
from smooth_view import FrameStore, Pacer, frame_html, jpeg  # noqa: E402
import motion_detection as md  # noqa: E402

if os.environ.get("RENDER") and not os.environ.get("MOTION_CV_THREADS"):
    md.set_threads(1)      # 0.1 CPU quota: one OpenCV thread does ~4x more frames per CPU-second

SAMPLES = {
    "Pedestrians (OpenCV sample, real camera)": ROOT / "sample_data" / "vtest.avi",
    "Synthetic clip with known ground truth": ROOT / "sample_data" / "synthetic_motion.avi",
}
THUMB_W = 320          # pipeline-stage thumbnails (frame inspector, four per row)
STORE_CAP = 900        # frames kept for the inspector (about 50 MB at most); longer videos keep every 2nd, 4th...
PREVIEW_FPS = 30       # steady display rate of the processing preview
PREVIEW_MAX_S = 12     # a long video is previewed in about this long (every 2nd/3rd frame), never longer

st.set_page_config(page_title="Motion detection · OpenCV", page_icon=":material/videocam:", layout="wide")

def apply_theme():
    """Theme "Nightwatch": tokens live in .streamlit/config.toml, documented in THEME.md.
    CSS adds a console-style header, dark text on amber buttons (contrast) and metric tiles."""
    st.markdown("""<style>
    [data-testid='stHeader'] {background: transparent;}
    button[kind='primary'], button[kind='primary'] p {color: #0B0F14 !important; font-weight: 700;}
    .nw-hero {border-left: 4px solid #FFB020; padding: .4rem 1rem; margin-bottom: .6rem;
              background: #141B24; border-radius: 4px;}
    .nw-hero h1 {font-family: monospace; margin: 0; padding: 0; font-size: 1.9rem; letter-spacing: .02em;}
    .nw-hero p {margin: .2rem 0 0 0; color: #7D8B99; font-family: monospace; font-size: .85rem;}
    .nw-rec {display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; background: #FF6B4A;
             margin-right: .5rem; vertical-align: middle;}
    [data-testid='stMetric'] {background: #141B24; border: 1px solid #243040; border-radius: 4px;
                              padding: .55rem .8rem;}
    [data-testid='stMetricValue'] {color: #FFB020; font-family: monospace;}
    </style>""", unsafe_allow_html=True)


apply_theme()

ss = st.session_state


def thumb(img: np.ndarray) -> bytes:
    h, w = img.shape[:2]
    small = cv2.resize(img, (THUMB_W, int(h * THUMB_W / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


def run(path: Path, min_area, threshold, bg, max_frames, live=True, keep_frames=True, proc_width=0):
    """Run the detector. live=True shows a smooth preview while it runs: detection runs in a
    worker thread (its own reader thread decodes ahead), and this thread plays the annotated
    frames in order at a steady PREVIEW_FPS in one placeholder, never ahead of the detector."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.release()
    if max_frames:
        total = min(total, max_frames)
    store = FrameStore(STORE_CAP)                       # inspector frames (encoded once, capped)
    pending = {}                                        # JPEGs waiting for the preview (frames it will show)
    stride = max(1, math.ceil(total / (PREVIEW_FPS * PREVIEW_MAX_S)))
    stop = threading.Event()
    out = {"res": None, "err": None, "last": -1, "wall": 0.0, "pos": 0}
    t0 = time.perf_counter()

    def on_frame(idx, frame, row, dbg):
        # the preview shows every `stride`-th frame, or every frame once it has caught up with the detector
        show = live and (idx % stride == 0 or out["pos"] >= idx - stride)
        keep = keep_frames and store.wants(idx)
        jpg = jpeg(frame) if (show or keep) else None
        if show:
            pending[idx] = jpg
        if keep:
            store.add(idx, (jpg, {k: thumb(v) for k, v in dbg.items()}))
        out["last"] = idx
        return not stop.is_set()

    def work():
        try:
            out["res"] = detect_motion(str(path), min_area=min_area, threshold=threshold, bg=bg,
                                       max_frames=max_frames, on_frame=on_frame, proc_width=proc_width)
        except BaseException as e:      # shown in the page thread
            out["err"] = e
        finally:
            out["wall"] = time.perf_counter() - t0

    if not live:
        work()
    else:
        worker = threading.Thread(target=work, name="motion-worker", daemon=True)
        bar = st.progress(0.0, text="Starting…")
        preview = st.empty()
        pacer = Pacer(PREVIEW_FPS)
        pos, shown_at = 0, -1
        worker.start()
        try:
            while True:
                done = not worker.is_alive()
                last = out["last"]
                if pos > last and done:
                    break
                ready = [i for i in range(pos, min(pos + stride, last + 1)) if i in pending]
                if ready:                                   # next frame in order (skipping `stride - 1`)
                    i = ready[-1]
                    if i != shown_at:
                        el = time.perf_counter() - t0
                        speed = (last + 1) / el if el > 0 else 0
                        preview.markdown(frame_html(pending[i], f"frame {i + 1}/{total} · detector {speed:.0f} fps · "
                                                               f"preview {pacer.fps:.0f} fps"
                                                               + (" · every %d frames" % stride if stride > 1 else "")),
                                         unsafe_allow_html=True)
                        pacer.shown()
                        shown_at = i
                        if pacer.ticks % 8 == 0:
                            bar.progress(min((last + 1) / total, 1.0),
                                         text=f"analysed {last + 1}/{total} frames · {speed:.0f} fps"
                                              + (" · done, finishing preview" if done else ""))
                    pos = out["pos"] = i + 1
                    for k in [k for k in list(pending) if k < pos]:   # shown or skipped: free it
                        pending.pop(k, None)
                elif pos < last or (done and pos <= last):  # not queued (skipped by the stride, or the background)
                    pos = out["pos"] = pos + 1
                    continue
                pacer.wait()
        finally:
            stop.set()                                      # a click during the run reruns the script: stop the worker
            worker.join()
        bar.empty()
        preview.empty()
        out["preview_fps"] = pacer.fps
    if out["err"] is not None:
        raise out["err"]
    frames = {k: v[0] for k, v in store.items.items()}
    stages = {k: v[1] for k, v in store.items.items()}
    return out["res"], out["wall"], frames, stages, out.get("preview_fps")


def ensure_sample(path: Path) -> Path:
    """Sample videos are not stored in git: regenerate the synthetic one, fetch OpenCV's public vtest.avi."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        if "synthetic" in path.name:
            gen.make(str(path))
        else:
            import urllib.request
            with st.spinner("Downloading OpenCV sample video (8 MB)…"):
                urllib.request.urlretrieve("https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi", path)
    return path


# -------------------------------------------------------------- sidebar ----
with st.sidebar:
    mode = st.radio("Mode", ["Recorded video", "Live camera"], horizontal=True, key="mode",
                    help="Live camera: a camera on this computer, your browser's camera, "
                         "or a real-time replay of the sample when no camera is found")
    if mode == "Live camera":
        st.header("Detector")
        params = dict(
            min_area=st.slider("Minimum object area (px²)", 200, 20000, 3000, 100, key="live_area",
                               help="Contours smaller than this are ignored. At 640×480 a person is roughly 10–60k px²"),
            threshold=st.slider("Pixel difference threshold", 5, 100, 30, key="live_thr"),
            bg=st.radio("Background model", ["running", "first", "mog2"], horizontal=True, key="live_bg",
                        help="running = adapts to lighting changes and to things that stay still; "
                             "first = the first frame, forever; "
                             "mog2 = OpenCV's per-pixel Gaussian-mixture subtractor"),
            proc_width=st.selectbox("Processing width", [-1, 0, 640, 384], index=0, key="live_pw",
                                    format_func=lambda w: {-1: "auto (640 px above 1280 px)", 0: "full size"}.get(w, f"{w} px (downscaled)"),
                                    help="Detection runs on a downscaled copy; boxes are drawn on the full frame"))
        st.caption("Same pipeline as the recorded demo: grayscale → blur → |frame − background| → threshold → "
                   "dilate → contours ≥ min area.")
    else:
        st.header("Input")
        choice = st.radio("Video", list(SAMPLES) + ["Upload your own"], key="video")

if mode == "Live camera":
    st.markdown("<div class='nw-hero'><h1><span class='nw-rec'></span>MOTION DETECTION · LIVE</h1>"
                "<p>camera on this computer · your browser camera · replay fallback</p></div>",
                unsafe_allow_html=True)
    from live import live_page
    live_page(params, ensure_sample(SAMPLES["Pedestrians (OpenCV sample, real camera)"]))
    st.stop()

with st.sidebar:
    if choice == "Upload your own":
        up = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm"])
        path = None
        if up:
            path = Path(tempfile.gettempdir()) / f"motion_demo_{up.name}"
            path.write_bytes(up.getvalue())
    else:
        path = ensure_sample(SAMPLES[choice])
    st.header("Detector")
    min_area = st.slider("Minimum object area (px²)", 200, 20000, 1500 if "Pedestrian" in choice else 5000, 100,
                         help="Contours smaller than this are ignored (noise, leaves, compression artefacts)")
    threshold = st.slider("Pixel difference threshold", 5, 100, 30,
                          help="How much a pixel must change (0–255) to count as 'changed'")
    bg = st.radio("Background model", ["running", "first", "mog2"], horizontal=True,
                  help="first = the first frame, forever. running = slowly updating average, "
                       "so objects present in frame 0 don't leave 'ghost' boxes and lighting drift is absorbed. "
                       "mog2 = OpenCV's per-pixel Gaussian-mixture subtractor (handles flicker; splits events more often)")
    proc_w = st.selectbox("Processing width", [-1, 0, 640, 384], index=0,
                          format_func=lambda w: {-1: "auto (640 px above 1280 px)", 0: "full size"}.get(w, f"{w} px (downscaled)"),
                          help="Detection runs on a copy downscaled to this width; boxes are drawn on the full "
                               "frame and areas stay in full-frame px². Smaller = faster, slightly coarser boxes")
    max_s = st.number_input("Limit to first N seconds (0 = whole video)", 0, 3600, 0)
    go = st.button("Detect motion", type="primary", width="stretch", disabled=path is None)
    st.caption("Pipeline: grayscale → Gaussian blur → |frame − background| → threshold → dilate → "
               "contours ≥ min area. Pure OpenCV on CPU.")

st.markdown("<div class='nw-hero'><h1><span class='nw-rec'></span>MOTION DETECTION</h1>"
            "<p>opencv frame differencing · events logged to csv · per-frame timing</p></div>",
            unsafe_allow_html=True)

if go and path is not None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    res, wall, frames, stages, preview_fps = run(path, min_area, threshold, bg, int(max_s * fps), proc_width=proc_w)
    ss.result = dict(res=res, wall=wall, frames=frames, stages=stages, name=path.name, preview_fps=preview_fps,
                     synthetic="synthetic" in path.name, params=dict(min_area=min_area, threshold=threshold, bg=bg,
                                                                      max_frames=int(max_s * fps), proc_width=proc_w),
                     path=path)

if "result" not in ss:
    st.info("Pick a video in the sidebar and press **Detect motion**. "
            "The synthetic clip has known motion in frames 60–119 and 150–209, so accuracy can be checked.")
    st.stop()

R = ss.result
res, tl, ev = R["res"], R["res"].timeline, R["res"].events
video_s = res.frames / res.fps
tl = tl.assign(t=tl.frame / res.fps)

# ------------------------------------------------------------- headline ----
m = st.columns(3) + st.columns(3)
m[0].metric("Video", f"{video_s:.1f} s", f"{res.frames} frames @ {res.fps:.0f} fps", delta_color="off")
m[1].metric("Processing", f"{R['wall']:.1f} s", f"{video_s / R['wall']:.1f}× real time")
m[2].metric("Throughput", f"{res.frames / R['wall']:.0f} fps")
m[3].metric("Detector cost", f"{tl.proc_ms.median():.1f} ms", f"p95 {tl.proc_ms.quantile(.95):.1f} ms",
            delta_color="off")
m[4].metric("Motion events", len(ev))
m[5].metric("Time in motion", f"{100 * tl.motion.mean():.0f} %")

VIEWS = ["Timeline", "Frame inspector", "Events & CSV", "Background models", "Performance"]
view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
st.divider()

# ------------------------------------------------------------- timeline ----
if view == VIEWS[0]:
    base = alt.Chart(tl).encode(x=alt.X("t:Q", title="video time (s)"))
    area = base.mark_area(opacity=0.75, interpolate="step-after", color="#7FA7C9").encode(
        y=alt.Y("motion_area:Q", title="moving area (px²)"),
        tooltip=["frame", alt.Tooltip("t", format=".2f"), "motion_area", "regions"])
    layers = [area]
    if len(ev):
        evd = ev.assign(s=ev.Start_frame / res.fps, e=ev.End_frame / res.fps, n=range(1, len(ev) + 1))
        layers.insert(0, alt.Chart(evd).mark_rect(opacity=0.22, color="#FFB020").encode(
            x="s:Q", x2="e:Q", tooltip=["n", "Duration_s", "Peak_area"]))
    st.altair_chart(alt.layer(*layers).properties(height=260), use_container_width=True)
    st.caption("Amber bands = detected motion events. Filled area = total area of moving regions per frame.")
    st.altair_chart(base.mark_line(interpolate="step-after").encode(
        y=alt.Y("regions:Q", title="moving objects")).properties(height=140), use_container_width=True)

    if R["synthetic"]:
        truth = np.zeros(res.frames, bool)
        for a, b in gen.MOTION_RANGES:
            truth[a:b] = True
        pred = np.zeros(res.frames, bool)
        pred[tl.frame[tl.motion == 1].to_numpy()] = True
        tp, fp, fn = (truth & pred).sum(), (~truth & pred).sum(), (truth & ~pred).sum()
        st.subheader("Accuracy vs ground truth")
        c = st.columns(4)
        c[0].metric("Frame precision", f"{tp / max(tp + fp, 1):.1%}")
        c[1].metric("Frame recall", f"{tp / max(tp + fn, 1):.1%}")
        c[2].metric("Events expected / found", f"{len(gen.MOTION_RANGES)} / {len(ev)}")
        c[3].metric("Boundary error", "0 frames" if list(zip(ev.Start_frame, ev.End_frame)) == gen.MOTION_RANGES
                    else "see events tab")

# ------------------------------------------------------ frame inspector ----
if view == VIEWS[1]:
    if not R["frames"]:
        st.info("No frames stored.")
    else:
        keys = sorted(R["frames"])
        step = keys[1] - keys[0] if len(keys) > 1 else 1
        snap = lambda x: min(keys, key=lambda k: abs(k - x))
        if len(ev):
            jump = st.selectbox("Jump to event", ["–"] + [f"#{i + 1}: frames {r.Start_frame}–{r.End_frame} "
                                                          f"({r.Duration_s:.1f} s)" for i, r in ev.iterrows()])
            default = keys[0] if jump == "–" else snap(int(ev.iloc[int(jump.split(":")[0][1:]) - 1].Start_frame))
        else:
            default = keys[0]
        f = st.slider("Frame", keys[0], keys[-1], default, step=step,
                      help=None if step == 1 else f"Long video: every {step}th frame is kept for inspection")
        row = tl.set_index("frame").loc[f]
        st.write(f"**t = {f / res.fps:.2f} s** · {':orange[■ MOTION]' if row.motion else ':gray[□ still]'} · "
                 f"{int(row.regions)} object(s) · area {int(row.motion_area)} px² · {row.proc_ms:.2f} ms")
        cols = st.columns(4)
        for col, (label, img) in zip(cols, [("Detections", R["frames"][f]), ("Blurred gray", R["stages"][f]["gray"]),
                                            ("|frame − background|", R["stages"][f]["diff"]),
                                            ("Threshold + dilate", R["stages"][f]["thresh"])]):
            col.image(img, caption=label, width="stretch")

# ------------------------------------------------------------ events/csv ----
if view == VIEWS[2]:
    if len(ev):
        st.dataframe(ev, width="stretch", hide_index=False)
    else:
        st.info("No motion events.")
    c1, c2 = st.columns(2)
    c1.download_button("Download events CSV (Time_of_movements.csv)", ev.to_csv().encode(),
                       "Time_of_movements.csv", "text/csv", width="stretch")
    c2.download_button("Download per-frame timeline CSV", tl.to_csv(index=False).encode(),
                       "motion_timeline.csv", "text/csv", width="stretch")
    st.caption("For video files, Start/End are the run start time plus the position in the video; "
               "for a webcam (CLI) they are wall-clock times.")

# ------------------------------------------------------ background models ----
if view == VIEWS[3]:
    st.write("**first** compares every frame with frame 0: anything that was there at frame 0 and later moves "
             "keeps showing as 'motion' at its old place (a ghost box). **running** is an average that slowly "
             "forgets the past. **mog2** models each pixel as a mixture of Gaussians and adapts on its own.")
    if st.button("Compare the three background models on this video"):
        p = R["params"]
        out = []
        for mode in ("first", "running", "mog2"):
            r, w, _, _, _ = run(R["path"], p["min_area"], p["threshold"], mode, p["max_frames"],
                                live=False, keep_frames=False, proc_width=p.get("proc_width", 0))
            out.append(r.timeline.assign(model=mode, t=r.timeline.frame / r.fps))
        both = pd.concat(out)
        ss.compare = both
    if "compare" in ss:
        both = ss.compare
        st.altair_chart(alt.Chart(both).mark_line(interpolate="step-after").encode(
            x=alt.X("t:Q", title="video time (s)"), y=alt.Y("regions:Q", title="boxes per frame"),
            color=alt.Color("model:N", title="background", scale=alt.Scale(domain=["first", "running", "mog2"],
                                                                           range=["#7FA7C9", "#FFB020", "#8FD694"])),
            strokeDash=alt.StrokeDash("model:N", scale=alt.Scale(domain=["first", "running", "mog2"],
                                                                 range=[[6, 3], [1, 0], [2, 2]]), legend=None)).properties(height=260), use_container_width=True)
        summary = both.groupby("model").agg(mean_boxes=("regions", "mean"), motion_frames=("motion", "sum"),
                                            mean_area=("motion_area", "mean"), median_ms=("proc_ms", "median"))
        st.dataframe(summary.round(2), width="stretch")

# ------------------------------------------------------------ performance ----
if view == VIEWS[4]:
    st.altair_chart(alt.Chart(tl).mark_line().encode(
        x=alt.X("t:Q", title="video time (s)"), y=alt.Y("proc_ms:Q", title="detector ms / frame")
    ).properties(height=220), use_container_width=True)
    p = tl.proc_ms
    st.write(f"Per-frame detector cost: median **{p.median():.2f} ms**, p95 **{p.quantile(.95):.2f} ms**, "
             f"max {p.max():.2f} ms → the detector alone could run at ~{1000 / p.median():.0f} fps. "
             f"End-to-end throughput including decoding and preview was {res.frames / R['wall']:.0f} fps"
             + (f"; the preview was shown at a steady {R['preview_fps']:.0f} fps." if R.get("preview_fps") else "."))
    st.caption(f"Settings: {R['params']} · source {R['name']}")
