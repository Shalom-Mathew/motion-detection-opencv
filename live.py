"""Live camera mode for the motion detection demo (imported by app.py).

Three sources, same detector (MotionDetector in cv_project/motion_detection.py), same overlay:
  * a camera on this computer, read with cv2.VideoCapture (device index chosen in the UI)
  * the viewer's browser camera: frames go to this Python backend and come back annotated,
    so it also works on the hosted app, whose server has no camera
  * a replay of the recorded sample video, paced in real time, when no camera is found
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from browser_camera import browser_camera, decode_frame, encode_frame
from motion_detection import MotionDetector, detect_motion, list_cameras
from smooth_view import Pacer, frame_html, jpeg

ss = st.session_state
LIVE_FPS = 30                                     # display rate cap; the source sets the real rate
BROWSER = "Browser camera (also works on the hosted app)"
REPLAY = "Replay: recorded sample as a live feed"
ON_SERVER = bool(os.environ.get("RENDER"))      # Render sets RENDER=true; its servers have no camera
BROWSER_WARMUP = 3                                # frames ignored while the browser camera adjusts exposure


@st.cache_data(ttl=600, show_spinner="Looking for cameras on this computer…")
def probe_cameras(nonce: int) -> list[dict]:
    return [] if ON_SERVER else list_cameras(4)


def _stats(det: MotionDetector, elapsed: float, frames_shown: int) -> dict:
    tl = det.timeline
    ms = pd.Series([r["proc_ms"] for r in tl[-300:]]) if tl else pd.Series(dtype=float)
    last = tl[-1] if tl else {"regions": 0, "motion": 0}
    events = len(det.events) + (det.current is not None)
    return {
        "Status": "MOTION" if last["motion"] else "still",
        "Objects now": int(last["regions"]),
        "Events": events,
        "Time in motion": f"{100 * sum(r['motion'] for r in tl) / max(len(tl), 1):.0f} %",
        "Frame rate": f"{frames_shown / elapsed:.1f} fps" if elapsed > 0 else "–",
        "Detector cost": f"{ms.median():.1f} ms" if len(ms) else "–",
    }


def _metrics(box, s: dict):
    with box.container():
        cols = st.columns(len(s))
        for c, (k, v) in zip(cols, s.items()):
            c.metric(k, v)


def _chart(box, det: MotionDetector, n: int = 300):
    """Moving-area sparkline of the last n frames, drawn as inline SVG: it can be redrawn
    many times a second without the chart library's data-set churn."""
    tl = det.timeline[-n:]
    if len(tl) < 2:
        return
    W, H = 1000, 120
    top = max(max(r["motion_area"] for r in tl), 1.0)
    xs = [i * W / (n - 1) for i in range(len(tl))]
    pts = " ".join(f"{x:.1f},{H - r['motion_area'] / top * (H - 6):.1f}" for x, r in zip(xs, tl))
    bands = "".join(f'<rect x="{x:.1f}" y="0" width="{W / (n - 1) + .5:.1f}" height="{H}" fill="#FFB020" opacity=".18"/>'
                    for x, r in zip(xs, tl) if r["motion"])
    box.markdown(
        f'<div style="font:12px monospace;color:#7D8B99">moving area, last {len(tl)} frames '
        f'(peak {top:,.0f} px²) · amber = motion</div>'
        f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" role="img" aria-label="moving area over recent frames" '
        f'style="width:100%;height:120px;background:#141B24;border:1px solid #243040;border-radius:4px">'
        f'{bands}<polyline points="{xs[0]:.1f},{H} {pts} {xs[-1]:.1f},{H}" fill="rgba(127,167,201,.35)" '
        f'stroke="#7FA7C9" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>',
        unsafe_allow_html=True)


def _summary(det: MotionDetector, label: str):
    """Events table + CSV downloads after a run (or during a browser run)."""
    ev = det.events_frame(include_open=True)
    tl = pd.DataFrame(det.timeline)
    st.markdown(f"**Events · {label}**")
    if len(ev):
        st.dataframe(ev, width="stretch")
    else:
        st.caption("No motion events yet.")
    if len(tl):
        c1, c2 = st.columns(2)
        c1.download_button("Download events CSV", ev.to_csv().encode(), "Time_of_movements_live.csv",
                           "text/csv", width="stretch")
        c2.download_button("Download per-frame timeline CSV", tl.to_csv(index=False).encode(),
                           "motion_timeline_live.csv", "text/csv", width="stretch")


# ----------------------------------------------------- local camera / replay ----
def _run_capture(source, label: str, params: dict, seconds: int, realtime: bool):
    """Capture + detection run in a worker thread (with the detector's own reader thread);
    this thread shows the newest annotated frame at a steady pace in one placeholder."""
    det = MotionDetector(**params)
    ss.live_det, ss.live_label = det, label
    feed, mbox, cbox = st.empty(), st.empty(), st.empty()
    stop = threading.Event()
    latest = {"cur": None, "n": 0, "err": None}
    t0 = time.perf_counter()

    def on_frame(idx, frame, row, stages):
        latest["cur"] = (idx, frame, bool(row["motion"]))     # encoded by the page thread, only if shown
        latest["n"] += 1
        return not stop.is_set() and time.perf_counter() - t0 < seconds

    def work():
        try:
            detect_motion(source, realtime=realtime, detector=det, on_frame=on_frame)
        except IOError as e:
            latest["err"] = e

    worker = threading.Thread(target=work, name="motion-live", daemon=True)
    pacer, shown, last_ui = Pacer(LIVE_FPS), -1, 0.0
    worker.start()
    try:
        while True:
            alive, cur = worker.is_alive(), latest["cur"]
            if cur is not None and cur[0] != shown:
                shown, frame, motion = cur
                el = time.perf_counter() - t0
                feed.markdown(frame_html(jpeg(frame), f"{label} · frame {shown} · {el:.0f}/{seconds} s · "
                                                      f"{'MOTION' if motion else 'still'}", motion),
                              unsafe_allow_html=True)
                pacer.shown()
            now = time.perf_counter()
            if now - last_ui > 0.5 and latest["n"]:
                last_ui = now
                _metrics(mbox, _stats(det, now - t0, latest["n"]))
                _chart(cbox, det)
            if not alive:
                break
            pacer.wait()
    finally:
        stop.set()                    # Stop button (or any click) reruns the script: end the worker too
        worker.join()
    if latest["err"] is not None:
        st.error(f"Could not open {label}: {latest['err']}")
        return
    det.finish()
    ss.live_done = True
    st.rerun()


def _local_section(source, label: str, params: dict, realtime: bool):
    c = st.columns([1, 1, 3])
    seconds = c[2].slider("Stop automatically after (s)", 10, 600, 60, 10, key="live_secs")
    start = c[0].button("Start", type="primary", width="stretch", key="live_start")
    c[1].button("Stop", width="stretch", key="live_stop")     # any click interrupts the running loop
    if start:
        ss.pop("live_det", None)
        ss.live_done = False
        _run_capture(source, label, params, seconds, realtime)
    det = ss.get("live_det")
    if det is not None:
        if det.current is not None:           # stopped with the button while motion was ongoing
            det.finish()
        st.success(f"Run finished: {len(det.timeline)} frames analysed.")
        _metrics(st.empty(), {k: v for k, v in _stats(det, 0, 0).items() if k not in ("Frame rate", "Status")})
        _chart(st.empty(), det)
        _summary(det, ss.get("live_label", label))
    else:
        st.info(f"Press **Start** to run the detector on {label}. Move in front of the camera: "
                "boxes and the MOTION banner appear in real time; events are logged as in the recorded demo.")


# ------------------------------------------------------------ browser camera ----
def _use_replay():
    """Button callback (runs before the rerun, so the source radio can still be changed)."""
    ss.live_source, ss.bcam_error = REPLAY, None


@st.fragment
def _browser_section(params: dict):
    msg = ss.get("bcam")
    if msg and msg.get("seq") != ss.get("bcam_seq"):
        ss.bcam_seq = msg["seq"]
        if msg.get("session") != ss.get("bcam_session"):          # new camera session: fresh detector
            ss.bcam_session, ss.bcam_det, ss.bcam_out, ss.bcam_ack = msg.get("session"), MotionDetector(**params), None, None
            ss.bcam_t0, ss.bcam_frames, ss.bcam_error = time.perf_counter(), 0, None
        det: MotionDetector = ss.bcam_det
        det.min_area, det.threshold, det.bg = params["min_area"], params["threshold"], params["bg"]   # sliders act live
        if msg.get("jpg"):
            frame = decode_frame(msg["jpg"])
            ss.bcam_frames += 1
            if ss.bcam_frames <= BROWSER_WARMUP:
                out, caption = frame, "warming up"
            else:
                res = det.process(frame)
                if res is None:
                    out, caption = frame, "learning background"
                else:
                    out, caption = res[0], "MOTION" if res[1]["motion"] else "still"
            ss.bcam_out, ss.bcam_ack, ss.bcam_caption = encode_frame(out), msg["seq"], caption
        elif msg.get("event") == "stop":
            det.finish()
        elif msg.get("error"):
            ss.bcam_error = msg

    browser_camera(key="bcam", session=ss.get("bcam_session"), ack=ss.get("bcam_ack"),
                   annotated=ss.get("bcam_out"), caption=ss.get("bcam_caption", ""), max_fps=10)

    err = ss.get("bcam_error")
    if err:
        if err["error"] in ("NoCamera", "Unsupported"):
            st.warning(f"{err['message']} Showing the recorded sample as a live feed instead.")
            st.button("Play the recorded sample", type="primary", on_click=_use_replay)
        else:
            st.warning(err["message"])
    det = ss.get("bcam_det")
    if det is not None and det.timeline:
        _metrics(st, _stats(det, time.perf_counter() - ss.bcam_t0, len(det.timeline)))
        _chart(st, det)
        _summary(det, "browser camera")
    st.caption("Each frame is captured in your browser, sent to the server as a JPEG, analysed by the same "
               "OpenCV detector as the recorded demo, and sent back annotated. One frame is in flight at a time, "
               "so the frame rate adapts to the network and server.")


# ------------------------------------------------------------------- page ----
def live_page(params: dict, sample_path: Path):
    cams = probe_cameras(ss.get("cam_nonce", 0))
    local = {f"Camera {c['index']} on this computer ({c['width']}×{c['height']})": c["index"] for c in cams}
    options = list(local) + [BROWSER, REPLAY]
    if ss.get("live_source") not in options:
        ss.live_source = options[0]
    top = st.columns([4, 1])
    src = top[0].radio("Camera source", options, key="live_source", horizontal=True)
    if top[1].button("Rescan cameras", width="stretch", disabled=ON_SERVER):
        ss.cam_nonce = ss.get("cam_nonce", 0) + 1
        st.rerun()
    if not local:
        st.caption("No camera found on " + ("the server (hosted app)" if ON_SERVER else "this computer") +
                   ". Use the browser camera, or the replay of the recorded sample.")

    if src in local:
        _local_section(local[src], f"camera {local[src]}", params, realtime=False)
    elif src == BROWSER:
        _browser_section(params)
    else:
        _local_section(str(sample_path), "the recorded sample (real-time replay)", params, realtime=True)
