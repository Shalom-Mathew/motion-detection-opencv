# Motion Detection (OpenCV)

Watches a webcam or video file, boxes anything that moves, and logs every motion event (start, end, duration, frames, peak area) to CSV. Optionally it also writes a per-frame timeline and an annotated video. It comes with a "Nightwatch" Streamlit console for exploring a run frame by frame.

**Live app:** RENDER_URL · **Recorded replay (no server):** https://motion-detection-demo.pages.dev

![Overview](docs/screenshots/ui_nightwatch_overview.jpg)

## Features

- **Classic frame-differencing pipeline:** grayscale, Gaussian blur, absolute difference against a background, threshold, dilate, then contours above a minimum area.
- **Three background models:** `first` keeps the first frame (the original behavior). `running` uses a running average, which removes the "ghost" boxes left by objects that were in the first frame and later moved. `mog2` uses OpenCV's per-pixel Gaussian-mixture subtractor (`createBackgroundSubtractorMOG2`), which copes better with flicker but splits long scenes into more events.
- **Fast pipeline:** frames are decoded in a reader thread while the detector works (about 1.7× the end-to-end frame rate on the pedestrian clip), and detection can run on a downscaled copy (`--proc-width`, the app uses 640 px) with boxes drawn on the full frame.
- **Smooth display:** the app runs detection in a worker thread and plays the annotated frames at a steady 30 fps in one placeholder (640 px JPEGs sent inline), instead of a still every 30 frames. The static replay plays an H.264 video of every annotated frame.
- **Event log CSV** with start, end, duration, frame count and peak moving area for each motion event. An optional **per-frame timeline CSV** and **annotated MP4** are also available.
- **Video files and webcams.** Webcam handling is robust: it skips warm-up frames before taking the background, retries dropped reads, reopens the camera once (with a DirectShow fallback on Windows), and copes with resolution changes and gray or BGRA frames.
- **Streamlit console** with:
  - Headline metrics: speed vs real time, fps, detector p50/p95, % of time in motion.
  - A motion timeline with event bands.
  - Accuracy against ground truth on the synthetic clip.
  - A frame inspector that shows every pipeline stage.
  - Event and CSV downloads, a background-model comparison, and a performance view.
- **Live camera mode** (sidebar: Mode → Live camera), same detector and overlay as the recorded demo, with live metrics, a moving-area sparkline, the event log and CSV downloads:
  - **Camera on this computer:** cameras are probed by index (0–3) with `cv2.VideoCapture` and listed with their resolution; pick one and press Start.
  - **Browser camera:** the viewer's own camera (getUserMedia). Each frame goes to the Python backend as a JPEG and comes back annotated, one frame in flight at a time. This is the live mode of the hosted app, whose server has no camera.
  - **Replay fallback:** when no camera is found, the pedestrian sample is replayed in real time as a live feed.

![Frame inspector](docs/screenshots/ui_nightwatch_inspector.jpg)

## Quick start

Requires Python 3.11.

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r cv_project\requirements.txt
```

### Demo app

```powershell
venv\Scripts\python -m streamlit run app.py
```

Start it from the project folder so the theme in `.streamlit/config.toml` is used. Pick the pedestrian sample (downloaded automatically from OpenCV's public samples), the synthetic ground-truth clip, or upload your own video. Switch **Mode** to **Live camera** for the webcam demo. The browser camera needs `localhost` or https, which both the local app and Render provide.

### Command line

```powershell
# webcam with OpenCV windows (press q to stop)
venv\Scripts\python cv_project\motion_detection.py

# video file, headless, with every output
# (vtest.avi is fetched into sample_data\ the first time the demo app uses the pedestrian sample)
venv\Scripts\python cv_project\motion_detection.py --source sample_data\vtest.avi --no-display --min-area 1500 --bg running --csv output\events.csv --timeline output\timeline.csv --out output\annotated.mp4
```

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Webcam index or video file path |
| `--min-area` | `10000` | Smallest contour area (px) that counts as motion |
| `--threshold` | `30` | Pixel difference threshold |
| `--bg` | `first` | Background model: `first`, `running` or `mog2` |
| `--proc-width` | `0` | Detect on frames downscaled to this width (0 = full size) |
| `--csv` | `Time_of_movements.csv` | Motion events CSV |
| `--timeline` | | Optional per-frame CSV |
| `--out` | | Optional annotated video (.mp4) |
| `--no-display` | | Do not open OpenCV windows |
| `--max-frames` | `0` | Stop after N frames (0 = all) |

## Project layout

| Path | Purpose |
|---|---|
| `cv_project/motion_detection.py` | `detect_motion()` plus the CLI |
| `cv_project/motion_detection_legacy.py` | The original 90-line webcam script, unchanged |
| `cv_project/make_sample_video.py` | Builds a synthetic clip with motion in frames 60–119 and 150–209 |
| `app.py` | Streamlit console (theme notes in `THEME.md`) |
| `live.py` | Live camera page: local camera, browser camera, real-time replay |
| `browser_camera/` | Streamlit component (plain HTML/JS, no build step) that streams browser camera frames to the backend |
| `tests/` | Detector tests (synthetic ground truth, fake camera) and a headless UI test |

## Results

- **Synthetic clip:** both events were found at exactly frames 60–120 and 150–210. Frame-level precision and recall are 100%, with 0 frames of boundary error.
- **Live, laptop webcam (640×480):** about 27 fps with the detector at 1.2 ms per frame. Browser camera through the local server: about 9 fps round trip at 40–60 ms per frame including JPEG upload and download.
- **Pedestrian video** (OpenCV `vtest.avi`, 795 frames, 79.5 s): processed in about 6 s, roughly 13× real time at about 130 fps, with the detector taking 1.6 ms per frame. The `running` background cut empty ghost boxes from 5.7 to 3.7 regions per frame.

## Tests

```powershell
venv\Scripts\python tests\test_motion.py
venv\Scripts\python tests\test_app.py
venv\Scripts\python tests\test_live.py
```

6 detector tests, 2 UI tests and 4 live-mode tests. The webcam tests use a scripted fake camera, so no hardware is needed. The live tests feed the synthetic clip through the browser-camera path frame by frame (events match the ground truth exactly), check the no-camera fallback, replay the sample in real time, and run 10 s on camera 0 when one exists (skipped otherwise).

## Tech

Python 3.11 · OpenCV 4.12 · NumPy · pandas · Streamlit 1.50

## Deployment

- **Live app on Render:** `render.yaml` is a Blueprint for one free web service (`motion-detection-demo`). It installs from requirements-render.txt (the headless OpenCV build) and starts Streamlit on Render's port. No secrets are needed.
- **Static replay on Cloudflare Pages:** `docs/` is a self-contained replay of a recorded run with real outputs, and `wrangler.toml` points Pages at it.

## License

MIT, see [LICENSE](LICENSE).
