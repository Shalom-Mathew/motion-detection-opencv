# Motion Detection (OpenCV)

Watches a video file or a camera, boxes everything that moves, and logs every motion event (start, end, duration, frames, peak area) to CSV. It also writes an optional per-frame timeline and an annotated video. It comes as a Python library, a command-line tool and a Streamlit console ("Nightwatch" theme).

**Live app:** RENDER_URL · **Recorded replay (no server):** https://motion-detection-demo.pages.dev

![Overview](docs/screenshots/ui_nightwatch_overview.jpg)

## Features

- **Pipeline per frame:** grayscale, Gaussian blur, compare with a background model, threshold, dilate, external contours. Every contour of at least the minimum area is a moving object.
- **Three background models:**
  - `first`: every frame is compared with frame 0.
  - `running`: a slowly updating average. Objects that were in frame 0 and then moved leave no "ghost" boxes, and lighting drift is absorbed.
  - `mog2`: OpenCV's per-pixel Gaussian mixture (`createBackgroundSubtractorMOG2`).
- **Efficient on small servers:**
  - Frames are decoded in a reader thread (bounded queue, no frame dropped) while the detector works.
  - `MOTION_CV_THREADS=1` runs OpenCV on one thread. It uses about a quarter of the CPU time per frame, which matters on a host with a CPU quota. The Render config sets it.
  - Processing width `auto` detects on a 640 px copy of frames wider than 1280 px. Boxes are drawn on the full frame and areas stay in full-frame px².
  - Frames nobody looks at are not annotated.
- **Outputs:** an events CSV, an optional per-frame timeline CSV and an optional annotated MP4.
- **Video files and cameras.** Camera handling skips warm-up frames before taking the background, retries dropped reads, reopens the camera once (with a DirectShow fallback on Windows), and copes with resolution changes and gray or BGRA frames.
- **Streamlit console:**
  - A smooth preview while it processes. Detection runs in a worker thread, and the page plays the annotated frames in order at a steady 30 fps (640 px JPEGs, sent inline into one placeholder).
  - Headline metrics: video length, processing time and speed vs real time, throughput, detector p50/p95, events, % of time in motion.
  - A motion timeline with event bands, plus accuracy against ground truth on the synthetic clip.
  - A frame inspector with every pipeline stage. It keeps at most 900 frames (about 50 MB); longer videos keep every 2nd or 4th frame, and so on.
  - Event and timeline CSV downloads, a comparison of the three background models, and a performance view.
- **Live camera mode** (sidebar: Mode → Live camera). It uses the same detector and overlay, with live metrics, a moving-area sparkline, the event log and CSV downloads:
  - **Camera on this computer:** indices 0–3 are probed and listed with their resolution.
  - **Browser camera:** the viewer's own camera (getUserMedia). Each frame goes to the Python backend as a JPEG and comes back annotated, one frame in flight at a time. This is the live mode of the hosted app, whose server has no camera.
  - **Replay:** the pedestrian sample played in real time, used when no camera is found.
- **Static replay page** (`docs/`) of a recorded run:
  - Plays an H.264 video of every annotated frame.
  - The readout, stage images and timeline cursor follow the frame on screen.
  - Seeking and event clicks land on the exact frame.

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

Start it from the project folder so the theme in `.streamlit/config.toml` is used. Pick one of these, then press **Detect motion**:
- The pedestrian sample, downloaded automatically from OpenCV's public samples.
- The synthetic ground-truth clip.
- Your own video.

Switch **Mode** to **Live camera** for the camera demo. The browser camera needs `localhost` or https; both the local app and Render provide one.

| Sidebar setting | Default | Meaning |
|---|---|---|
| Minimum object area | 1500 px² (pedestrians), 5000 px² (synthetic) | Smaller contours are ignored |
| Pixel difference threshold | 30 | How much a pixel must change (0–255) |
| Background model | `running` | `first`, `running` or `mog2` |
| Processing width | auto | auto (640 px above 1280 px), full size, 640 px or 384 px |
| Limit to first N seconds | 0 | 0 = whole video |

### Command line

```powershell
# camera with OpenCV windows (press q to stop)
venv\Scripts\python cv_project\motion_detection.py

# video file, headless, with every output
venv\Scripts\python cv_project\motion_detection.py --source sample_data\vtest.avi --no-display --min-area 1500 --bg running --csv output\events.csv --timeline output\timeline.csv --out output\annotated.mp4
```

`vtest.avi` is fetched into `sample_data\` the first time the demo app uses the pedestrian sample.

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera index or video file path |
| `--min-area` | `10000` | Smallest contour area (px²) that counts as motion |
| `--threshold` | `30` | Pixel difference threshold |
| `--bg` | `first` | Background model: `first`, `running` or `mog2` |
| `--proc-width` | `0` | Detect on frames downscaled to this width (0 = full size, -1 = auto) |
| `--csv` | `Time_of_movements.csv` | Motion events CSV |
| `--timeline` | | Optional per-frame CSV |
| `--out` | | Optional annotated video (.mp4) |
| `--no-display` | | Do not open OpenCV windows |
| `--max-frames` | `0` | Stop after N frames (0 = all) |

Environment variable: `MOTION_CV_THREADS=N` sets the number of OpenCV threads. Unset means OpenCV's default, which is every core.

### Library

```python
from motion_detection import MotionDetector, detect_motion

res = detect_motion("video.mp4", min_area=1500, bg="running")   # MotionResult: events, timeline, fps, frames, meta
det = MotionDetector(min_area=1500, bg="mog2")                   # per-frame use: det.process(frame) -> (annotated, row, stages)
```

## Project layout

| Path | Purpose |
|---|---|
| `cv_project/motion_detection.py` | `MotionDetector`, `detect_motion()`, `set_threads()` and the CLI |
| `cv_project/make_sample_video.py` | Builds a synthetic clip with motion in frames 60–119 and 150–209 |
| `app.py` | Streamlit console (theme tokens in `.streamlit/config.toml`, documented in `THEME.md`) |
| `live.py` | Live camera page: local camera, browser camera, real-time replay |
| `smooth_view.py` | Paced frame display and the capped frame store used by the app |
| `browser_camera/` | Streamlit component (plain HTML/JS, no build step) that streams browser camera frames to the backend |
| `docs/` | Static replay page: `index.html`, `app.js`, `data.js` (recorded numbers), `assets/` (two H.264 clips, stage images) |
| `tools/record_demo.py` | Records `docs/` from a real run. `--videos-only` re-encodes just the clips. Needs `ffmpeg` (libx264) on PATH |
| `tests/` | Detector tests, live-mode tests and headless UI tests |

## Measured results

All measured on a Windows laptop with a 12-thread CPU and no GPU (Python 3.11, OpenCV 4.12). Pedestrian clip: OpenCV `vtest.avi`, 795 frames at 768×576, 10 fps, 79.5 s.

| What | Result |
|---|---|
| Accuracy, synthetic clip | both events at exactly frames 60–120 and 150–210; frame precision and recall 100% (all three background models) |
| Throughput, pedestrian clip, CLI | 710 fps end to end (about 89× real time); detector 1.1 ms per frame (median) |
| CPU per frame, pedestrian clip | 12.3 ms with OpenCV's default threads, 2.95 ms with `MOTION_CV_THREADS=1` (539 fps). That is about 34 fps on a 0.1-CPU host |
| Large frames (1920×1440), one thread | 11.6 ms CPU per frame at full size, 3.2 ms with processing width auto |
| Background models, pedestrian clip | mean boxes per frame: `first` 5.73 (ghosts), `running` 3.71, `mog2` 4.25; `mog2` costs 3.3 ms per frame |
| App preview while processing | steady 30 fps in the browser (33 ms between frames, median) |
| App memory for the frame inspector | 46 MB on the pedestrian clip; at most about 50 MB for any length (900 frames) |
| Live, laptop camera 640×480 | about 27 fps |
| Browser camera through the local server | about 9 fps round trip |
| Replay page | every frame shown at the source rate (10 fps on the pedestrian clip); 2.5 MB of assets |

## Tests

```powershell
venv\Scripts\python tests\test_motion.py
venv\Scripts\python tests\test_live.py
venv\Scripts\python tests\test_app.py
```

17 tests:
- **10 detector tests:** synthetic ground truth, events closed at end of stream, `running` and `mog2`, downscaling and auto width, reader thread vs inline reading, thread setting, early stop releasing the file, CLI outputs, and a scripted fake camera with warm-up, dropouts and a reopen, plus size changes and gray frames.
- **4 live-mode tests:**
  - The browser-camera path, fed the synthetic clip frame by frame, matches the ground truth exactly.
  - The no-camera fallback works.
  - The real-time replay works.
  - 10 s on camera 0, when one exists.
- **3 UI tests:** both sample flows, including the three-model comparison, and the capped frame store.

## Tech

Python 3.11 · OpenCV 4.12 · NumPy · pandas · Streamlit 1.50 · plain HTML/JS for the replay page

## Deployment

- **Live app on Render:** `render.yaml` is a Blueprint for one free web service (`motion-detection-demo`). It installs `requirements-render.txt` (headless OpenCV), sets `MOTION_CV_THREADS=1` and starts Streamlit on Render's port. No secrets are needed. The app also switches to one OpenCV thread by itself when it sees Render's `RENDER` variable.
- **Static replay on Cloudflare Pages:** `docs/` is self-contained, and `wrangler.toml` points Pages at it. Deploy with `npx wrangler@4 pages deploy docs --project-name motion-detection-demo --branch main`. The page downloads each clip whole and plays it from memory, so seeking works even where the host ignores HTTP range requests.

## License

MIT, see [LICENSE](LICENSE).
