# Motion Detection (OpenCV)

Watches a webcam or video file, boxes anything that moves, and logs every motion event (start, end, duration, frames, peak area) to CSV. Optionally it also writes a per-frame timeline and an annotated video. It comes with a "Nightwatch" Streamlit console for exploring a run frame by frame.

**Live app:** RENDER_URL · **Recorded replay (no server):** https://motion-detection-demo.pages.dev

![Overview](docs/screenshots/ui_nightwatch_overview.jpg)

## Features

- **Classic frame-differencing pipeline:** grayscale, Gaussian blur, absolute difference against a background, threshold, dilate, then contours above a minimum area.
- **Two background models:** `first` keeps the first frame (the original behavior). `running` uses a running average, which removes the "ghost" boxes left by objects that were in the first frame and later moved.
- **Event log CSV** with start, end, duration, frame count and peak moving area for each motion event. An optional **per-frame timeline CSV** and **annotated MP4** are also available.
- **Video files and webcams.** Webcam handling is robust: it skips warm-up frames before taking the background, retries dropped reads, reopens the camera once (with a DirectShow fallback on Windows), and copes with resolution changes and gray or BGRA frames.
- **Streamlit console** with:
  - Headline metrics: speed vs real time, fps, detector p50/p95, % of time in motion.
  - A motion timeline with event bands.
  - Accuracy against ground truth on the synthetic clip.
  - A frame inspector that shows every pipeline stage.
  - Event and CSV downloads, a background-model comparison, and a performance view.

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

Start it from the project folder so the theme in `.streamlit/config.toml` is used. Pick the pedestrian sample (downloaded automatically from OpenCV's public samples), the synthetic ground-truth clip, or upload your own video.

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
| `--bg` | `first` | Background model: `first` or `running` |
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
| `tests/` | Detector tests (synthetic ground truth, fake camera) and a headless UI test |

## Results

- **Synthetic clip:** both events were found at exactly frames 60–120 and 150–210. Frame-level precision and recall are 100%, with 0 frames of boundary error.
- **Pedestrian video** (OpenCV `vtest.avi`, 795 frames, 79.5 s): processed in about 6 s, roughly 13× real time at about 130 fps, with the detector taking 1.6 ms per frame. The `running` background cut empty ghost boxes from 5.7 to 3.7 regions per frame.

## Tests

```powershell
venv\Scripts\python tests\test_motion.py
venv\Scripts\python tests\test_app.py
```

6 detector tests and 2 UI tests. The webcam tests use a scripted fake camera, so no hardware is needed.

## Tech

Python 3.11 · OpenCV 4.12 · NumPy · pandas · Streamlit 1.50

## Deployment

- **Live app on Render:** `render.yaml` is a Blueprint for one free web service (`motion-detection-demo`). It installs from requirements-render.txt (the headless OpenCV build) and starts Streamlit on Render's port. No secrets are needed.
- **Static replay on Cloudflare Pages:** `docs/` is a self-contained replay of a recorded run with real outputs, and `wrangler.toml` points Pages at it.

## License

MIT, see [LICENSE](LICENSE).
