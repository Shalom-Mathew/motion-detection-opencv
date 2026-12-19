# OpenCV motion detection

Frame-differencing motion detector (grayscale → blur → absdiff vs background → threshold → dilate → contours ≥ min area).
Logs each motion event (start, end, duration, frames, peak area) to CSV; optional per-frame timeline CSV and annotated video.

```powershell
# demo UI (run from this folder so the Nightwatch theme in .streamlit/config.toml is used)
venv\Scripts\python.exe -m streamlit run app.py
# webcam with OpenCV windows (press q to stop), like the original
venv\Scripts\python.exe cv_project\motion_detection.py
# video file, headless
venv\Scripts\python.exe cv_project\motion_detection.py --source sample_data\vtest.avi --no-display --min-area 1500 --bg running --csv output\events.csv --timeline output\timeline.csv --out output\annotated.mp4
# tests (synthetic clip with known ground truth)
venv\Scripts\python.exe tests\test_motion.py
```

- `app.py`: Streamlit demo (timeline, frame inspector with pipeline stages, events + CSV, background-model comparison, performance)
- `tests/test_app.py`: headless UI test
- `cv_project/motion_detection.py`: `detect_motion()` + CLI
- `cv_project/motion_detection_legacy.py`: the original 90-line script, unchanged
- `cv_project/make_sample_video.py`: synthetic clip, motion in frames 60–119 and 150–209
- `sample_data/vtest.avi`: OpenCV's public pedestrian sample video
- `documentation/`: report and presentation
