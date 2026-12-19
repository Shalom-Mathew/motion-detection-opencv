# Theme "Nightwatch" (motion detection demo)

Dark surveillance console, amber accent, slate-blue as the secondary (data) colour.

| Token | Value | Use |
|---|---|---|
| bg | `#0B0F14` | page background |
| surface | `#141B24` | metric tiles, header, inputs |
| border | `#243040` | tile and widget borders |
| text | `#D7E0EA` | body text (contrast 14:1 on bg) |
| muted | `#7D8B99` | captions |
| accent | `#FFB020` | primary buttons (dark text for contrast), motion boxes, event bands, metric values (10:1 on bg) |
| data | `#7FA7C9` | moving-area chart, "first" background series |
| alert | `#FF6B4A` | the "REC" dot only |
| radius | 4 px | |
| type | system sans-serif body, monospace headings and metric values | |

Frame overlay: amber box with dark edge for each moving object; amber banner = MOTION, slate banner = still (text says so too).
Tokens live in `.streamlit/config.toml`; header, REC dot and tiles are small CSS in `app.py` (`apply_theme`).
