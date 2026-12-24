# Squash AI Tracker — Engineering Guidelines (GEMINI.md)

## Repository Layout
- Repo root: `Desktop/` (contains `packages.txt`, `GEMINI.md`, and `.github/workflows/`).
- Application codebase (ALL V1, V2, and V3 modules MUST live inside this single folder): `Coding_Squash_YOLO_V1.2/`.
  - `app.py` — Streamlit Cloud frontend (Python 3.14).
  - `api.py` — FastAPI backend deployed on Modal (`vlay6`).
  - `modal_deploy.py` — Modal container image, GPU `serve()` ASGI app, and `keep_supabase_alive` cron.
  - `main.py` — Multithreaded video ingestion (`AsyncVideoReader`), YOLO Pose tracking, debug video & CSV export.
  - `mapping.py` — Unified `cv2.findHomography(..., method=0)` solver (`SquashCourtMapper`) and 7-zone heatmap renderer (`CourtHeatmapVisualizer`).
  - `auto_calibrate.py` — Automatic 5-pt (full court) and 7-pt (back-wall cut-off) landmark detector across wood (red lines) and glass (yellow/white lines) courts.
  - `tracking.py` / `kinematics.py` — Player tracking and movement kinematics.
  - `tests/test_smoke.py` — Fast CPU smoke tests.

## Non-Negotiable Architecture Rules
1. **Single Base Folder & Multi-Mode Checkboxes:** Do NOT fork V2.0 (Ball & Impact Tracking) or V3.0 (Training Mode / Tactical Biomechanics / Between-Set Live Coaching) into separate folders. Keep one unified codebase in `Coding_Squash_YOLO_V1.2/` driven by UI checkboxes on a single video upload/Drive link.
2. **Streamlit Cloud Safety (`app.py`):** NEVER put a top-level `import cv2` in `app.py`. Streamlit Cloud runs Python 3.14 where top-level OpenCV imports can crash on missing system `.so` libraries. Keep `render_wireframe_preview` in pure NumPy + Pillow, and keep `import cv2` lazy-loaded inside the small local upload tab only.
3. **OpenCV 5.0 Compatibility:** Always reshape `cv2.HoughLinesP()` outputs using `np.asarray(raw_lines).reshape(-1, 4)` (never index `raw_lines[:, 0, :]`).
4. **Homography & Court Grid:** Standard court grid is `640 x 975` px (`1 px = 1 cm`; short line `y = 549`, service box back `y = 709`). Always use `cv2.findHomography(..., method=0)` and filter out-of-bounds projections (`is_valid_map_point`) instead of clipping them onto the bottom border.
5. **Secrets Hygiene:** NEVER hardcode database passwords, API keys, or OAuth tokens in code. Always read `DATABASE_URL` from `os.environ["DATABASE_URL"]` (provided via the `supabase-db` Modal secret).
6. **Video Ingestion:** Keep Google Drive link ingestion (`/drive-preview/` FFmpeg frame 0 + `/tmp/squash_cache` streaming) alongside the `<150 MB` local upload tab.

## Mandatory Verification Before Opening a PR
Always run from `Coding_Squash_YOLO_V1.2/`:
```bash
python -m py_compile auto_calibrate.py main.py mapping.py api.py app.py
pytest tests/test_smoke.py -v