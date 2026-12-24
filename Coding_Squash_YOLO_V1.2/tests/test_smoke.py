import ast
import py_compile
import sys
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from auto_calibrate import auto_detect_court_7pt
from main import compute_frame_stride
from mapping import CALIBRATION_PRESETS, SquashCourtMapper


def test_core_files_compile():
    """Every core module must compile with zero syntax or indentation errors."""
    for fname in ["app.py", "api.py", "main.py", "mapping.py", "auto_calibrate.py"]:
        path = APP_DIR / fname
        assert path.exists(), f"Missing core file: {fname}"
        py_compile.compile(str(path), doraise=True)


def test_app_has_no_top_level_cv2_import():
    """Guard against Streamlit Cloud Python 3.14 top-level cv2 ImportError crashes."""
    tree = ast.parse((APP_DIR / "app.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            assert "cv2" not in names, "Top-level 'import cv2' found in app.py!"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "cv2", "Top-level 'from cv2 import ...' found in app.py!"


def test_api_has_no_hardcoded_db_password():
    """Ensure api.py reads DATABASE_URL from env and never leaks hardcoded credentials."""
    src = (APP_DIR / "api.py").read_text(encoding="utf-8")
    assert "raw_password" not in src, "Hardcoded raw_password still present in api.py"
    assert 'os.environ["DATABASE_URL"]' in src or "os.environ.get(" in src


def test_homography_presets_and_oob_filtering():
    """Verify both 5-pt and 7-pt presets solve cleanly and reject bottom-border OOB outliers."""
    for preset_key in ("full_court_5pt", "back_cutoff_7pt"):
        dst_pts = CALIBRATION_PRESETS[preset_key]
        # Simple affine-scaled synthetic camera points (should yield ~0.0 cm fit error)
        src_pts = [[pt[0] * 0.5 + 100.0, pt[1] * 0.25 + 40.0] for pt in dst_pts]
        mapper = SquashCourtMapper(src_pts, dst_points=dst_pts)

        assert mapper.reprojection_error_cm < 1.0
        assert mapper.get_zone_name(320, 549) == "T"
        assert mapper.is_valid_map_point(320.0, 549.0) is True
        assert mapper.is_valid_map_point(320.0, 1050.0, margin=35.0) is False


def test_auto_calibrate_handles_invalid_and_blank_frames_without_crashing():
    """Verify auto_detect_court_7pt fails gracefully and stays OpenCV 5.0 shape-safe."""
    res_bad = auto_detect_court_7pt(b"not-a-valid-jpeg")
    assert res_bad["detected"] is False

    # Draw thin red lines on a 640x360 canvas to exercise HoughLinesP reshape path
    canvas = np.full((360, 640, 3), 210, dtype=np.uint8)
    cv2.line(canvas, (150, 200), (490, 200), (0, 0, 220), 2)
    cv2.line(canvas, (320, 200), (320, 340), (0, 0, 220), 2)
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    res_partial = auto_detect_court_7pt(buf.tobytes())
    assert isinstance(res_partial, dict) and "detected" in res_partial


def test_compute_frame_stride():
    """Verify compute_frame_stride dynamically scales frame ingestion across modes and FPS."""
    # Heatmap-only modes (target ~30 fps)
    assert compute_frame_stride(30.0, ["player_heatmap"]) == 1
    assert compute_frame_stride(60.0, ["player_heatmap"]) == 2
    assert compute_frame_stride(120.0, ["player_heatmap"]) == 4

    # Between-set live coaching mode only (target ~30 fps)
    assert compute_frame_stride(30.0, ["between_set_coaching"]) == 1
    assert compute_frame_stride(60.0, ["between_set_coaching"]) == 2
    assert compute_frame_stride(120.0, ["between_set_coaching"]) == 4

    # Ball tracking modes (target up to 60 fps)
    assert compute_frame_stride(30.0, ["ball_tracking"]) == 1
    assert compute_frame_stride(60.0, ["ball_tracking"]) == 1
    assert compute_frame_stride(120.0, ["ball_tracking"]) == 2

    # Training mode (target up to 60 fps)
    assert compute_frame_stride(30.0, ["training_mode"]) == 1
    assert compute_frame_stride(60.0, ["training_mode"]) == 1
    assert compute_frame_stride(120.0, ["training_mode"]) == 2

    # Mixed mode: Ball tracking takes precedence to preserve 60 fps fidelity
    assert compute_frame_stride(30.0, ["player_heatmap", "ball_tracking"]) == 1
    assert compute_frame_stride(60.0, ["player_heatmap", "ball_tracking"]) == 1
    assert compute_frame_stride(120.0, ["player_heatmap", "ball_tracking"]) == 2

    # JSON string input format
    assert compute_frame_stride(60.0, '["player_heatmap"]') == 2
    assert compute_frame_stride(60.0, '["ball_tracking"]') == 1