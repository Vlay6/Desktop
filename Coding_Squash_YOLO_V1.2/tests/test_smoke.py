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
from mapping import (
    CALIBRATION_PRESETS,
    FRONT_WALL_DST_POINTS,
    FRONT_WALL_OUT_LINE_CM,
    FRONT_WALL_SERVICE_LINE_CM,
    FRONT_WALL_TIN_HEIGHT_CM,
    FRONT_WALL_WIDTH_CM,
    FrontWallMapper,
    SquashCourtMapper,
    SquashFrontWallMapper,
)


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


def test_front_wall_homography_and_dimensions():
    """Verify front wall homography solver (640 cm wide x 457 cm out-line, 48 cm tin height)."""
    assert FRONT_WALL_WIDTH_CM == 640.0
    assert FRONT_WALL_OUT_LINE_CM == 457.0
    assert FRONT_WALL_TIN_HEIGHT_CM == 48.0
    assert FRONT_WALL_SERVICE_LINE_CM == 178.0
    assert FrontWallMapper is SquashFrontWallMapper

    # Destination quad: [BL, BR, TR, TL]
    dst_pts = np.array([
        [0.0, 0.0],
        [640.0, 0.0],
        [640.0, 457.0],
        [0.0, 457.0],
    ], dtype=np.float32)

    # Synthetic perspective-projected camera points
    src_pts = [[pt[0] * 0.4 + 100.0, pt[1] * 0.2 + 50.0] for pt in dst_pts]
    mapper = SquashFrontWallMapper(src_pts)

    assert mapper.reprojection_error_cm < 1.0
    assert mapper.width_cm == 640.0
    assert mapper.height_cm == 457.0
    assert mapper.tin_height_cm == 48.0

    # Test point transformation
    tx, ty = mapper.transform_point(src_pts[0][0], src_pts[0][1])
    assert abs(tx - 0.0) < 0.5 and abs(ty - 0.0) < 0.5
    tx_tr, ty_tr = mapper.transform_point(src_pts[2][0], src_pts[2][1])
    assert abs(tx_tr - 640.0) < 0.5 and abs(ty_tr - 457.0) < 0.5

    # Test tin, in-play, and out checks
    assert mapper.is_in_tin(320.0, 24.0) is True
    assert mapper.is_in_tin(320.0, 100.0) is False
    assert mapper.is_in_play(320.0, 100.0) is True
    assert mapper.is_in_play(320.0, 24.0) is False
    assert mapper.is_in_play(320.0, 460.0) is False
    assert mapper.is_in_play(-10.0, 200.0) is False
    assert mapper.is_in_play(650.0, 200.0) is False
    assert mapper.is_out(320.0, 24.0) is True  # Tin is out of play
    assert mapper.is_out(320.0, 460.0) is True  # Out-line exceeded
    assert mapper.is_out(320.0, 200.0) is False
    assert mapper.is_valid_wall_point(320.0, 200.0) is True
    assert mapper.is_valid_wall_point(800.0, 200.0) is False

    # Test projection drawing onto frame
    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    mapper.draw_on_video(dummy_frame)


def test_squash_court_mapper_2pin_front_wall_integration():
    """Verify 2 top-front-wall pins combine with floor corners to solve front-wall homography."""
    # 5-pt court floor corners: FL, FR, BR, BL, T
    floor_dst = CALIBRATION_PRESETS["full_court_5pt"]
    floor_corners = [[pt[0] * 0.5 + 100.0, pt[1] * 0.25 + 40.0] for pt in floor_dst]

    # 2 top-front-wall pins: Top-Left, Top-Right out-line corners
    top_pins = [
        [100.0, 10.0],
        [420.0, 10.0],
    ]

    mapper = SquashCourtMapper(floor_corners, front_wall_corners=top_pins)
    assert mapper.has_front_wall is True
    assert mapper.front_wall_H is not None
    assert mapper.front_wall_mapper is not None
    assert mapper.front_wall_reprojection_error_cm < 1.0

    # Top-Left pin should project to (0, 457)
    tl_x, tl_y = mapper.transform_point_front_wall(top_pins[0][0], top_pins[0][1])
    assert abs(tl_x - 0.0) < 1.0 and abs(tl_y - 457.0) < 1.0

    # Top-Right pin should project to (640, 457)
    tr_x, tr_y = mapper.transform_point_front_wall(top_pins[1][0], top_pins[1][1])
    assert abs(tr_x - 640.0) < 1.0 and abs(tr_y - 457.0) < 1.0

    # Bottom floor seams (points 0 and 1) should project to (0, 0) and (640, 0)
    bl_x, bl_y = mapper.transform_point_front_wall(floor_corners[0][0], floor_corners[0][1])
    br_x, br_y = mapper.transform_point_front_wall(floor_corners[1][0], floor_corners[1][1])
    assert abs(bl_x - 0.0) < 1.0 and abs(bl_y - 0.0) < 1.0
    assert abs(br_x - 640.0) < 1.0 and abs(br_y - 0.0) < 1.0

    # Verify draw_zones_on_video includes front wall wireframe
    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    mapper.draw_zones_on_video(dummy_frame)

    # Plain mapper without front-wall pins
    plain_mapper = SquashCourtMapper(floor_corners)
    assert plain_mapper.has_front_wall is False
    assert plain_mapper.front_wall_H is None
    try:
        plain_mapper.transform_point_front_wall(100, 100)
        assert False, "Should raise RuntimeError when front wall is not calibrated"
    except RuntimeError:
        pass


def test_api_and_main_accept_front_wall_corners():
    """Verify api.py request models and main.py accept and propagate front_wall_corners."""
    api_src = (APP_DIR / "api.py").read_text(encoding="utf-8")
    api_tree = ast.parse(api_src)

    found_drive_model_fw = False
    found_process_video_fw = False
    found_process_drive_bg_fw = False

    for node in api_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DriveProcessRequest":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and getattr(item.target, "id", "") == "front_wall_corners":
                    found_drive_model_fw = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "process_video":
                for arg in node.args.args:
                    if arg.arg == "front_wall_corners":
                        found_process_video_fw = True
            elif node.name == "process_drive_background":
                for arg in node.args.args:
                    if arg.arg == "front_wall_corners":
                        found_process_drive_bg_fw = True

    assert found_drive_model_fw, "DriveProcessRequest must have front_wall_corners field"
    assert found_process_video_fw, "process_video endpoint must accept front_wall_corners"
    assert found_process_drive_bg_fw, "process_drive_background must accept front_wall_corners"

    main_src = (APP_DIR / "main.py").read_text(encoding="utf-8")
    main_tree = ast.parse(main_src)
    found_main_fw_arg = False
    for node in main_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            for arg in node.args.args:
                if arg.arg == "front_wall_corners":
                    found_main_fw_arg = True

    assert found_main_fw_arg, "main() function must accept front_wall_corners"


def test_app_wireframe_preview_numpy_front_wall():
    """Verify render_wireframe_preview supports front-wall pins with pure NumPy + PIL."""
    app_src = (APP_DIR / "app.py").read_text(encoding="utf-8")
    assert "Ball & Court Impact Tracking" in app_src
    assert "Training Mode" in app_src
    assert "front_wall_pins" in app_src

    # Execute isolated wireframe preview function using NumPy and PIL
    app_tree = ast.parse(app_src)
    extracted = []
    for node in app_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_solve_homography_numpy",
            "_project_pts_numpy",
            "render_wireframe_preview",
        ):
            extracted.append(ast.unparse(node))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("FRONT_WALL_"):
                    extracted.append(ast.unparse(node))

    from PIL import Image

    ns = {"np": np, "Image": Image, "ImageDraw": __import__("PIL.ImageDraw", fromlist=["ImageDraw"])}
    exec("\n".join(extracted), ns)

    render_fn = ns["render_wireframe_preview"]
    img = Image.new("RGB", (640, 360), (40, 40, 40))
    floor_src = [[100.0, 100.0], [540.0, 100.0], [580.0, 300.0], [60.0, 300.0], [320.0, 200.0]]
    floor_dst = CALIBRATION_PRESETS["full_court_5pt"]
    fw_pins = [[120.0, 30.0], [520.0, 30.0]]

    canvas, err, fw_err = render_fn(img, floor_src, floor_dst, front_wall_src_pts=fw_pins, return_fw_err=True)
    assert canvas is not None
    assert err is not None and err >= 0.0
    assert fw_err is not None and fw_err >= 0.0