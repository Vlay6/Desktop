import base64
import io
import json
import os
import tempfile
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

API_URL = "https://vlay6--squash-ai-backend-serve.us-east.modal.run"

CALIBRATION_PRESETS = {
    "full_court_5pt": {
        "labels": [
            "1. Front-Left Corner (floor seam below tin)",
            "2. Front-Right Corner (floor seam below tin)",
            "3. Back-Right Corner (true back-wall floor corner)",
            "4. Back-Left Corner (true back-wall floor corner)",
            "5. The T (Short Line × Half-Court intersection)",
        ],
        "dst_points": [[0, 0], [640, 0], [640, 975], [0, 975], [320, 549]],
    },
    "back_cutoff_7pt": {
        "labels": [
            "1. Front-Left Corner (floor seam below tin)",
            "2. Front-Right Corner (floor seam below tin)",
            "3. Short-Line Right (where short line meets right wall)",
            "4. Short-Line Left (where short line meets left wall)",
            "5. The T (Short Line × Half-Court intersection)",
            "6. Service Box Back-Right (where back of right box meets right wall)",
            "7. Service Box Back-Left (where back of left box meets left wall)",
        ],
        "dst_points": [[0, 0], [640, 0], [640, 549], [0, 549], [320, 549], [640, 709], [0, 709]],
    },
    "back_cutoff_5pt": {
        "labels": [
            "1. Front-Left Corner (floor seam below tin)",
            "2. Front-Right Corner (floor seam below tin)",
            "3. Short-Line Right (where short line meets right wall)",
            "4. Short-Line Left (where short line meets left wall)",
            "5. The T (Short Line × Half-Court intersection)",
        ],
        "dst_points": [[0, 0], [640, 0], [640, 549], [0, 549], [320, 549]],
    },
}


def _solve_homography_numpy(src_pts: np.ndarray, dst_pts: np.ndarray):
    """Normalized DLT least-squares homography (matches cv2.findHomography method=0 without cv2)."""
    if len(src_pts) < 4:
        return None

    def _norm(pts):
        mean = pts.mean(axis=0)
        centered = pts - mean
        rms = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        scale = np.sqrt(2.0) / max(rms, 1e-8)
        T = np.array([
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        return (T @ pts_h.T).T[:, :2], T

    s_n, T_s = _norm(src_pts.astype(np.float64))
    d_n, T_d = _norm(dst_pts.astype(np.float64))

    A = []
    for (x, y), (u, v) in zip(s_n, d_n):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_d) @ H_norm @ T_s
    if abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def _project_pts_numpy(pts, M):
    arr = np.asarray(pts, dtype=np.float64)
    homog = (M @ np.hstack([arr, np.ones((arr.shape[0], 1), dtype=np.float64)]).T).T
    w = homog[:, 2:3]
    if np.any(np.abs(w) < 1e-8):
        return None
    out = homog[:, :2] / w
    if not np.all(np.isfinite(out)) or np.max(np.abs(out)) > 10000:
        return None
    return out


FRONT_WALL_WIDTH_CM = 640.0
FRONT_WALL_OUT_LINE_CM = 457.0
FRONT_WALL_TIN_HEIGHT_CM = 48.0
FRONT_WALL_SERVICE_LINE_CM = 178.0


def render_wireframe_preview(
    base_img_pil: Image.Image,
    src_pts: list,
    dst_pts: list,
    front_wall_src_pts: list = None,
    return_fw_err: bool = False,
):
    """Project virtual court lines and optional front-wall lines onto the 640x360 preview using NumPy + PIL."""
    src = np.array(src_pts, dtype=np.float64)
    dst = np.array(dst_pts, dtype=np.float64)
    H = _solve_homography_numpy(src, dst)
    if H is None:
        return (base_img_pil, None, None) if return_fw_err else (base_img_pil, None)

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return (base_img_pil, None, None) if return_fw_err else (base_img_pil, None)

    proj_dst = _project_pts_numpy(src, H)
    if proj_dst is None:
        return (base_img_pil, None, None) if return_fw_err else (base_img_pil, None)
    err_cm = float(np.linalg.norm(proj_dst - dst, axis=1).mean())

    canvas = base_img_pil.copy()
    draw = ImageDraw.Draw(canvas)

    def draw_seg(p1, p2, color_rgb, width=2):
        pts = _project_pts_numpy([p1, p2], H_inv)
        if pts is not None:
            draw.line(
                [(float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))],
                fill=color_rgb,
                width=width,
            )

    # Outer court boundaries (cyan)
    draw_seg((0, 0), (640, 0), (0, 255, 255), 2)
    draw_seg((640, 0), (640, 975), (0, 255, 255), 2)
    draw_seg((640, 975), (0, 975), (0, 255, 255), 2)
    draw_seg((0, 975), (0, 0), (0, 255, 255), 2)

    # Short line & half-court line (bright yellow)
    draw_seg((0, 549), (640, 549), (255, 255, 0), 2)
    draw_seg((320, 549), (320, 975), (255, 255, 0), 2)

    # Left & right service boxes (sky blue)
    draw_seg((0, 709), (160, 709), (0, 180, 255), 2)
    draw_seg((160, 549), (160, 709), (0, 180, 255), 2)
    draw_seg((480, 709), (640, 709), (0, 180, 255), 2)
    draw_seg((480, 549), (480, 709), (0, 180, 255), 2)

    # Placed floor pins (green dots + numbers)
    for i, pt in enumerate(src_pts):
        x, y = float(pt[0]), float(pt[1])
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="green", outline="white")
        draw.text((x + 6, y - 6), str(i + 1), fill="white")

    # Optional 2-Pin Front-Wall Projection (640 cm wide x 457 cm out-line, 48 cm tin)
    fw_err_cm = None
    if front_wall_src_pts is not None and len(front_wall_src_pts) == 2 and len(src_pts) >= 2:
        fw_src = np.array([src_pts[0], src_pts[1], front_wall_src_pts[1], front_wall_src_pts[0]], dtype=np.float64)
        fw_dst = np.array([
            [0.0, 0.0],
            [FRONT_WALL_WIDTH_CM, 0.0],
            [FRONT_WALL_WIDTH_CM, FRONT_WALL_OUT_LINE_CM],
            [0.0, FRONT_WALL_OUT_LINE_CM],
        ], dtype=np.float64)

        H_fw = _solve_homography_numpy(fw_src, fw_dst)
        if H_fw is not None:
            try:
                H_fw_inv = np.linalg.inv(H_fw)
                proj_fw = _project_pts_numpy(fw_src, H_fw)
                if proj_fw is not None:
                    fw_err_cm = float(np.linalg.norm(proj_fw - fw_dst, axis=1).mean())

                def draw_fw_seg(p1, p2, color_rgb, width=2):
                    pts = _project_pts_numpy([p1, p2], H_fw_inv)
                    if pts is not None:
                        draw.line(
                            [(float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))],
                            fill=color_rgb,
                            width=width,
                        )

                # Front wall out-line & side seams (magenta)
                draw_fw_seg((0, FRONT_WALL_OUT_LINE_CM), (FRONT_WALL_WIDTH_CM, FRONT_WALL_OUT_LINE_CM), (255, 0, 255), 2)
                draw_fw_seg((0, 0), (0, FRONT_WALL_OUT_LINE_CM), (255, 0, 255), 2)
                draw_fw_seg((FRONT_WALL_WIDTH_CM, 0), (FRONT_WALL_WIDTH_CM, FRONT_WALL_OUT_LINE_CM), (255, 0, 255), 2)

                # Tin line at 48 cm (bright red)
                draw_fw_seg((0, FRONT_WALL_TIN_HEIGHT_CM), (FRONT_WALL_WIDTH_CM, FRONT_WALL_TIN_HEIGHT_CM), (255, 60, 60), 2)

                # Service line at 178 cm (yellow)
                draw_fw_seg((0, FRONT_WALL_SERVICE_LINE_CM), (FRONT_WALL_WIDTH_CM, FRONT_WALL_SERVICE_LINE_CM), (255, 230, 0), 2)

                # Top front-wall pins (magenta dots with FW1 / FW2 labels)
                for i, pt in enumerate(front_wall_src_pts):
                    px, py = float(pt[0]), float(pt[1])
                    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(255, 0, 255), outline="white")
                    draw.text((px + 7, py - 7), f"FW{i + 1}", fill=(255, 200, 255))
            except np.linalg.LinAlgError:
                pass

    if return_fw_err:
        return canvas, err_cm, fw_err_cm
    return canvas, err_cm

st.set_page_config(page_title="Squash AI Tracker", layout="wide")
st.title("Squash AI Tracker Dashboard")

# --- INITIALIZE SESSION STATE ---
defaults = {
    "is_processing": False,
    "corners": [],
    "last_uploaded": None,
    "current_point": None,
    "last_click_value": None,
    "x_offset": 0,
    "y_offset": 0,
    "completed_drive_link": None,
    "player1_name": "Player 1",
    "player2_name": "Player 2",
    "initial_ids": set(),
    "source_mode": None,          # "drive" or "local"
    "video_name": None,
    "preview_image_bytes": None,  # Cached 640x360 JPEG for calibration
    "drive_url": "",
    "drive_video_id": None,
    "calibration_preset": "back_cutoff_7pt",
    "cal_mode_radio": "Option 2: Back Wall Cut Off (Short Line + T Mode)",
    "cal_include_sb": True,
    "auto_calibrated": False,
    "auto_cal_message": None,
    "calibration_confirmed": False,
    "editing_pin_index": None,
    "enable_ball_tracking": False,
    "enable_training_mode": False,
    "front_wall_pins": [],
    "editing_fw_pin_index": None,
    "calibrating_fw": False,
    "fw_current_point": None,
    "fw_last_click_value": None,
    "fw_x_offset": 0,
    "fw_y_offset": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_calibration_state():
    st.session_state.corners = []
    st.session_state.current_point = None
    st.session_state.last_click_value = None
    st.session_state.x_offset = 0
    st.session_state.y_offset = 0
    st.session_state.completed_drive_link = None
    st.session_state.is_processing = False
    st.session_state.auto_calibrated = False
    st.session_state.auto_cal_message = None
    st.session_state.calibration_confirmed = False
    st.session_state.editing_pin_index = None
    st.session_state.front_wall_pins = []
    st.session_state.editing_fw_pin_index = None
    st.session_state.calibrating_fw = False
    st.session_state.fw_current_point = None
    st.session_state.fw_last_click_value = None
    st.session_state.fw_x_offset = 0
    st.session_state.fw_y_offset = 0


def apply_auto_calibration(auto_cal: dict):
    """Pre-fill auto-detected pins (Option 1 full court 5-pt OR Option 2 back cut-off 7-pt)."""
    if isinstance(auto_cal, dict) and auto_cal.get("detected") and auto_cal.get("src_points"):
        preset = auto_cal.get("preset", "back_cutoff_7pt")
        pts = auto_cal["src_points"]

        if preset == "full_court_5pt" and len(pts) == 5:
            st.session_state.calibration_preset = "full_court_5pt"
            st.session_state.cal_mode_radio = "Option 1: Full Court Visible (5 pts — 4 Corners + T)"
            mode_label = "Full Court (5 pts)"
        else:
            st.session_state.calibration_preset = "back_cutoff_7pt"
            st.session_state.cal_mode_radio = "Option 2: Back Wall Cut Off (Short Line + T Mode)"
            st.session_state.cal_include_sb = True
            mode_label = "Back Wall Cut Off (7 pts)"

        st.session_state.corners = pts
        st.session_state.auto_calibrated = True
        st.session_state.calibration_confirmed = False
        st.session_state.auto_cal_message = (
            f"🤖 Auto-detected **{mode_label}** ({auto_cal.get('error_cm', 0):.1f} cm fit error). "
            "Verify the wireframe below, edit any pin if needed, or click **Looks Good — Proceed**."
        )
    else:
        reason = (auto_cal or {}).get("reason", "Manual calibration needed.")
        st.session_state.auto_calibrated = False
        st.session_state.calibration_confirmed = False
        st.session_state.auto_cal_message = f"ℹ️ Auto-detect skipped: {reason}"


tab1, tab2 = st.tabs(["🎾 Process New Match", "📊 Match History"])

with tab1:
    with st.expander("📷 Camera Setup Baseline (Read Before Uploading)", expanded=True):
        st.markdown(
            "- **Elevated Angle Required:** Mount the camera behind the back glass wall **above player head height** "
            "(gallery/balcony level, angled downward). Eye-level footage cannot be mapped accurately.\n"
            "- **Visible Floor Lines:** Both **front floor-wall corners** (right below the tin) and the **short line + T** "
            "must stay visible. Back-wall corners are optional using *Back Wall Cut Off* mode.\n"
            "- **Lens Mode:** Record in **Standard / Linear / Dewarp** (avoid Wide / SuperWide fisheye).\n"
            "- **Tripod Locked:** Keep the camera stationary with no panning or zoom changes during the match."
        )

    st.header("Step 1: Select Video Source")    

    src_drive, src_local = st.tabs([
        "☁️ Google Drive Link (Recommended for DJI / Large Videos)",
        "📁 Small Local File (<150 MB)",
    ])

    uploaded_file = None

    # --- MODE A: GOOGLE DRIVE LINK ---
    with src_drive:
        st.caption(
            "Upload large match recordings directly to Google Drive first, then paste the file's "
            "Share link below (shared with your backend Google account or set to 'Anyone with the link')."
        )
        drive_input = st.text_input(
            "Google Drive Video Link",
            value=st.session_state.drive_url,
            placeholder="https://drive.google.com/file/d/.../view?usp=sharing",
            disabled=st.session_state.is_processing,
        )

        if st.button(
            "Load Calibration Frame from Drive",
            type="primary",
            disabled=st.session_state.is_processing or not drive_input.strip(),
        ):
            with st.spinner("Downloading video to Cloud GPU cache and extracting first frame..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/drive-preview/",
                        json={"drive_url": drive_input.strip()},
                        timeout=60,
                        allow_redirects=False,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        reset_calibration_state()
                        st.session_state.source_mode = "drive"
                        st.session_state.drive_url = drive_input.strip()
                        st.session_state.drive_video_id = data["video_id"]
                        st.session_state.video_name = data["filename"]
                        st.session_state.preview_image_bytes = base64.b64decode(data["preview_b64"])
                        apply_auto_calibration(data.get("auto_calibration"))
                        st.rerun()
                    else:
                        st.error(f"❌ Failed to load Drive video ({resp.status_code}): {resp.text}")
                except Exception as e:
                    st.error(f"❌ Connection Error while fetching Drive preview: {str(e)}")

    # --- MODE B: SMALL LOCAL FILE ---
    with src_local:
        st.caption("Use this only for short clips under 150 MB to avoid Streamlit Cloud memory limits.")
        uploaded_file = st.file_uploader(
            "Choose a squash match video",
            type=["mp4", "mov", "avi"],
            disabled=st.session_state.is_processing,
        )

        if uploaded_file is not None and (
            st.session_state.last_uploaded != uploaded_file.name
            or st.session_state.source_mode != "local"
        ):
            reset_calibration_state()
            st.session_state.last_uploaded = uploaded_file.name
            st.session_state.source_mode = "local"
            st.session_state.video_name = uploaded_file.name
            st.session_state.drive_video_id = None

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
                    tfile.write(uploaded_file.getvalue())
                    temp_path = tfile.name

                import cv2

                cap = cv2.VideoCapture(temp_path)
                ret, frame = cap.read()
                cap.release()

                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, (640, 360))
                    buf = io.BytesIO()
                    Image.fromarray(frame).save(buf, format="JPEG", quality=90)
                    st.session_state.preview_image_bytes = buf.getvalue()
                    try:
                        ac_resp = requests.post(
                            f"{API_URL}/auto-calibrate/",
                            json={"image_b64": base64.b64encode(st.session_state.preview_image_bytes).decode("ascii")},
                            timeout=20,
                        )
                        if ac_resp.status_code == 200:
                            apply_auto_calibration(ac_resp.json())
                    except Exception:
                        pass
                else:
                    st.session_state.preview_image_bytes = None
                    st.error("Could not read the first frame from this video file.")
            except ImportError:
                st.session_state.preview_image_bytes = None
                st.error("Local video decoding is unavailable on this server. Please use the Google Drive Link tab instead.")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # --- STEP 2 & STEP 3 (SHARED BY BOTH MODES) ---
    if st.session_state.preview_image_bytes is not None:
        mode_badge = "Google Drive" if st.session_state.source_mode == "drive" else "Local Upload"
        st.info(f"Video **'{st.session_state.video_name}'** ready ({mode_badge})!")

        img = Image.open(io.BytesIO(st.session_state.preview_image_bytes)).convert("RGB")

        st.write("---")
        st.header("Step 2: Calibrate Court")

        st.write("### Analysis & Tracking Modes")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            enable_ball = st.checkbox(
                "Ball & Court Impact Tracking",
                value=st.session_state.enable_ball_tracking,
                key="enable_ball_tracking",
                disabled=st.session_state.is_processing,
                help="Track squash ball trajectories and front-wall impact locations",
            )
        with col_m2:
            enable_training = st.checkbox(
                "Training Mode",
                value=st.session_state.enable_training_mode,
                key="enable_training_mode",
                disabled=st.session_state.is_processing,
                help="Tactical biomechanics and target training analysis",
            )

        show_front_wall = enable_ball or enable_training
        FW_PIN_NAMES = [
            "1. Top-Left Front Wall (intersection of out-line and left wall)",
            "2. Top-Right Front Wall (intersection of out-line and right wall)",
        ]

        if st.session_state.auto_cal_message:
            if st.session_state.auto_calibrated:
                st.info(st.session_state.auto_cal_message)
            else:
                st.caption(st.session_state.auto_cal_message)

        mode_choice = st.radio(
            "Does this video clearly show all 4 outer court corners (including the back wall)?",
            [
                "Option 1: Full Court Visible (5 pts — 4 Corners + T)",
                "Option 2: Back Wall Cut Off (Short Line + T Mode)",
            ],
            horizontal=True,
            disabled=st.session_state.is_processing,
            key="cal_mode_radio",
        )

        include_service_boxes = True
        if "Option 2" in mode_choice:
            include_service_boxes = st.checkbox(
                "Include back corners of both Service Boxes (7 pts — recommended for tighter back-court accuracy)",
                disabled=st.session_state.is_processing,
                key="cal_include_sb",
            )

        selected_preset = (
            "full_court_5pt"
            if "Option 1" in mode_choice
            else ("back_cutoff_7pt" if include_service_boxes else "back_cutoff_5pt")
        )

        # Reset pins cleanly if the user switches calibration mode
        if st.session_state.calibration_preset != selected_preset:
            st.session_state.calibration_preset = selected_preset
            st.session_state.corners = []
            st.session_state.current_point = None
            st.session_state.x_offset = 0
            st.session_state.y_offset = 0
            st.session_state.auto_calibrated = False
            st.session_state.calibration_confirmed = False
            st.session_state.editing_pin_index = None
            st.session_state.front_wall_pins = []
            st.session_state.editing_fw_pin_index = None
            st.session_state.calibrating_fw = False
            st.rerun()

        preset_cfg = CALIBRATION_PRESETS[selected_preset]
        corner_names = preset_cfg["labels"]
        active_dst_points = preset_cfg["dst_points"]
        total_pts = len(corner_names)

        # --- SUB-MODE A: EDITING ONE SPECIFIC FLOOR PIN ---
        if st.session_state.editing_pin_index is not None:
            edit_idx = st.session_state.editing_pin_index
            st.warning(f"Editing **{corner_names[edit_idx]}** — tap a new spot or nudge with the sliders below.")

            if st.session_state.current_point is None:
                st.session_state.current_point = list(st.session_state.corners[edit_idx])

            fx = st.session_state.current_point[0] + st.session_state.x_offset
            fy = st.session_state.current_point[1] + st.session_state.y_offset

            draw = ImageDraw.Draw(img)
            for i, pt in enumerate(st.session_state.corners):
                if i == edit_idx:
                    continue
                draw.ellipse((pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4), fill="green", outline="white")
                draw.text((pt[0] + 6, pt[1] - 6), str(i + 1), fill="green")
            for i, pt in enumerate(st.session_state.front_wall_pins):
                draw.ellipse((pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5), fill=(255, 0, 255), outline="white")
                draw.text((pt[0] + 7, pt[1] - 7), f"FW{i + 1}", fill=(255, 200, 255))
            draw.ellipse((fx - 4, fy - 4, fx + 4, fy + 4), fill="red", outline="white")

            value = streamlit_image_coordinates(img, key="court_calibrator", width=640)
            if value is not None and value != st.session_state.last_click_value:
                st.session_state.current_point = [value["x"], value["y"]]
                st.session_state.last_click_value = value
                st.session_state.x_offset = 0
                st.session_state.y_offset = 0
                st.rerun()

            col_preview, col_controls = st.columns([1, 2])
            with col_preview:
                box = (fx - 30, fy - 30, fx + 30, fy + 30)
                crop_img = img.crop(box).resize((150, 150), Image.NEAREST)
                draw_crop = ImageDraw.Draw(crop_img)
                draw_crop.line((65, 75, 85, 75), fill="red", width=2)
                draw_crop.line((75, 65, 75, 85), fill="red", width=2)
                st.image(crop_img, caption="Zoomed Target", width=150)

            with col_controls:
                st.session_state.x_offset = st.slider("Left / Right Nudge", -50, 50, st.session_state.x_offset)
                st.session_state.y_offset = st.slider("Up / Down Nudge", -50, 50, st.session_state.y_offset)

                c_save, c_cancel = st.columns(2)
                with c_save:
                    if st.button("Save Pin ✅", use_container_width=True, type="primary"):
                        st.session_state.corners[edit_idx] = [fx, fy]
                        st.session_state.editing_pin_index = None
                        st.session_state.current_point = None
                        st.session_state.x_offset = 0
                        st.session_state.y_offset = 0
                        st.rerun()
                with c_cancel:
                    if st.button("Cancel", use_container_width=True):
                        st.session_state.editing_pin_index = None
                        st.session_state.current_point = None
                        st.session_state.x_offset = 0
                        st.session_state.y_offset = 0
                        st.rerun()

        # --- SUB-MODE A2: EDITING ONE FRONT-WALL PIN ---
        elif show_front_wall and st.session_state.editing_fw_pin_index is not None:
            fw_edit_idx = st.session_state.editing_fw_pin_index
            st.warning(f"Editing **{FW_PIN_NAMES[fw_edit_idx]}** — tap a new spot or nudge with the sliders below.")

            if st.session_state.fw_current_point is None:
                st.session_state.fw_current_point = list(st.session_state.front_wall_pins[fw_edit_idx])

            fx = st.session_state.fw_current_point[0] + st.session_state.fw_x_offset
            fy = st.session_state.fw_current_point[1] + st.session_state.fw_y_offset

            draw = ImageDraw.Draw(img)
            for i, pt in enumerate(st.session_state.corners):
                draw.ellipse((pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4), fill="green", outline="white")
                draw.text((pt[0] + 6, pt[1] - 6), str(i + 1), fill="green")
            for i, pt in enumerate(st.session_state.front_wall_pins):
                if i == fw_edit_idx:
                    continue
                draw.ellipse((pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5), fill=(255, 0, 255), outline="white")
                draw.text((pt[0] + 7, pt[1] - 7), f"FW{i + 1}", fill=(255, 200, 255))
            draw.ellipse((fx - 5, fy - 5, fx + 5, fy + 5), fill="red", outline="white")

            value = streamlit_image_coordinates(img, key="court_calibrator_fw_edit", width=640)
            if value is not None and value != st.session_state.fw_last_click_value:
                st.session_state.fw_current_point = [value["x"], value["y"]]
                st.session_state.fw_last_click_value = value
                st.session_state.fw_x_offset = 0
                st.session_state.fw_y_offset = 0
                st.rerun()

            col_preview, col_controls = st.columns([1, 2])
            with col_preview:
                box = (fx - 30, fy - 30, fx + 30, fy + 30)
                crop_img = img.crop(box).resize((150, 150), Image.NEAREST)
                draw_crop = ImageDraw.Draw(crop_img)
                draw_crop.line((65, 75, 85, 75), fill="red", width=2)
                draw_crop.line((75, 65, 75, 85), fill="red", width=2)
                st.image(crop_img, caption="Zoomed Target", width=150)

            with col_controls:
                st.session_state.fw_x_offset = st.slider("Left / Right Nudge", -50, 50, st.session_state.fw_x_offset, key="fw_nudge_x_edit")
                st.session_state.fw_y_offset = st.slider("Up / Down Nudge", -50, 50, st.session_state.fw_y_offset, key="fw_nudge_y_edit")

                c_save, c_cancel = st.columns(2)
                with c_save:
                    if st.button("Save Front-Wall Pin ✅", use_container_width=True, type="primary"):
                        st.session_state.front_wall_pins[fw_edit_idx] = [fx, fy]
                        st.session_state.editing_fw_pin_index = None
                        st.session_state.fw_current_point = None
                        st.session_state.fw_x_offset = 0
                        st.session_state.fw_y_offset = 0
                        st.rerun()
                with c_cancel:
                    if st.button("Cancel", use_container_width=True, key="cancel_fw_edit_btn"):
                        st.session_state.editing_fw_pin_index = None
                        st.session_state.fw_current_point = None
                        st.session_state.fw_x_offset = 0
                        st.session_state.fw_y_offset = 0
                        st.rerun()

        # --- SUB-MODE B: MANUAL FLOOR PIN PLACEMENT ---
        elif len(st.session_state.corners) < total_pts:
            st.warning(
                f"Point **{len(st.session_state.corners) + 1} of {total_pts}** — "
                f"Tap roughly on **{corner_names[len(st.session_state.corners)]}**."
            )

            fx, fy = None, None
            if st.session_state.current_point is not None:
                fx = st.session_state.current_point[0] + st.session_state.x_offset
                fy = st.session_state.current_point[1] + st.session_state.y_offset

            draw = ImageDraw.Draw(img)
            for i, pt in enumerate(st.session_state.corners):
                draw.ellipse((pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4), fill="green", outline="white")
                draw.text((pt[0] + 6, pt[1] - 6), str(i + 1), fill="green")

            if fx is not None and fy is not None:
                draw.ellipse((fx - 4, fy - 4, fx + 4, fy + 4), fill="red", outline="white")

            value = streamlit_image_coordinates(img, key="court_calibrator", width=640)

            if value is not None and value != st.session_state.last_click_value:
                st.session_state.current_point = [value["x"], value["y"]]
                st.session_state.last_click_value = value
                st.session_state.x_offset = 0
                st.session_state.y_offset = 0
                st.rerun()

            if st.session_state.corners:
                if st.button("↩️ Undo Last Pin"):
                    st.session_state.corners.pop()
                    st.session_state.current_point = None
                    st.session_state.x_offset = 0
                    st.session_state.y_offset = 0
                    st.rerun()

            if st.session_state.current_point is not None and fx is not None and fy is not None:
                st.write("### Tap & Nudge (Fine-Tune)")
                st.write("Use the sliders to drag the red target directly onto the painted line intersection.")

                col_preview, col_controls = st.columns([1, 2])
                with col_preview:
                    box = (fx - 30, fy - 30, fx + 30, fy + 30)
                    crop_img = img.crop(box).resize((150, 150), Image.NEAREST)
                    draw_crop = ImageDraw.Draw(crop_img)
                    draw_crop.line((65, 75, 85, 75), fill="red", width=2)
                    draw_crop.line((75, 65, 75, 85), fill="red", width=2)
                    st.image(crop_img, caption="Zoomed Target", width=150)

                with col_controls:
                    st.session_state.x_offset = st.slider("Left / Right Nudge", -50, 50, st.session_state.x_offset)
                    st.session_state.y_offset = st.slider("Up / Down Nudge", -50, 50, st.session_state.y_offset)

                    if st.button("Confirm Point ✅", use_container_width=True, type="primary"):
                        st.session_state.corners.append([fx, fy])
                        st.session_state.current_point = None
                        st.session_state.x_offset = 0
                        st.session_state.y_offset = 0
                        if len(st.session_state.corners) == total_pts:
                            st.session_state.calibration_confirmed = True
                        st.rerun()

        # --- SUB-MODE B2: MANUAL TOP-FRONT-WALL PIN PLACEMENT (OPTIONAL) ---
        elif show_front_wall and st.session_state.calibrating_fw and len(st.session_state.front_wall_pins) < 2:
            fw_idx = len(st.session_state.front_wall_pins)
            st.warning(
                f"Front-Wall Pin **{fw_idx + 1} of 2** — Tap roughly on **{FW_PIN_NAMES[fw_idx]}**."
            )

            fx, fy = None, None
            if st.session_state.fw_current_point is not None:
                fx = st.session_state.fw_current_point[0] + st.session_state.fw_x_offset
                fy = st.session_state.fw_current_point[1] + st.session_state.fw_y_offset

            draw = ImageDraw.Draw(img)
            for i, pt in enumerate(st.session_state.corners):
                draw.ellipse((pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4), fill="green", outline="white")
                draw.text((pt[0] + 6, pt[1] - 6), str(i + 1), fill="green")
            for i, pt in enumerate(st.session_state.front_wall_pins):
                draw.ellipse((pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5), fill=(255, 0, 255), outline="white")
                draw.text((pt[0] + 7, pt[1] - 7), f"FW{i + 1}", fill=(255, 200, 255))
            if fx is not None and fy is not None:
                draw.ellipse((fx - 5, fy - 5, fx + 5, fy + 5), fill="red", outline="white")

            value = streamlit_image_coordinates(img, key="court_calibrator_fw_add", width=640)
            if value is not None and value != st.session_state.fw_last_click_value:
                st.session_state.fw_current_point = [value["x"], value["y"]]
                st.session_state.fw_last_click_value = value
                st.session_state.fw_x_offset = 0
                st.session_state.fw_y_offset = 0
                st.rerun()

            c_undo_fw, c_cancel_fw = st.columns(2)
            with c_undo_fw:
                if st.session_state.front_wall_pins:
                    if st.button("↩️ Undo Last Front-Wall Pin"):
                        st.session_state.front_wall_pins.pop()
                        st.session_state.fw_current_point = None
                        st.session_state.fw_x_offset = 0
                        st.session_state.fw_y_offset = 0
                        st.rerun()
            with c_cancel_fw:
                if st.button("Cancel Front-Wall Calibration", key="cancel_fw_add_btn"):
                    st.session_state.calibrating_fw = False
                    st.session_state.fw_current_point = None
                    st.session_state.fw_x_offset = 0
                    st.session_state.fw_y_offset = 0
                    st.rerun()

            if st.session_state.fw_current_point is not None and fx is not None and fy is not None:
                st.write("### Tap & Nudge (Fine-Tune Front-Wall Pin)")
                col_preview, col_controls = st.columns([1, 2])
                with col_preview:
                    box = (fx - 30, fy - 30, fx + 30, fy + 30)
                    crop_img = img.crop(box).resize((150, 150), Image.NEAREST)
                    draw_crop = ImageDraw.Draw(crop_img)
                    draw_crop.line((65, 75, 85, 75), fill="red", width=2)
                    draw_crop.line((75, 65, 75, 85), fill="red", width=2)
                    st.image(crop_img, caption="Zoomed Target", width=150)

                with col_controls:
                    st.session_state.fw_x_offset = st.slider("Left / Right Nudge", -50, 50, st.session_state.fw_x_offset, key="fw_nudge_x_add")
                    st.session_state.fw_y_offset = st.slider("Up / Down Nudge", -50, 50, st.session_state.fw_y_offset, key="fw_nudge_y_add")

                    if st.button("Confirm Front-Wall Point ✅", use_container_width=True, type="primary"):
                        st.session_state.front_wall_pins.append([fx, fy])
                        st.session_state.fw_current_point = None
                        st.session_state.fw_x_offset = 0
                        st.session_state.fw_y_offset = 0
                        if len(st.session_state.front_wall_pins) == 2:
                            st.session_state.calibrating_fw = False
                        st.rerun()

        # --- SUB-MODE C: WIREFRAME VERIFICATION & HUMAN DOUBLE-CHECK ---
        else:
            fw_pts_for_preview = (
                st.session_state.front_wall_pins
                if (show_front_wall and len(st.session_state.front_wall_pins) == 2)
                else None
            )
            wireframe_img, err_cm, fw_err_cm = render_wireframe_preview(
                img,
                st.session_state.corners,
                active_dst_points,
                front_wall_src_pts=fw_pts_for_preview,
                return_fw_err=True,
            )

            if err_cm is None:
                st.error("❌ Could not compute court projection from these points. Edit pins or recalibrate manually.")
            elif err_cm < 10.0:
                st.success(f"✅ {total_pts} floor points ready — Excellent fit (**{err_cm:.1f} cm** avg error).")
            elif err_cm < 20.0:
                st.warning(f"⚠️ {total_pts} floor points ready — Moderate fit (**{err_cm:.1f} cm** avg error). Check the yellow overlay and edit any slightly off pin below.")
            else:
                st.error(f"❌ High distortion / pin mismatch (**{err_cm:.1f} cm** avg error). Edit the off pin(s) or recalibrate before running GPU tracking.")

            # Front-Wall Status Banner (when front wall pins are placed)
            if show_front_wall and len(st.session_state.front_wall_pins) == 2 and fw_err_cm is not None:
                st.success(
                    f"✅ Front wall: 2 pins ready (**{fw_err_cm:.1f} cm** fit error) — "
                    "Magenta out-line (457 cm), red tin line (48 cm), and yellow service line (178 cm) shown."
                )

            st.image(
                wireframe_img,
                caption="Wireframe Verification Overlay (Cyan = Floor Walls, Yellow = Short Line, Blue = Service Boxes, Magenta = Front Wall Out-Line, Red = Tin)",
            )

            # Double-check approval & single-pin editing bar
            if not st.session_state.calibration_confirmed:
                if st.button(
                    "✅ Looks Good — Proceed to Player Setup",
                    use_container_width=True,
                    type="primary",
                    disabled=(err_cm is None),
                ):
                    st.session_state.calibration_confirmed = True
                    st.rerun()

            col_pick, col_edit, col_reset = st.columns([3, 1.5, 1.5])
            with col_pick:
                pin_to_edit = st.selectbox(
                    "Need to tweak a corner?",
                    options=list(range(total_pts)),
                    format_func=lambda idx: corner_names[idx],
                    label_visibility="collapsed",
                    disabled=st.session_state.is_processing,
                )
            with col_edit:
                if st.button("✏️ Edit Pin", use_container_width=True, disabled=st.session_state.is_processing):
                    st.session_state.editing_pin_index = pin_to_edit
                    st.session_state.current_point = list(st.session_state.corners[pin_to_edit])
                    st.session_state.x_offset = 0
                    st.session_state.y_offset = 0
                    st.session_state.calibration_confirmed = False
                    st.rerun()
            with col_reset:
                if st.button("🔄 Recalibrate All", use_container_width=True, disabled=st.session_state.is_processing):
                    st.session_state.corners = []
                    st.session_state.current_point = None
                    st.session_state.auto_calibrated = False
                    st.session_state.calibration_confirmed = False
                    st.session_state.editing_pin_index = None
                    st.session_state.front_wall_pins = []
                    st.session_state.editing_fw_pin_index = None
                    st.session_state.calibrating_fw = False
                    st.session_state.fw_current_point = None
                    st.rerun()

            # --- OPTIONAL FRONT-WALL CALIBRATION CONTROLS (ONLY SHOWN WHEN CHECKED) ---
            if show_front_wall:
                st.write("---")
                st.subheader("Top-Front-Wall Calibration (2 Pins — Optional)")
                st.caption("Calibrates the vertical front wall (640 cm wide × 457 cm out-line, 48 cm tin height) for ball impact tracking.")

                if len(st.session_state.front_wall_pins) == 2:
                    col_fw_pick, col_fw_edit, col_fw_clear = st.columns([3, 1.5, 1.5])
                    with col_fw_pick:
                        fw_pin_to_edit = st.selectbox(
                            "Tweak a front-wall pin?",
                            options=[0, 1],
                            format_func=lambda idx: FW_PIN_NAMES[idx],
                            label_visibility="collapsed",
                            disabled=st.session_state.is_processing,
                            key="select_fw_pin_dropdown",
                        )
                    with col_fw_edit:
                        if st.button("✏️ Edit FW Pin", use_container_width=True, disabled=st.session_state.is_processing):
                            st.session_state.editing_fw_pin_index = fw_pin_to_edit
                            st.session_state.fw_current_point = list(st.session_state.front_wall_pins[fw_pin_to_edit])
                            st.session_state.fw_x_offset = 0
                            st.session_state.fw_y_offset = 0
                            st.rerun()
                    with col_fw_clear:
                        if st.button("🗑️ Clear FW Pins", use_container_width=True, disabled=st.session_state.is_processing):
                            st.session_state.front_wall_pins = []
                            st.session_state.editing_fw_pin_index = None
                            st.session_state.calibrating_fw = False
                            st.rerun()
                else:
                    st.info("Front-wall pins are optional. Tap below to calibrate the 2 top out-line corners.")
                    if st.button("📍 Calibrate Top-Front-Wall Pins (2 Pins)", disabled=st.session_state.is_processing):
                        st.session_state.front_wall_pins = []
                        st.session_state.calibrating_fw = True
                        st.session_state.editing_fw_pin_index = None
                        st.session_state.fw_current_point = None
                        st.rerun()

            if not st.session_state.calibration_confirmed:
                st.info("Review the wireframe above and click **Looks Good — Proceed to Player Setup** (or edit any pin) to unlock Step 3.")
            else:
                st.write("### Player Setup")

            st.info(
                "Look at the image above. Specify the names of the players currently on the Left and Right sides of the court."
            )

            col1, col2 = st.columns(2)
            with col1:
                st.session_state.player1_name = st.text_input(
                    "Player 1 Name (Left Side)", value=st.session_state.player1_name
                )
            with col2:
                st.session_state.player2_name = st.text_input(
                    "Player 2 Name (Right Side)", value=st.session_state.player2_name
                )

            st.write("---")
            st.header("Step 3: Track Players")

            # --- STATE 1: READY TO PROCESS ---
            if not st.session_state.is_processing and not st.session_state.completed_drive_link:
                if st.button("🚀 Process Match", use_container_width=True, type="primary"):
                    # 1. Fetch exact existing IDs before starting
                    try:
                        init_res = requests.get(f"{API_URL}/sessions/", timeout=10)
                        if init_res.status_code == 200:
                            st.session_state.initial_ids = {s["id"] for s in init_res.json()}
                        else:
                            st.session_state.initial_ids = set()
                    except Exception:
                        st.session_state.initial_ids = set()

                    fw_pins = (
                        st.session_state.front_wall_pins
                        if (show_front_wall and len(st.session_state.front_wall_pins) == 2)
                        else None
                    )
                    custom_corners_dict = {
                        "preset": selected_preset,
                        "src_points": st.session_state.corners,
                        "dst_points": active_dst_points,
                    }
                    if fw_pins:
                        custom_corners_dict["front_wall_corners"] = fw_pins

                    payload = {
                        "player1_name": st.session_state.player1_name,
                        "player2_name": st.session_state.player2_name,
                        "custom_corners": json.dumps(custom_corners_dict),
                    }
                    if fw_pins:
                        payload["front_wall_corners"] = json.dumps(fw_pins)

                    # 2A. Google Drive Mode (no large upload from Streamlit!)
                    if st.session_state.source_mode == "drive":
                        drive_payload = {
                            **payload,
                            "drive_url": st.session_state.drive_url,
                            "video_id": st.session_state.drive_video_id,
                            "filename": st.session_state.video_name,
                        }
                        with st.spinner("Starting Cloud GPU tracking from Google Drive video..."):
                            try:
                                response = requests.post(
                                    f"{API_URL}/process-drive/",
                                    json=drive_payload,
                                    timeout=120,
                                )
                                if response.status_code == 200:
                                    st.session_state.is_processing = True
                                    st.rerun()
                                else:
                                    st.error(f"❌ Start Failed! Backend Error {response.status_code}: {response.text}")
                            except Exception as e:
                                st.error(f"❌ Connection Error: The cloud server timed out or is unavailable. ({str(e)})")

                    # 2B. Small Local File Mode
                    else:
                        if uploaded_file is None:
                            st.error("Please re-select the local video file before clicking Process Match.")
                        else:
                            uploaded_file.seek(0)
                            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                            with st.spinner("Uploading video and booting Cloud GPU..."):
                                try:
                                    response = requests.post(
                                        f"{API_URL}/process-video/",
                                        files=files,
                                        data=payload,
                                        timeout=120,
                                    )
                                    if response.status_code == 200:
                                        st.session_state.is_processing = True
                                        st.rerun()
                                    else:
                                        st.error(f"❌ Upload Failed! Backend Error {response.status_code}: {response.text}")
                                except Exception as e:
                                    st.error(f"❌ Connection Error: The cloud server timed out or is unavailable. ({str(e)})")

            # --- STATE 2: PROCESSING (AUTO-REFRESHING) ---
            elif st.session_state.is_processing:
                st.info("⏳ The Cloud GPU is processing the match... This will take a few minutes.")

                if st.button("🛑 Cancel Polling (Stop waiting)", type="secondary"):
                    st.session_state.is_processing = False
                    st.rerun()

                with st.spinner("Analyzing player movements and generating heatmaps..."):
                    try:
                        res = requests.get(f"{API_URL}/sessions/", timeout=10)
                        if res.status_code == 200:
                            current_sessions = res.json()
                            new_sessions = [s for s in current_sessions if s["id"] not in st.session_state.initial_ids]

                            if new_sessions:
                                latest_session = new_sessions[-1]
                                st.session_state.completed_drive_link = (
                                    f"https://drive.google.com/drive/folders/{latest_session['drive_file_id']}"
                                )
                                st.session_state.is_processing = False
                                st.rerun()
                    except Exception:
                        pass

                    time.sleep(5)
                    st.rerun()

            # --- STATE 3: COMPLETE (DRIVE LINK) ---
            elif st.session_state.completed_drive_link:
                st.success("✅ Match fully processed done!")
                st.markdown(
                    f"""
                    <a href="{st.session_state.completed_drive_link}" target="_blank" style="text-decoration: none;">
                        <div style="background-color: #1e88e5; padding: 20px; border-radius: 10px; text-align: center; color: white; font-size: 20px; font-weight: bold; margin-bottom: 20px; border: 2px solid #1565c0;">
                            📁 Open Google Drive Folder
                        </div>
                    </a>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Process Another Video"):
                    reset_calibration_state()
                    st.session_state.preview_image_bytes = None
                    st.session_state.drive_video_id = None
                    st.session_state.video_name = None
                    st.session_state.source_mode = None
                    st.session_state.last_uploaded = None
                    st.rerun()

# --- MATCH HISTORY TAB ---
with tab2:
    st.header("Historical Match Data")

    admin_email = st.text_input("Admin Access", placeholder="Enter owner Gmail to unlock...", type="password")

    if admin_email == "fakefakerofgod@gmail.com":
        if st.button("Refresh Match History"):
            try:
                response = requests.get(f"{API_URL}/sessions/")
                if response.status_code == 200:
                    sessions = response.json()
                    if sessions:
                        df = pd.DataFrame(sessions)
                        df = df.sort_values(by="id", ascending=True)
                        df = df.rename(
                            columns={"id": "Session ID", "filename": "Session Name", "drive_file_id": "Drive Link"}
                        )
                        df["Drive Link"] = "https://drive.google.com/drive/folders/" + df["Drive Link"]

                        st.dataframe(
                            df,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "Drive Link": st.column_config.LinkColumn(
                                    "Match Assets", display_text="Open Match Folder ↗"
                                )
                            },
                        )
                    else:
                        st.info("No match sessions found in the database yet.")
            except Exception:
                st.error("Failed to fetch history.")

    elif admin_email != "":
        st.error("🚫 Access Denied. Owner authorization required.")