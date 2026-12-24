import cv2
import numpy as np

DST_POINTS_7PT = [
    [0, 0],       # 1. Front-Left Corner
    [640, 0],     # 2. Front-Right Corner
    [640, 549],   # 3. Short-Line Right
    [0, 549],     # 4. Short-Line Left
    [320, 549],   # 5. The T
    [640, 709],   # 6. Service Box Back-Right
    [0, 709],     # 7. Service Box Back-Left
]


def _fit_line_x_of_y(segments):
    """Fit x = m * y + b across [(x1, y1, x2, y2), ...]."""
    xs, ys = [], []
    for x1, y1, x2, y2 in segments:
        xs.extend([float(x1), float(x2)])
        ys.extend([float(y1), float(y2)])
    if len(xs) < 2 or np.ptp(ys) < 1e-3:
        return 0.0, float(np.mean(xs)) if xs else 320.0
    m, b = np.polyfit(ys, xs, 1)
    return float(m), float(b)


def _fit_line_y_of_x(segments):
    """Fit y = m * x + b across [(x1, y1, x2, y2), ...]."""
    xs, ys = [], []
    for x1, y1, x2, y2 in segments:
        xs.extend([float(x1), float(x2)])
        ys.extend([float(y1), float(y2)])
    if len(xs) < 2 or np.ptp(xs) < 1e-3:
        return 0.0, float(np.mean(ys)) if ys else 180.0
    m, b = np.polyfit(xs, ys, 1)
    return float(m), float(b)


def _intersect_hv(m_h, b_h, m_v, b_v):
    """Intersect horizontal y = m_h*x + b_h and vertical x = m_v*y + b_v."""
    denom = 1.0 - m_h * m_v
    if abs(denom) < 1e-6:
        return None
    y = (m_h * b_v + b_h) / denom
    x = m_v * y + b_v
    return float(x), float(y)


def _intersect_two_v(m1, b1, m2, b2):
    """Intersect two x = m*y + b lines (left and right walls)."""
    denom = m1 - m2
    if abs(denom) < 1e-6:
        return None
    y = (b2 - b1) / denom
    x = m1 * y + b1
    return float(x), float(y)


def _line_from_two_pts_x_of_y(p1, p2):
    dy = p2[1] - p1[1]
    if abs(dy) < 1e-3:
        return None
    m = (p2[0] - p1[0]) / dy
    b = p1[0] - m * p1[1]
    return float(m), float(b)


def _scan_red_extents(red_mask, m_h, b_h, center_x, max_gap=55, band=5):
    """Walk left and right from center_x along y = m_h*x + b_h to find outermost painted red pixels."""
    h, w = red_mask.shape

    def has_red(x_int):
        y_c = int(round(m_h * x_int + b_h))
        y0 = max(0, y_c - band)
        y1 = min(h, y_c + band + 1)
        if y0 >= y1:
            return False
        return np.any(red_mask[y0:y1, x_int] > 0)

    # Walk left
    left_x = int(round(center_x))
    gap = 0
    for x in range(int(round(center_x)), 15, -1):
        if has_red(x):
            left_x = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    # Walk right
    right_x = int(round(center_x))
    gap = 0
    for x in range(int(round(center_x)), w - 15):
        if has_red(x):
            right_x = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    return float(left_x), float(right_x)


def _cluster_horizontal(segs, ref_x, tol=9.0):
    """Group horizontal line segments by their projected y at ref_x."""
    clusters = []
    for seg in segs:
        x1, y1, x2, y2 = seg
        length = float(np.hypot(x2 - x1, y2 - y1))
        dx = x2 - x1
        slope = (y2 - y1) / dx if abs(dx) > 1e-3 else 0.0
        y_at_ref = y1 + slope * (ref_x - x1)

        placed = False
        for c in clusters:
            if abs(y_at_ref - c["y_ref"]) <= tol:
                c["segs"].append(seg)
                c["total_len"] += length
                c["y_ref"] = (c["y_ref"] * (len(c["segs"]) - 1) + y_at_ref) / len(c["segs"])
                placed = True
                break
        if not placed:
            clusters.append({"y_ref": y_at_ref, "segs": [seg], "total_len": length})
    return clusters


def auto_detect_court_7pt(jpeg_bytes: bytes) -> dict:
    """
    Auto-detect the 7 flat-court calibration landmarks on a 640x360 elevated court frame:
    [FL, FR, Short-Right, Short-Left, T, ServiceBox-Back-Right, ServiceBox-Back-Left].
    Returns {'detected': True, ...} only when geometric & homography self-checks pass.
    """
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"detected": False, "reason": "Could not decode preview image."}

    if img.shape[1] != 640 or img.shape[0] != 360:
        img = cv2.resize(img, (640, 360))

    h, w = img.shape[:2]

    # 1. Isolate thin painted red floor lines (strip out thick red blobs like jerseys)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 45, 40]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 45, 40]), np.array([180, 255, 255]))
    red_raw = cv2.bitwise_or(mask1, mask2)

    blob_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    big_blobs = cv2.morphologyEx(red_raw, cv2.MORPH_OPEN, blob_kernel)
    red_lines = cv2.subtract(red_raw, cv2.dilate(big_blobs, np.ones((5, 5), np.uint8)))
    red_lines = cv2.morphologyEx(
        red_lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )

    # Restrict line search to floor region (skip front-wall upper lines & very bottom border)
    roi_mask = np.zeros_like(red_lines)
    roi_mask[int(h * 0.28):int(h * 0.96), int(w * 0.04):int(w * 0.96)] = red_lines[
        int(h * 0.28):int(h * 0.96), int(w * 0.04):int(w * 0.96)
    ]

    raw_lines = cv2.HoughLinesP(roi_mask, 1, np.pi / 180, threshold=22, minLineLength=22, maxLineGap=16)
    if raw_lines is None:
        return {"detected": False, "reason": "No painted red floor lines detected (switching to manual)."}

    horiz_segs, vert_segs = [], []
    for line in raw_lines[:, 0, :]:
        x1, y1, x2, y2 = [int(v) for v in line]
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dx > 0 and dy <= dx * 0.20:
            horiz_segs.append((x1, y1, x2, y2))
        elif dy > 0 and dx <= dy * 0.28:
            mid_x = 0.5 * (x1 + x2)
            if w * 0.30 <= mid_x <= w * 0.70:
                vert_segs.append((x1, y1, x2, y2))

    if not horiz_segs or not vert_segs:
        return {"detected": False, "reason": "Could not find both short line and half-court line."}

    # 2. Cluster vertical segments to find the central Half-Court Line
    v_clusters = []
    for seg in vert_segs:
        x1, y1, x2, y2 = seg
        length = float(np.hypot(x2 - x1, y2 - y1))
        dy = y2 - y1
        slope = (x2 - x1) / dy if abs(dy) > 1e-3 else 0.0
        x_at_240 = x1 + slope * (240.0 - y1)
        placed = False
        for c in v_clusters:
            if abs(x_at_240 - c["x_ref"]) <= 16.0:
                c["segs"].append(seg)
                c["total_len"] += length
                placed = True
                break
        if not placed:
            v_clusters.append({"x_ref": x_at_240, "segs": [seg], "total_len": length})

    best_v = max(v_clusters, key=lambda c: c["total_len"])
    if best_v["total_len"] < 35.0:
        return {"detected": False, "reason": "Half-court line too short or occluded."}

    m_v, b_v = _fit_line_x_of_y(best_v["segs"])
    half_top_y = float(min(min(s[1], s[3]) for s in best_v["segs"]))

    # 3. Find Short Line (horizontal cluster near top of half-court line spanning both sides)
    short_candidates = [
        s for s in horiz_segs if h * 0.34 <= 0.5 * (s[1] + s[3]) <= h * 0.76
    ]
    h_clusters = _cluster_horizontal(short_candidates, ref_x=best_v["x_ref"], tol=9.0)
    if not h_clusters:
        return {"detected": False, "reason": "Short line not detected."}

    def _short_score(c):
        xs_all = [s[0] for s in c["segs"]] + [s[2] for s in c["segs"]]
        span = max(xs_all) - min(xs_all)
        crosses_center = 1.4 if (min(xs_all) < best_v["x_ref"] - 20 and max(xs_all) > best_v["x_ref"] + 20) else 0.7
        near_half_top = 1.5 if abs(c["y_ref"] - half_top_y) <= 22.0 else 1.0
        return (c["total_len"] + 0.5 * span) * crosses_center * near_half_top

    best_short = max(h_clusters, key=_short_score)
    m_s, b_s = _fit_line_y_of_x(best_short["segs"])

    t_pt = _intersect_hv(m_s, b_s, m_v, b_v)
    if t_pt is None:
        return {"detected": False, "reason": "Could not compute T intersection."}
    t_x, t_y = t_pt

    # 4. Find Short-Line Left (Pin 4) and Short-Line Right (Pin 3)
    sl_l_x, sl_r_x = _scan_red_extents(red_lines, m_s, b_s, t_x, max_gap=55, band=5)
    # Also include endpoints from Hough cluster in case scan stopped early
    short_xs = [s[0] for s in best_short["segs"]] + [s[2] for s in best_short["segs"]]
    sl_l_x = min(sl_l_x, float(min(short_xs)))
    sl_r_x = max(sl_r_x, float(max(short_xs)))

    if (sl_r_x - sl_l_x) < 120.0 or not (sl_l_x < t_x < sl_r_x):
        return {"detected": False, "reason": "Short line endpoints could not be locked cleanly."}

    pin3_sl_r = (sl_r_x, m_s * sl_r_x + b_s)
    pin4_sl_l = (sl_l_x, m_s * sl_l_x + b_s)
    pin5_t = (t_x, t_y)

    # 5. Find Service Box Back Line (horizontal red cluster below short line)
    sb_candidates = [
        s for s in horiz_segs
        if (t_y + 22.0) <= 0.5 * (s[1] + s[3]) <= min(h - 10.0, t_y + 130.0)
    ]
    sb_clusters = _cluster_horizontal(sb_candidates, ref_x=t_x, tol=10.0)
    if not sb_clusters:
        return {"detected": False, "reason": "Service box back lines not clearly visible."}

    def _sb_score(c):
        has_left = any(0.5 * (s[0] + s[2]) < t_x - 25 for s in c["segs"])
        has_right = any(0.5 * (s[0] + s[2]) > t_x + 25 for s in c["segs"])
        both_bonus = 1.6 if (has_left and has_right) else 0.85
        return c["total_len"] * both_bonus

    best_sb = max(sb_clusters, key=_sb_score)
    m_sb, b_sb = _fit_line_y_of_x(best_sb["segs"])

    # Find outer left & right endpoints of the service boxes along the back service line
    left_sb_segs = [s for s in best_sb["segs"] if 0.5 * (s[0] + s[2]) < t_x]
    right_sb_segs = [s for s in best_sb["segs"] if 0.5 * (s[0] + s[2]) > t_x]

    sb_l_x = float(min([s[0] for s in left_sb_segs] + [s[2] for s in left_sb_segs])) if left_sb_segs else None
    sb_r_x = float(max([s[0] for s in right_sb_segs] + [s[2] for s in right_sb_segs])) if right_sb_segs else None

    # Expand outward along red mask from found service box segments to hit exact wall seams
    if sb_l_x is not None:
        ext_l, _ = _scan_red_extents(red_lines, m_sb, b_sb, sb_l_x + 15.0, max_gap=45, band=5)
        sb_l_x = min(sb_l_x, ext_l)
    if sb_r_x is not None:
        _, ext_r = _scan_red_extents(red_lines, m_sb, b_sb, sb_r_x - 15.0, max_gap=45, band=5)
        sb_r_x = max(sb_r_x, ext_r)

    # Symmetry fallback if one player's foot completely hid one outer service box corner
    y_sb_center = m_sb * t_x + b_sb
    t_sb_x = m_v * y_sb_center + b_v
    if sb_l_x is None or sb_l_x >= sl_l_x - 2.0:
        if sb_r_x is not None and sb_r_x > sl_r_x + 2.0:
            sb_l_x = t_sb_x - (sb_r_x - t_sb_x) * ((t_x - sl_l_x) / max(sl_r_x - t_x, 1.0))
        else:
            return {"detected": False, "reason": "Service box outer wall corners are occluded."}
    if sb_r_x is None or sb_r_x <= sl_r_x + 2.0:
        if sb_l_x is not None and sb_l_x < sl_l_x - 2.0:
            sb_r_x = t_sb_x + (t_sb_x - sb_l_x) * ((sl_r_x - t_x) / max(t_x - sl_l_x, 1.0))
        else:
            return {"detected": False, "reason": "Service box outer wall corners are occluded."}

    pin6_sb_r = (sb_r_x, m_sb * sb_r_x + b_sb)
    pin7_sb_l = (sb_l_x, m_sb * sb_l_x + b_sb)

    # 6. Projective cross-ratio prediction for Front Wall floor seam (Y = 0)
    left_wall = _line_from_two_pts_x_of_y(pin4_sl_l, pin7_sb_l)
    right_wall = _line_from_two_pts_x_of_y(pin3_sl_r, pin6_sb_r)
    if left_wall is None or right_wall is None:
        return {"detected": False, "reason": "Side wall lines could not be fitted."}

    vp = _intersect_two_v(left_wall[0], left_wall[1], right_wall[0], right_wall[1])
    if vp is None or vp[1] >= t_y - 25.0:
        return {"detected": False, "reason": "Perspective geometry check failed (walls do not converge upward)."}

    vy = vp[1]
    r_short = 1.0 / max(t_y - vy, 1.0)
    r_sb = 1.0 / max(y_sb_center - vy, 1.0)
    if r_short <= r_sb:
        return {"detected": False, "reason": "Invalid depth ordering between short line and service boxes."}

    r_front = r_short + (r_short - r_sb) * (549.0 / (709.0 - 549.0))
    y_front_pred = vy + (1.0 / r_front)

    if not (10.0 <= y_front_pred <= t_y - 25.0):
        return {"detected": False, "reason": "Predicted front wall fell outside the frame."}

    # Snap y_front within +-16 px to the strongest horizontal floor-tin gradient edge
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    y_min = max(8, int(round(y_front_pred - 16)))
    y_max = min(int(t_y - 20), int(round(y_front_pred + 16)))
    best_y_front = y_front_pred
    best_edge_score = -1.0

    for y_row in range(y_min, y_max + 1):
        xl = int(round(left_wall[0] * y_row + left_wall[1]))
        xr = int(round(right_wall[0] * y_row + right_wall[1]))
        xl_c = max(0, xl + 8)
        xr_c = min(w, xr - 8)
        if xr_c - xl_c < 30:
            continue
        edge_strength = float(np.mean(sobel_y[y_row, xl_c:xr_c]))
        # Gentle prior toward geometric prediction so we don't jump onto the tin's top red strip
        dist_penalty = np.exp(-((y_row - y_front_pred) ** 2) / (2.0 * 9.0 ** 2))
        score = edge_strength * (0.55 + 0.45 * dist_penalty)
        if score > best_edge_score:
            best_edge_score = score
            best_y_front = float(y_row)

    # Tilt front wall slightly to match short-line camera roll
    fl_x = left_wall[0] * best_y_front + left_wall[1]
    fr_x = right_wall[0] * best_y_front + right_wall[1]
    front_mid_x = 0.5 * (fl_x + fr_x)
    fl_y = best_y_front + m_s * (fl_x - front_mid_x)
    fr_y = best_y_front + m_s * (fr_x - front_mid_x)

    pin1_fl = (fl_x, fl_y)
    pin2_fr = (fr_x, fr_y)

    candidates = [pin1_fl, pin2_fr, pin3_sl_r, pin4_sl_l, pin5_t, pin6_sb_r, pin7_sb_l]

    # 7. Final Self-Check Gate (bounds, trapezoid sanity, and <20 cm homography error)
    for x, y in candidates:
        if not (-8.0 <= x <= w + 8.0 and -8.0 <= y <= h + 8.0):
            return {"detected": False, "reason": "One or more detected points fell outside the frame."}

    w_front = pin2_fr[0] - pin1_fl[0]
    w_short = pin3_sl_r[0] - pin4_sl_l[0]
    w_sb = pin6_sb_r[0] - pin7_sb_l[0]
    if not (40.0 <= w_front < w_short < w_sb):
        return {"detected": False, "reason": "Court perspective width check failed."}

    src_pts = [[int(round(np.clip(x, 0, w - 1))), int(round(np.clip(y, 0, h - 1)))] for x, y in candidates]

    H, _ = cv2.findHomography(
        np.array(src_pts, dtype=np.float32),
        np.array(DST_POINTS_7PT, dtype=np.float32),
        method=0,
    )
    if H is None:
        return {"detected": False, "reason": "Homography matrix could not be solved."}

    proj = cv2.perspectiveTransform(np.array(src_pts, dtype=np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    err_cm = float(np.linalg.norm(proj - np.array(DST_POINTS_7PT, dtype=np.float32), axis=1).mean())
    if err_cm >= 20.0:
        return {
            "detected": False,
            "reason": f"Auto-detection fit error too high ({err_cm:.1f} cm) — switching to manual.",
        }

    print(f"[Auto-Calibrate] Locked 7 points cleanly (fit error: {err_cm:.1f} cm): {src_pts}", flush=True)
    return {
        "detected": True,
        "preset": "back_cutoff_7pt",
        "src_points": src_pts,
        "dst_points": DST_POINTS_7PT,
        "error_cm": round(err_cm, 1),
        "reason": "Auto-detected 7 court landmarks.",
    }