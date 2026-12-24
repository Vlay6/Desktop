import cv2
import numpy as np
import os
from datetime import datetime

CALIBRATION_PRESETS = {
    "full_court_5pt": [
        [0, 0], [640, 0], [640, 975], [0, 975], [320, 549]
    ],
    "back_cutoff_5pt": [
        [0, 0], [640, 0], [640, 549], [0, 549], [320, 549]
    ],
    "back_cutoff_7pt": [
        [0, 0], [640, 0], [640, 549], [0, 549], [320, 549], [640, 709], [0, 709]
    ],
    "front_wall_4pt": [
        [0, 0], [640, 0], [640, 457], [0, 457]
    ],
}

FRONT_WALL_WIDTH_CM = 640.0
FRONT_WALL_OUT_LINE_CM = 457.0
FRONT_WALL_TIN_HEIGHT_CM = 48.0
FRONT_WALL_SERVICE_LINE_CM = 178.0

FRONT_WALL_DST_POINTS = np.array([
    [0.0, 0.0],
    [FRONT_WALL_WIDTH_CM, 0.0],
    [FRONT_WALL_WIDTH_CM, FRONT_WALL_OUT_LINE_CM],
    [0.0, FRONT_WALL_OUT_LINE_CM],
], dtype=np.float32)


class SquashFrontWallMapper:
    """Solves homography on the vertical front wall (640 cm wide x 457 cm out-line, 48 cm tin height).

    Supports:
      - 2 top pins [top_left, top_right] combined with 2 bottom floor pins [bottom_left, bottom_right]
      - 4 full front-wall corners [bottom_left, bottom_right, top_right, top_left]
    """

    def __init__(self, wall_corners: list, dst_points: list = None, floor_corners: list = None):
        self.width_cm = FRONT_WALL_WIDTH_CM
        self.height_cm = FRONT_WALL_OUT_LINE_CM
        self.tin_height_cm = FRONT_WALL_TIN_HEIGHT_CM
        self.service_line_cm = FRONT_WALL_SERVICE_LINE_CM
        self.reprojection_error_cm = 0.0

        self.update_corners(wall_corners, dst_points=dst_points, floor_corners=floor_corners)

    def update_corners(self, wall_corners: list, dst_points: list = None, floor_corners: list = None):
        if len(wall_corners) == 2:
            if floor_corners is None or len(floor_corners) < 2:
                raise ValueError(
                    "Solving 2-pin front-wall calibration requires 2 floor corners [bottom_left, bottom_right]."
                )
            bl, br = floor_corners[0], floor_corners[1]
            tl, tr = wall_corners[0], wall_corners[1]
            src_list = [bl, br, tr, tl]
        elif len(wall_corners) == 4:
            src_list = wall_corners
        else:
            raise ValueError(f"Expected 2 or 4 front wall corners, got {len(wall_corners)}")

        self.src_points = np.array(src_list, dtype=np.float32)

        if dst_points is not None and len(dst_points) == len(self.src_points):
            self.dst_points = np.array(dst_points, dtype=np.float32)
        else:
            self.dst_points = FRONT_WALL_DST_POINTS.copy()

        # Rule 4: Always use cv2.findHomography(..., method=0)
        self.H_matrix, _ = cv2.findHomography(self.src_points, self.dst_points, method=0)
        self.H_inv = np.linalg.inv(self.H_matrix)

        projected = cv2.perspectiveTransform(
            self.src_points.reshape(-1, 1, 2), self.H_matrix
        ).reshape(-1, 2)
        self.reprojection_error_cm = float(np.linalg.norm(projected - self.dst_points, axis=1).mean())
        print(
            f"[Front-Wall Homography] Solved with {len(self.src_points)} points | "
            f"Avg reprojection error: {self.reprojection_error_cm:.1f} cm",
            flush=True,
        )

    def transform_point_raw(self, video_x: float, video_y: float) -> tuple:
        """Returns unclipped (x, y) in front-wall centimeters."""
        pt = np.array([[[video_x, video_y]]], dtype=np.float32)
        trans = cv2.perspectiveTransform(pt, self.H_matrix)
        return float(trans[0][0][0]), float(trans[0][0][1])

    def transform_point(self, video_x: float, video_y: float) -> tuple:
        return self.transform_point_raw(video_x, video_y)

    def map_to_video(self, wall_pts: list) -> np.ndarray:
        pts = np.array([wall_pts], dtype=np.float32)
        trans = cv2.perspectiveTransform(pts, self.H_inv)
        return trans[0].astype(np.int32)

    def is_valid_wall_point(self, fx: float, fy: float, margin: float = 25.0) -> bool:
        """True if point is reasonably close to the front wall bounds."""
        return (-margin <= fx <= self.width_cm + margin) and (-margin <= fy <= self.height_cm + margin)

    def is_in_tin(self, fx: float, fy: float) -> bool:
        """True if front-wall impact hits the tin (height < 48 cm)."""
        return (0.0 <= fx <= self.width_cm) and (0.0 <= fy < self.tin_height_cm)

    def is_in_play(self, fx: float, fy: float) -> bool:
        """True if impact is above the tin (>= 48 cm) and below the top out-line (<= 457 cm)."""
        return (0.0 <= fx <= self.width_cm) and (self.tin_height_cm <= fy <= self.height_cm)

    def is_out(self, fx: float, fy: float) -> bool:
        """True if hit is out (above 457 cm out-line, in tin < 48 cm, or outside side walls)."""
        return not self.is_in_play(fx, fy)

    def draw_on_video(self, frame: np.ndarray, color=(0, 200, 255)):
        """Draw projected front-wall outline, service line, and tin line on video frame."""
        outline = self.map_to_video([
            (0, 0), (self.width_cm, 0), (self.width_cm, self.height_cm), (0, self.height_cm)
        ]).reshape((-1, 1, 2))
        cv2.polylines(frame, [outline], True, color, 2)

        tin_line = self.map_to_video([(0, self.tin_height_cm), (self.width_cm, self.tin_height_cm)])
        cv2.line(frame, tuple(tin_line[0]), tuple(tin_line[1]), (0, 0, 255), 2)

        service_line = self.map_to_video([(0, self.service_line_cm), (self.width_cm, self.service_line_cm)])
        cv2.line(frame, tuple(service_line[0]), tuple(service_line[1]), (0, 255, 255), 2)


FrontWallMapper = SquashFrontWallMapper


class SquashCourtMapper:
    def __init__(
        self,
        video_corners: list,
        dst_points: list = None,
        front_wall_corners: list = None,
        front_wall_dst: list = None,
    ):
        self.width_px = 640
        self.height_px = 975
        self.short_line_y = 549
        self.service_box_size = 160
        self.y_front_mid = 420
        self.y_mid_back = 680
        self.center_x = 320
        self.t_Center = (320, 550)
        self.t_radius = 115
        self.reprojection_error_cm = 0.0

        self.front_wall_mapper = None
        self.front_wall_H = None
        self.front_wall_H_inv = None
        self.front_wall_reprojection_error_cm = 0.0
        self.has_front_wall = False
        self.front_wall_width = FRONT_WALL_WIDTH_CM
        self.front_wall_height = FRONT_WALL_OUT_LINE_CM
        self.tin_height = FRONT_WALL_TIN_HEIGHT_CM

        self.default_dst_points = np.array([
            [0, 0],
            [self.width_px, 0],
            [self.width_px, self.height_px],
            [0, self.height_px]
        ], dtype=np.float32)

        self.update_corners(video_corners, dst_points=dst_points)
        if front_wall_corners is not None:
            self.update_front_wall(front_wall_corners, dst_points=front_wall_dst)

    def update_corners(self, video_corners: list, dst_points: list = None):
        self.src_points = np.array(video_corners, dtype=np.float32)
        if dst_points is not None and len(dst_points) == len(video_corners):
            self.dst_points = np.array(dst_points, dtype=np.float32)
        elif len(video_corners) == 5:
            self.dst_points = np.array(CALIBRATION_PRESETS["full_court_5pt"], dtype=np.float32)
        elif len(video_corners) == 7:
            self.dst_points = np.array(CALIBRATION_PRESETS["back_cutoff_7pt"], dtype=np.float32)
        else:
            self.dst_points = self.default_dst_points.copy()

        # method=0 (plain least-squares) prevents RANSAC from dropping a real manual corner
        self.H_matrix, _ = cv2.findHomography(self.src_points, self.dst_points, method=0)
        self.H_inv = np.linalg.inv(self.H_matrix)

        # Calculate average reprojection fit error in cm (1 px == 1 cm on 640x975 grid)
        projected = cv2.perspectiveTransform(
            self.src_points.reshape(-1, 1, 2), self.H_matrix
        ).reshape(-1, 2)
        self.reprojection_error_cm = float(np.linalg.norm(projected - self.dst_points, axis=1).mean())
        print(
            f"[Homography] Solved with {len(self.src_points)} points | "
            f"Avg reprojection error: {self.reprojection_error_cm:.1f} cm",
            flush=True,
        )

        pad_pts = np.array([
            [-70, -90],
            [self.width_px + 70, -90],
            [self.width_px + 70, self.height_px + 130],
            [-70, self.height_px + 130]
        ], dtype=np.float32).reshape(-1, 1, 2)
        self.court_poly_video = cv2.perspectiveTransform(pad_pts, self.H_inv).reshape(-1, 2).astype(np.int32)

    def update_front_wall(self, front_wall_corners: list, dst_points: list = None):
        """Calibrates vertical front wall using 2 top pins + 2 floor seam corners, or 4 explicit corners."""
        floor_front = [self.src_points[0], self.src_points[1]]
        self.front_wall_mapper = SquashFrontWallMapper(
            front_wall_corners,
            dst_points=dst_points,
            floor_corners=floor_front,
        )
        self.front_wall_H = self.front_wall_mapper.H_matrix
        self.front_wall_H_inv = self.front_wall_mapper.H_inv
        self.front_wall_reprojection_error_cm = self.front_wall_mapper.reprojection_error_cm
        self.has_front_wall = True

    def transform_point_front_wall(self, video_x: float, video_y: float) -> tuple:
        """Returns (x, y) in front-wall centimeters."""
        if self.front_wall_mapper is None:
            raise RuntimeError("Front-wall calibration has not been set.")
        return self.front_wall_mapper.transform_point_raw(video_x, video_y)

    def draw_front_wall_on_video(self, frame: np.ndarray):
        """Draw projected front-wall wireframe onto frame."""
        if self.front_wall_mapper is not None:
            self.front_wall_mapper.draw_on_video(frame)

    def is_on_court(self, video_x: float, video_y: float) -> bool:
        return cv2.pointPolygonTest(self.court_poly_video, (float(video_x), float(video_y)), False) >= 0

    def transform_point_raw(self, video_x: float, video_y: float) -> tuple:
        """Returns unclipped (x, y) in court centimeters so out-of-bounds points can be detected."""
        pt = np.array([[[video_x, video_y]]], dtype=np.float32)
        trans = cv2.perspectiveTransform(pt, self.H_matrix)
        return float(trans[0][0][0]), float(trans[0][0][1])

    def is_valid_map_point(self, mx: float, my: float, margin: float = 35.0) -> bool:
        """True if point is inside the court (allowing a 35 cm ankle/wall tolerance)."""
        return (-margin <= mx <= self.width_px + margin) and (-margin <= my <= self.height_px + margin)

    def clip_to_court(self, mx: float, my: float) -> tuple:
        return (
            int(np.clip(mx, 0, self.width_px - 1)),
            int(np.clip(my, 0, self.height_px - 1)),
        )

    def transform_point(self, video_x: float, video_y: float) -> tuple:
        """Backward-compatible helper (kept safe for tracking.py)."""
        mx, my = self.transform_point_raw(video_x, video_y)
        return self.clip_to_court(mx, my)

    def map_to_video(self, map_pts: list) -> np.ndarray:
        pts = np.array([map_pts], dtype=np.float32)
        trans = cv2.perspectiveTransform(pts, self.H_inv)
        return trans[0].astype(np.int32)

    def get_zone_name(self, map_x: int, map_y: int) -> str:
        if np.hypot(map_x - self.t_Center[0], map_y - self.t_Center[1]) <= self.t_radius:
            return "T"
        if map_y < self.y_front_mid:
            return "FL" if map_x < self.center_x else "FR"
        if map_y <= self.y_mid_back:
            return "ML" if map_x < self.center_x else "MR"
        return "BL" if map_x < self.center_x else "BR"

    def draw_zones_on_video(self, frame: np.ndarray):
        overlay = frame.copy()
        court_outline = self.map_to_video([
            (0, 0), (self.width_px, 0), (self.width_px, self.height_px), (0, self.height_px)
        ]).reshape((-1, 1, 2))
        cv2.polylines(overlay, [court_outline], True, (0, 0, 220), 2)

        # Draw projected short line and service boxes in yellow so debug video verifies alignment
        sl = self.map_to_video([(0, self.short_line_y), (self.width_px, self.short_line_y)])
        cv2.line(overlay, tuple(sl[0]), tuple(sl[1]), (0, 255, 255), 2)
        sb_l = self.map_to_video([
            (0, self.short_line_y), (self.service_box_size, self.short_line_y),
            (self.service_box_size, self.short_line_y + self.service_box_size),
            (0, self.short_line_y + self.service_box_size),
        ]).reshape((-1, 1, 2))
        sb_r = self.map_to_video([
            (self.width_px - self.service_box_size, self.short_line_y), (self.width_px, self.short_line_y),
            (self.width_px, self.short_line_y + self.service_box_size),
            (self.width_px - self.service_box_size, self.short_line_y + self.service_box_size),
        ]).reshape((-1, 1, 2))
        cv2.polylines(overlay, [sb_l, sb_r], True, (0, 255, 255), 1)        
        l1 = self.map_to_video([(0, self.y_front_mid), (self.width_px, self.y_front_mid)])
        l2 = self.map_to_video([(0, self.y_mid_back), (self.width_px, self.y_mid_back)])
        cv2.line(overlay, tuple(l1[0]), tuple(l1[1]), (0, 0, 0), 2)
        cv2.line(overlay, tuple(l2[0]), tuple(l2[1]), (0, 0, 0), 2)
        v1 = self.map_to_video([(self.center_x, 0), (self.center_x, self.t_Center[1] - self.t_radius)])
        v2 = self.map_to_video([(self.center_x, self.t_Center[1] + self.t_radius), (self.center_x, self.height_px)])
        cv2.line(overlay, tuple(v1[0]), tuple(v1[1]), (0, 0, 0), 2)
        cv2.line(overlay, tuple(v2[0]), tuple(v2[1]), (0, 0, 0), 2)
        angles = np.linspace(0, 2 * np.pi, 36)
        circle_2d = [(self.t_Center[0] + self.t_radius * np.cos(a),
                      self.t_Center[1] + self.t_radius * np.sin(a)) for a in angles]
        circle_vid = self.map_to_video(circle_2d).reshape((-1, 1, 2))
        cv2.polylines(overlay, [circle_vid], True, (0, 0, 0), 2)
        if self.has_front_wall:
            self.draw_front_wall_on_video(overlay)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)


class CourtHeatmapVisualizer:
    def __init__(self, mapper: SquashCourtMapper, output_dir: str = "."):
        self.mapper = mapper
        self.width = mapper.width_px
        self.height = mapper.height_px
        self.output_dir = output_dir

    def _draw_schematic(self, zone_percentages: dict = None):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = (190, 215, 235)  
        red, faint_red, black = (0, 0, 200), (150, 165, 215), (0, 0, 0)

        sy = self.mapper.short_line_y
        bs = self.mapper.service_box_size
        cv2.line(img, (0, sy), (self.width, sy), faint_red, 2)
        cv2.line(img, (self.mapper.center_x, sy), (self.mapper.center_x, self.height), faint_red, 2)
        cv2.rectangle(img, (0, sy), (bs, sy + bs), faint_red, 2)
        cv2.rectangle(img, (self.width - bs, sy), (self.width, sy + bs), faint_red, 2)

        cx, y1, y2 = self.mapper.center_x, self.mapper.y_front_mid, self.mapper.y_mid_back
        tc, tr = self.mapper.t_Center, self.mapper.t_radius

        cv2.line(img, (0, y1), (self.width, y1), black, 4)
        cv2.line(img, (0, y2), (self.width, y2), black, 4)
        cv2.line(img, (cx, 0), (cx, tc[1] - tr), black, 4)
        cv2.line(img, (cx, tc[1] + tr), (cx, self.height), black, 4)
        cv2.circle(img, tc, tr, black, 4)
        cv2.rectangle(img, (0, 0), (self.width - 1, self.height - 1), red, 6)

        # Heatmap specific Zone Labels & Percentages overlaid on the court image
        label_positions = {
            "FL": (110, 210), "FR": (430, 210),
            "ML": (55, 555),  "T":  (295, 555), "MR": (495, 555),
            "BL": (110, 830), "BR": (430, 830)
        }
        font = cv2.FONT_HERSHEY_SIMPLEX
        for z_name, (lx, ly) in label_positions.items():
            cv2.putText(img, z_name, (lx, ly), font, 1.8, black, 4)
            if zone_percentages and z_name in zone_percentages:
                pct_text = f"{zone_percentages[z_name]:.1f}%"
                cv2.putText(img, pct_text, (lx - 5, ly + 40), font, 0.85, (40, 40, 40), 2)
        return img

    def generate_heatmap(self, player_data: list, title: str, stats: dict, uptime: float):
        if not player_data:
            print(f"[WARNING] No tracking data collected for {title}.")
            return

        zone_counts = {z: 0 for z in ["FL", "FR", "ML", "T", "MR", "BL", "BR"]}
        for x, y in player_data:
            z = self.mapper.get_zone_name(x, y)
            zone_counts[z] += 1

        total_pts = len(player_data)
        zone_pcts = {z: (count / total_pts) * 100.0 for z, count in zone_counts.items()}

        base_img = self._draw_schematic(zone_pcts)

        x_coords = [p[0] for p in player_data]
        y_coords = [p[1] for p in player_data]

        heatmap, _, _ = np.histogram2d(
            y_coords, x_coords,
            bins=[97, 64],
            range=[[0, self.height], [0, self.width]]
        )
        heatmap_blurred = cv2.GaussianBlur(heatmap, (9, 9), 0)

        max_val = np.max(heatmap_blurred)
        if max_val > 0:
            heatmap_scaled = np.power(heatmap_blurred / max_val, 0.65)
            heatmap_norm = np.uint8(255 * heatmap_scaled)
        else:
            heatmap_norm = np.zeros_like(heatmap_blurred, dtype=np.uint8)

        heatmap_resized = cv2.resize(heatmap_norm, (self.width, self.height), interpolation=cv2.INTER_CUBIC)
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

        alpha = (heatmap_resized.astype(np.float32) / 255.0) * 0.75
        alpha = np.where(heatmap_resized < 12, 0.0, alpha)[..., np.newaxis]
        overlay = (heatmap_color.astype(np.float32) * alpha + base_img.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

        cx, y1, y2 = self.mapper.center_x, self.mapper.y_front_mid, self.mapper.y_mid_back
        tc, tr = self.mapper.t_Center, self.mapper.t_radius
        cv2.line(overlay, (0, y1), (self.width, y1), (0, 0, 0), 3)
        cv2.line(overlay, (0, y2), (self.width, y2), (0, 0, 0), 3)
        cv2.line(overlay, (cx, 0), (cx, tc[1] - tr), (0, 0, 0), 3)
        cv2.line(overlay, (cx, tc[1] + tr), (cx, self.height), (0, 0, 0), 3)
        cv2.circle(overlay, tc, tr, (0, 0, 0), 3)

        # ---------------------------------------------------------
        # SPLIT-SCREEN DASHBOARD CREATION (Left: Stats, Right: Heatmap)
        # ---------------------------------------------------------
        dashboard = np.zeros((self.height, self.width * 2, 3), dtype=np.uint8)
        dashboard[:] = (30, 32, 36) 

        # Insert Heatmap on the right half
        dashboard[:, self.width:] = overlay

        # Write text metrics on the left half
        cv2.putText(dashboard, f"{title.upper()} SUMMARY", (45, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.line(dashboard, (45, 120), (self.width - 45, 120), (100, 100, 100), 2)

        cv2.putText(dashboard, f"Tracking Uptime: {uptime:.1f}%", (45, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 220, 255), 2)
        cv2.putText(dashboard, f"Total Distance:  {stats.get('distance', 0):.1f} m", (45, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 220, 255), 2)
        cv2.putText(dashboard, f"Top Speed:       {stats.get('top_speed', 0):.1f} m/s", (45, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 220, 255), 2)

        # Calculate new aggregated positioning metrics
        t_control = zone_pcts.get("T", 0.0)
        front_court = zone_pcts.get("FL", 0.0) + zone_pcts.get("FR", 0.0)
        mid_court = zone_pcts.get("ML", 0.0) + zone_pcts.get("T", 0.0) + zone_pcts.get("MR", 0.0)
        back_court = zone_pcts.get("BL", 0.0) + zone_pcts.get("BR", 0.0)
        
        left_side = zone_pcts.get("FL", 0.0) + zone_pcts.get("ML", 0.0) + zone_pcts.get("BL", 0.0)
        right_side = zone_pcts.get("FR", 0.0) + zone_pcts.get("MR", 0.0) + zone_pcts.get("BR", 0.0)

        # Output COURT POSITIONING summary
        cv2.putText(dashboard, "COURT POSITIONING:", (45, 480), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        
        cv2.putText(dashboard, f"- T-Control Dominance: {t_control:.1f}%", (45, 550), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 255, 100), 2)
        cv2.putText(dashboard, f"- Front Court:         {front_court:.1f}%", (45, 610), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
        cv2.putText(dashboard, f"- Mid Court:           {mid_court:.1f}%", (45, 670), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
        cv2.putText(dashboard, f"- Back Court:          {back_court:.1f}%", (45, 730), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
        
        cv2.putText(dashboard, "SIDE BIAS:", (45, 830), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(dashboard, f"- Left Side:           {left_side:.1f}%", (45, 890), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
        cv2.putText(dashboard, f"- Right Side:          {right_side:.1f}%", (45, 950), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)

        # Save the combined dashboard image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{title.replace(' ', '_')}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        
        cv2.imwrite(filepath, dashboard)
        print(f"SUCCESS: Saved '{filepath}'")
