import cv2
import numpy as np
import os
from datetime import datetime

class SquashCourtMapper:
    def __init__(self, video_corners: list):
        self.width_px = 640
        self.height_px = 975
        self.short_line_y = 549
        self.service_box_size = 160
        self.y_front_mid = 420
        self.y_mid_back = 680
        self.center_x = 320
        self.t_Center = (320, 550)
        self.t_radius = 115

        self.dst_points = np.array([
            [0, 0],
            [self.width_px, 0],
            [self.width_px, self.height_px],
            [0, self.height_px]
        ], dtype=np.float32)

        self.update_corners(video_corners)

    def update_corners(self, video_corners: list):
        self.src_points = np.array(video_corners, dtype=np.float32)
        self.H_matrix, _ = cv2.findHomography(self.src_points, self.dst_points)
        self.H_inv = np.linalg.inv(self.H_matrix)
        pad_pts = np.array([
            [-70, -90],
            [self.width_px + 70, -90],
            [self.width_px + 70, self.height_px + 130],
            [-70, self.height_px + 130]
        ], dtype=np.float32).reshape(-1, 1, 2)
        self.court_poly_video = cv2.perspectiveTransform(pad_pts, self.H_inv).reshape(-1, 2).astype(np.int32)

    def is_on_court(self, video_x: float, video_y: float) -> bool:
        return cv2.pointPolygonTest(self.court_poly_video, (float(video_x), float(video_y)), False) >= 0

    def transform_point(self, video_x: float, video_y: float) -> tuple:
        pt = np.array([[[video_x, video_y]]], dtype=np.float32)
        trans = cv2.perspectiveTransform(pt, self.H_matrix)
        mx = int(np.clip(trans[0][0][0], 0, self.width_px - 1))
        my = int(np.clip(trans[0][0][1], 0, self.height_px - 1))
        return mx, my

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
        corners_vid = self.src_points.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [corners_vid], True, (0, 0, 220), 2)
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

        # Display the dashboard in a resizable window
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        #cv2.imshow(title, dashboard)
        cv2.waitKey(1)