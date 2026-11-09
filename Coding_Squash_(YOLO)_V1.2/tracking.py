import cv2
import math
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment

class SquashPoseEngine:
    def __init__(self, model_name="yolov8m-pose.pt"):
        self.model = YOLO(model_name)

    def process(self, frame):
        # imgsz=960 and conf=0.18 allow YOLO to detect crouched players cut off by the scoreboard
        results = self.model(frame, verbose=False, classes=[0], conf=0.18, iou=0.5, imgsz=960)
        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            keypoints = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None else []
            return boxes, confs, keypoints
        return [], [], []

    def process_batch(self, frames: list):
        # Pass the entire list of frames to YOLO at once
        results = self.model(frames, verbose=False)
        batch_outputs = []
        
        for res in results:
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
            confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
            keypoints = res.keypoints.data.cpu().numpy() if res.keypoints is not None else []
            batch_outputs.append((boxes, confs, keypoints))
            
        return batch_outputs


class SquashTracker:
    def __init__(self):
        self.tracks = {
            0: {"center": None, "vel": (0.0, 0.0), "hist": None, "kpts": None, "box": None, "foot": None, "missed": 0},
            1: {"center": None, "vel": (0.0, 0.0), "hist": None, "kpts": None, "box": None, "foot": None, "missed": 0}
        }
        self.initialized = False

    def _extract_torso_hist(self, frame, box):
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        tx1, tx2 = max(0, int(x1 + 0.25 * w)), min(w_img, int(x1 + 0.75 * w))
        ty1, ty2 = max(0, int(y1 + 0.15 * h)), min(h_img, int(y1 + 0.50 * h))

        if tx2 <= tx1 or ty2 <= ty1:
            return None

        crop = frame[ty1:ty2, tx1:tx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _estimate_foot_point(self, box, kpts):
        """
        True Base-of-Support & Scoreboard Occlusion Estimator:
        1. Both ankles visible -> Midpoint of ankles (true center of support, no back-foot bias).
        2. Scoreboard blocks ankles -> Extrapolate downward from Hips (11,12) and Knees (13,14).
        3. Fallback -> Bottom-center of bounding box.
        """
        x1, y1, x2, y2 = box
        box_cx = (x1 + x2) / 2.0

        # Check Hip Center for horizontal Center-of-Mass stability
        hips_x, hips_y = [], []
        for idx in [11, 12]:
            if kpts[idx][2] > 0.25 and kpts[idx][0] > 1:
                hips_x.append(kpts[idx][0])
                hips_y.append(kpts[idx][1])
        com_x = float(np.mean(hips_x)) if hips_x else box_cx
        hip_y = float(np.mean(hips_y)) if hips_y else (y1 + 0.5 * (y2 - y1))

        # Check Ankles (15, 16)
        ankles_x, ankles_y = [], []
        for idx in [15, 16]:
            if kpts[idx][2] > 0.28 and kpts[idx][0] > 1 and kpts[idx][1] > 1:
                ankles_x.append(kpts[idx][0])
                ankles_y.append(kpts[idx][1])

        if len(ankles_y) == 2:
            # Blend ankle midpoint X (70%) with hip center-of-mass X (30%) for lunge stability
            foot_x = 0.7 * ((ankles_x[0] + ankles_x[1]) / 2.0) + 0.3 * com_x
            # Use average Y of both feet (with slight weight to lower foot) instead of raw max()
            foot_y = 0.6 * max(ankles_y) + 0.4 * min(ankles_y)
            return (foot_x, foot_y)
        elif len(ankles_y) == 1:
            foot_x = 0.5 * ankles_x[0] + 0.5 * com_x
            return (foot_x, ankles_y[0])

        # Scoreboard Occlusion Extrapolation: Use Knees (13, 14) + Hips if ankles are hidden
        knees_y = [kpts[idx][1] for idx in [13, 14] if kpts[idx][2] > 0.25 and kpts[idx][1] > 1]
        if knees_y and hips_y:
            knee_y = float(np.mean(knees_y))
            thigh_len = max(15.0, knee_y - hip_y)
            # Extrapolate shin length down from knee through the scoreboard banner
            est_foot_y = max(y2, knee_y + 0.95 * thigh_len)
            return (com_x, min(478.0, est_foot_y))

        return (com_x, y2 - 2.0)

    def update(self, frame, boxes, confs, keypoints, mapper):
        valid_dets = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            kpts = keypoints[i]
            foot_pt = self._estimate_foot_point(box, kpts)

            # Check if either the estimated foot OR the hip/box center is inside the court polygon
            if not (mapper.is_on_court(foot_pt[0], foot_pt[1]) or mapper.is_on_court(cx, y2)):
                continue

            hist = self._extract_torso_hist(frame, box)
            valid_dets.append({
                "center": (cx, cy),
                "box": box,
                "kpts": kpts,
                "foot": foot_pt,
                "hist": hist,
                "conf": confs[i]
            })

        if len(valid_dets) > 2:
            valid_dets.sort(key=lambda d: d["conf"], reverse=True)
            valid_dets = valid_dets[:2]

        # 1. INITIALIZATION
        if not self.initialized:
            if len(valid_dets) == 2:
                valid_dets.sort(key=lambda d: d["center"][0])
                for pid in [0, 1]:
                    self.tracks[pid].update({
                        "center": valid_dets[pid]["center"],
                        "vel": (0.0, 0.0),
                        "hist": valid_dets[pid]["hist"],
                        "kpts": valid_dets[pid]["kpts"],
                        "box": valid_dets[pid]["box"],
                        "foot": valid_dets[pid]["foot"],
                        "missed": 0
                    })
                self.initialized = True
            return self._get_active_outputs()

        # 2. PREDICT POSITIONS
        pred_centers = {}
        for pid in [0, 1]:
            c = self.tracks[pid]["center"]
            v = self.tracks[pid]["vel"]
            pred_centers[pid] = (c[0] + v[0], c[1] + v[1])

        # 3. COST MATRIX ASSIGNMENT
        if len(valid_dets) > 0:
            cost_matrix = np.full((2, len(valid_dets)), 9999.0)
            for pid in [0, 1]:
                for j, det in enumerate(valid_dets):
                    dist = math.hypot(
                        pred_centers[pid][0] - det["center"][0],
                        pred_centers[pid][1] - det["center"][1]
                    )
                    app_cost = 0.0
                    if self.tracks[pid]["hist"] is not None and det["hist"] is not None:
                        corr = cv2.compareHist(self.tracks[pid]["hist"], det["hist"], cv2.HISTCMP_CORREL)
                        app_cost = (1.0 - max(0.0, corr)) * 80.0

                    cost_matrix[pid, j] = dist + app_cost

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_pids = set()

            is_overlapping = (
                len(valid_dets) == 2 and
                math.hypot(valid_dets[0]["center"][0] - valid_dets[1]["center"][0],
                           valid_dets[0]["center"][1] - valid_dets[1]["center"][1]) < 65
            )

            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 300.0:
                    det = valid_dets[c]
                    old_c = self.tracks[r]["center"]
                    vx = max(-35.0, min(35.0, det["center"][0] - old_c[0]))
                    vy = max(-35.0, min(35.0, det["center"][1] - old_c[1]))

                    self.tracks[r]["vel"] = (0.5 * self.tracks[r]["vel"][0] + 0.5 * vx,
                                             0.5 * self.tracks[r]["vel"][1] + 0.5 * vy)
                    self.tracks[r]["center"] = det["center"]
                    self.tracks[r]["kpts"] = det["kpts"]
                    self.tracks[r]["box"] = det["box"]

                    # EMA Smoothing on the foot coordinate to remove keypoint jitter
                    old_f = self.tracks[r]["foot"]
                    new_f = det["foot"]
                    if old_f is not None:
                        self.tracks[r]["foot"] = (0.4 * old_f[0] + 0.6 * new_f[0],
                                                  0.4 * old_f[1] + 0.6 * new_f[1])
                    else:
                        self.tracks[r]["foot"] = new_f

                    self.tracks[r]["missed"] = 0

                    if not is_overlapping and det["hist"] is not None:
                        if self.tracks[r]["hist"] is None:
                            self.tracks[r]["hist"] = det["hist"]
                        else:
                            self.tracks[r]["hist"] = 0.9 * self.tracks[r]["hist"] + 0.1 * det["hist"]

                    matched_pids.add(r)

            # Coasting for players momentarily hidden behind the scoreboard or opponent
            for pid in [0, 1]:
                if pid not in matched_pids:
                    self._coast_track(pid)
        else:
            for pid in [0, 1]:
                self._coast_track(pid)

        return self._get_active_outputs()

    def _coast_track(self, pid):
        self.tracks[pid]["missed"] += 1
        vx, vy = self.tracks[pid]["vel"][0] * 0.65, self.tracks[pid]["vel"][1] * 0.65
        self.tracks[pid]["vel"] = (vx, vy)
        if self.tracks[pid]["center"] is not None:
            self.tracks[pid]["center"] = (self.tracks[pid]["center"][0] + vx,
                                          self.tracks[pid]["center"][1] + vy)
        if self.tracks[pid]["foot"] is not None:
            self.tracks[pid]["foot"] = (self.tracks[pid]["foot"][0] + vx,
                                        self.tracks[pid]["foot"][1] + vy)

    def _get_active_outputs(self):
        """Keeps track active for up to 4 missed frames (~0.25s) to bridge scoreboard/hinge occlusions."""
        out = {0: None, 1: None}
        for pid in [0, 1]:
            if self.initialized and self.tracks[pid]["missed"] <= 4:
                out[pid] = self.tracks[pid]
        return out