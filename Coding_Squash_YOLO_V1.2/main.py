import cv2
import json
import os
import csv
import threading
import queue
import time
from datetime import datetime, timezone, timedelta
from mapping import SquashCourtMapper, CourtHeatmapVisualizer
from tracking import SquashPoseEngine, SquashTracker
from kinematics import MatchDirector

# --- Configuration ---
VIDEO_PATH = r"C:\Users\user\Desktop\Coding_Squash_(YOLO)_V1.2\vvd2.mp4"
MODEL_PATH = "yolov8m-pose.pt"
OUTPUT_DIR = "/tmp/Outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
CORNERS_FILE = os.path.join(OUTPUT_DIR, "court_corners.json")

PROC_W, PROC_H = 640, 360

DEFAULT_CORNERS = [
    [272, 220], [577, 218], [668, 379], [180, 379]
]

COCO_CONNECTIONS = [
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16)
]

# --- ASYNCHRONOUS I/O THREADING ---
class AsyncVideoReader:
    def __init__(self, path, proc_w, proc_h, max_queue_size=128):
        self.cap = cv2.VideoCapture(path)
        self.proc_w = proc_w
        self.proc_h = proc_h
        self.q = queue.Queue(maxsize=max_queue_size)
        self.stopped = False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True

    def start(self):
        self.thread.start()
        return self

    def update(self):
        frame_idx = 0
        while not self.stopped:
            if not self.q.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stopped = True
                    break
                
                frame_idx += 1
                # The CPU thread handles the frame skipping automatically
                if frame_idx % 2 != 0:
                    continue
                    
                resized_frame = cv2.resize(frame, (self.proc_w, self.proc_h))
                timestamp_ms = int((frame_idx / self.fps) * 1000)
                
                # Push the pre-processed package to the GPU queue
                self.q.put((frame_idx, timestamp_ms, resized_frame))
            else:
                # Rest the CPU briefly if the queue is full
                time.sleep(0.01) 

    def more(self):
        return self.q.qsize() > 0 or not self.stopped

    def stop(self):
        self.stopped = True
        self.cap.release()


def calibrate_corners_interactively(first_frame):
    pts = []
    labels = ["1. Front-Left Floor Corner", "2. Front-Right Floor Corner",
              "3. Back-Right Floor Corner", "4. Back-Left Floor Corner"]

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow("Calibrate Court Corners", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibrate Court Corners", click_event)

    while True:
        disp = first_frame.copy()
        for i, pt in enumerate(pts):
            cv2.circle(disp, tuple(pt), 6, (0, 255, 0), -1)
            cv2.putText(disp, str(i + 1), (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if len(pts) < 4:
            prompt = f"Click {labels[len(pts)]}"
            cv2.putText(disp, prompt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        else:
            cv2.putText(disp, "Calibration Complete! Press ENTER to confirm or 'R' to redo.",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('r') or key == ord('R'):
            pts = []
        elif (key == 13 or key == 32) and len(pts) == 4:
            break

    cv2.destroyWindow("Calibrate Court Corners")
    with open(CORNERS_FILE, "w") as f:
        json.dump(pts, f)
    return pts


def draw_player(frame, track_info, color, p_name, velocity, zone_name):
    kpts = track_info["kpts"]
    box = track_info["box"]
    foot = track_info["foot"]

    for s_idx, e_idx in COCO_CONNECTIONS:
        if kpts[s_idx][2] > 0.25 and kpts[e_idx][2] > 0.25:
            sp = (int(kpts[s_idx][0]), int(kpts[s_idx][1]))
            ep = (int(kpts[e_idx][0]), int(kpts[e_idx][1]))
            cv2.line(frame, sp, ep, color, 2)
            cv2.circle(frame, sp, 4, color, -1)

    fx, fy = int(foot[0]), int(foot[1])
    cv2.circle(frame, (fx, fy), 6, color, -1)
    cv2.circle(frame, (fx, fy), 10, (255, 255, 255), 1)

    x1, y1, x2, y2 = [int(v) for v in box]
    label = f"{p_name} | {velocity:.1f}m/s | [{zone_name}]"
    cv2.putText(frame, label, (max(10, x1 - 10), max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)


def main(video_target=None, mode='B', recalibrate=False, player1="Player 1", player2="Player 2", custom_corners=None):
    print("*" * 50)
    print("SQUASH ANALYTICS V1.3 - MULTITHREADED ENGINE")
    print("*" * 50)

    # 1. DISPLAY MODE
    choice = 'B' 
    SHOW_VIDEO = (choice == 'A')

    # 2. VIDEO INITIALIZATION
    # Fall back to your global VIDEO_PATH if video_target isn't provided by the API
    current_video_path = video_target if video_target else VIDEO_PATH
    
    # Synchronous Initialization for calibration
    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video at {current_video_path}")
        return

    ret, first_frame = cap.read()
    if not ret:
        return
    first_frame_resized = cv2.resize(first_frame, (PROC_W, PROC_H))
    cap.release()

    # LOAD CORNERS (UPDATED FOR STREAMLIT)
    if custom_corners:
        import json
        corners = json.loads(custom_corners)
        print(f"Using Custom Corners from Streamlit: {corners}")
    else:
        corners = DEFAULT_CORNERS
        if os.path.exists(CORNERS_FILE):
            with open(CORNERS_FILE, "r") as f:
                corners = json.load(f)

    # 3. CORNER CALIBRATION
    if recalibrate:
        corners = calibrate_corners_interactively(first_frame_resized)
        with open(CORNERS_FILE, "w") as f:
            json.dump(corners, f)

    mapper = SquashCourtMapper(corners)
    pose_engine = SquashPoseEngine(MODEL_PATH)
    
    # RUN FIRST-FRAME ASSIGNMENT
    print("\n[Detecting players inside the court for the first frame...]")
    boxes = pose_engine.process(first_frame_resized)
    
    player_boxes = []
    import numpy as np # Ensure numpy is imported
    
    for v in boxes:
        v_flat = np.array(v).flatten().tolist()
        
        # Add a check to ensure the box has at least 4 coordinate values (x1, y1, x2, y2)
        if len(v_flat) >= 4:
            cx = int((v_flat[0] + v_flat[2]) / 2.0)
            cy = int(v_flat[3])
            is_on_court = mapper.is_on_court(cx, cy)
            
            if is_on_court:
                player_boxes.append(v_flat[:4])
            
    if len(player_boxes) >= 2:
            # Safely extract floats for sorting
            player_boxes.sort(key=lambda b: (float(np.array(b).flatten()[0]) + float(np.array(b).flatten()[2])) / 2.0)
            disp = first_frame_resized.copy()
            
            # LEFT PLAYER
            pb0_flat = np.array(player_boxes[0]).flatten().tolist()
            x1, y1, x2, y2 = [int(val) for val in pb0_flat[:4]]
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(disp, "[LEFT PLAYER]", (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # RIGHT PLAYER
            pb1_flat = np.array(player_boxes[1]).flatten().tolist()
            x1, y1, x2, y2 = [int(val) for val in pb1_flat[:4]]
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 165, 255), 3)
            cv2.putText(disp, "[RIGHT PLAYER]", (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            
            print(f"\n[WARNING] Found {len(player_boxes)} players on court in the first frame. Using default names.")
    
    # 4. PLAYER NAMES
    p1_name = player1
    p2_name = player2

    # --- INITIALIZE SESSION DIRECTORY EARLY FOR VIDEO WRITER ---
    my_tz = timezone(timedelta(hours=8))
    timestamp_str = datetime.now(my_tz).strftime("%Y%m%d_%H%M%S")
    session_folder = f"{p1_name}_{p2_name}_{timestamp_str}".replace(" ", "_")
    session_dir = os.path.join(OUTPUT_DIR, session_folder)
    os.makedirs(session_dir, exist_ok=True)

    # --- INITIALIZE DEBUG VIDEO WRITER ---
    debug_video_path = os.path.join(session_dir, f"Debug_Tracked_{timestamp_str}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out = cv2.VideoWriter(debug_video_path, fourcc, 30.0, (PROC_W, PROC_H))

    # 5. PROCEED TO ASYNC MULTITHREADED TRACKING
    tracker = SquashTracker()
    match_director = MatchDirector()

    p1_heatmap_data, p2_heatmap_data = [], []
    csv_log = [] 
    p1_detected_frames, p2_detected_frames, processed_frames = 0, 0, 0

    # ALWAYS draw the players on the frame for the debug video
    if p1_track is not None:
        draw_player(current_frame, p1_track, (0, 255, 0), p1_name, p1_stats['velocity'], p1_zone)
    if p2_track is not None:
        draw_player(current_frame, p2_track, (0, 165, 255), p2_name, p2_stats['velocity'], p2_zone)

    # Write the fully drawn frame to the MP4 file
    if video_out is not None:
        video_out.write(current_frame)

    # Only pop up the CV2 window if running locally
    if SHOW_VIDEO:
        cv2.imshow("Squash Analytics V1 - Live Tracker", current_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            video_stream.stop()
            break

    # Initialize the background thread
    print("\nStarting multithreaded I/O background worker...")
    video_stream = AsyncVideoReader(current_video_path, PROC_W, PROC_H).start()
    time.sleep(2.0) # Allow the background thread to fill the frame queue
    
    BATCH_SIZE = 8
    frame_buffer, timestamp_buffer, idx_buffer = [], [], []
    p1_stats = {'distance': 0.0, 'top_speed': 0.0, 'velocity': 0.0}
    p2_stats = {'distance': 0.0, 'top_speed': 0.0, 'velocity': 0.0}

    while video_stream.more() or len(frame_buffer) > 0:
        
        # Ingest frames from the queue up to the BATCH_SIZE limit
        while len(frame_buffer) < BATCH_SIZE and video_stream.more():
            try:
                f_idx, ts_ms, frm = video_stream.q.get(timeout=0.05)
                frame_buffer.append(frm)
                timestamp_buffer.append(ts_ms)
                idx_buffer.append(f_idx)
            except queue.Empty:
                pass
                
        if len(frame_buffer) == 0:
            break
            
        # Send the entire packed batch directly to the GPU
        batch_results = pose_engine.process_batch(frame_buffer)
        
        for i in range(len(frame_buffer)):
            processed_frames += 1
            current_frame = frame_buffer[i]
            current_timestamp = timestamp_buffer[i]
            current_time_s = current_timestamp / 1000.0
            current_idx = idx_buffer[i]
            boxes, confs, keypoints = batch_results[i]

            if not SHOW_VIDEO and processed_frames % 25 == 0:
                print(f"Batch Threading Progress: Processing frame {current_idx}/{video_stream.total_frames}")

            active_tracks = tracker.update(current_frame, boxes, confs, keypoints, mapper)

            if SHOW_VIDEO:
                mapper.draw_zones_on_video(current_frame)

            p1_track, p2_track = active_tracks.get(0), active_tracks.get(1)
            p1_pos, p2_pos = None, None
            p1_zone, p2_zone = "", ""

            if p1_track is not None:
                p1_detected_frames += 1
                p1_pos = mapper.transform_point(p1_track["foot"][0], p1_track["foot"][1])
                p1_zone = mapper.get_zone_name(p1_pos[0], p1_pos[1])

            if p2_track is not None:
                p2_detected_frames += 1
                p2_pos = mapper.transform_point(p2_track["foot"][0], p2_track["foot"][1])
                p2_zone = mapper.get_zone_name(p2_pos[0], p2_pos[1])

            p1_stats, p2_stats = match_director.analyze(current_timestamp, p1_pos, p2_pos)
            
            # Kinematics & Micro-Idle Heatmap Filter
            if p1_pos is not None and p1_stats['velocity'] > 0.15:
                if p1_heatmap_data:
                    prev_x, prev_y = p1_heatmap_data[-1]
                    if abs(p1_pos[0] - prev_x) + abs(p1_pos[1] - prev_y) < 180:
                        p1_heatmap_data.append(((prev_x + p1_pos[0]) // 2, (prev_y + p1_pos[1]) // 2))
                p1_heatmap_data.append(p1_pos)

            if p2_pos is not None and p2_stats['velocity'] > 0.15:
                if p2_heatmap_data:
                    prev_x, prev_y = p2_heatmap_data[-1]
                    if abs(p2_pos[0] - prev_x) + abs(p2_pos[1] - prev_y) < 180:
                        p2_heatmap_data.append(((prev_x + p2_pos[0]) // 2, (prev_y + p2_pos[1]) // 2))
                p2_heatmap_data.append(p2_pos)

            csv_log.append([
                current_idx, round(current_time_s, 2),
                p1_pos[0] if p1_pos else "", p1_pos[1] if p1_pos else "",
                round(p1_stats['velocity'], 2), p1_zone,
                p2_pos[0] if p2_pos else "", p2_pos[1] if p2_pos else "",
                round(p2_stats['velocity'], 2), p2_zone
            ])

            # ALWAYS draw the players on the frame for the debug video
            if p1_track is not None:
                draw_player(current_frame, p1_track, (0, 255, 0), p1_name, p1_stats['velocity'], p1_zone)
            if p2_track is not None:
                draw_player(current_frame, p2_track, (0, 165, 255), p2_name, p2_stats['velocity'], p2_zone)

            # Write the fully drawn frame to the MP4 file
            if video_out is not None:
                video_out.write(current_frame)

            # Only pop up the CV2 window if running locally
            if SHOW_VIDEO:
                cv2.imshow("Squash Analytics V1 - Live Tracker", current_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    video_stream.stop()
                    break

        frame_buffer.clear()
        timestamp_buffer.clear()
        idx_buffer.clear()

    video_stream.stop()

    p1_acc = (p1_detected_frames / processed_frames) * 100 if processed_frames > 0 else 0
    p2_acc = (p2_detected_frames / processed_frames) * 100 if processed_frames > 0 else 0

    print("\n" + "=" * 50)
    print("             FINAL MATCH TRACKING SUMMARY")
    print("=" * 50)
    print(f" {p1_name} (Green)  - Tracking Uptime: {p1_acc:.1f}% | Dist: {p1_stats['distance']:.1f}m | Top Speed: {p1_stats['top_speed']:.1f}m/s")
    print(f" {p2_name} (Orange) - Tracking Uptime: {p2_acc:.1f}% | Dist: {p2_stats['distance']:.1f}m | Top Speed: {p2_stats['top_speed']:.1f}m/s")
    print("=" * 50)
    
    # Force GMT+8 timezone for the timestamps
    my_tz = timezone(timedelta(hours=8))
    timestamp_str = datetime.now(my_tz).strftime("%Y%m%d_%H%M%S")
    session_folder = f"{p1_name}_{p2_name}_{timestamp_str}".replace(" ", "_")
    session_dir = os.path.join(OUTPUT_DIR, session_folder)
    os.makedirs(session_dir, exist_ok=True)
    
    csv_filename = f"Match_Data_{timestamp_str}.csv"
    csv_path = os.path.join(session_dir, csv_filename)
    
    # Release the debug video file so it saves properly
    if video_out is not None:
        video_out.release()
        print(f"SUCCESS: Exported Debug Video to '{debug_video_path}'")

    csv_filename = f"Match_Data_{timestamp_str}.csv"
    csv_path = os.path.join(session_dir, csv_filename)

    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Time(s)", 
                        f"{p1_name}_X", f"{p1_name}_Y", f"{p1_name}_Vel(m/s)", f"{p1_name}_Zone",
                        f"{p2_name}_X", f"{p2_name}_Y", f"{p2_name}_Vel(m/s)", f"{p2_name}_Zone"])
        writer.writerows(csv_log)
    print(f"SUCCESS: Exported raw data to '{csv_path}'")

    print(f"\nGenerating 7-Zone Dashboards inside '{session_folder}'...")
    visualizer = CourtHeatmapVisualizer(mapper, session_dir)
    
    visualizer.generate_heatmap(p1_heatmap_data, f"{p1_name} - Dashboard", p1_stats, p1_acc)
    visualizer.generate_heatmap(p2_heatmap_data, f"{p2_name} - Dashboard", p2_stats, p2_acc)
    
    print("Done! Press any key on the dashboard windows to close them.")

if __name__ == "__main__":
    main()