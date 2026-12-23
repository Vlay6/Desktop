import os
import cv2

video_path = r"c:\Users\user\Downloads\dji_export_20261212_124824_0.f_compose_0.mov"
print("File exists:", os.path.exists(video_path))

cap = cv2.VideoCapture(video_path)
print("Opened:", cap.isOpened())

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
ret, frame = cap.read()
cap.release()

print(f"Video: {w}x{h} @ {fps:.2f} fps, read_ok={ret}")
if ret:
    cv2.imwrite("cv2_frame0_check.jpg", cv2.resize(frame, (640, 360)))