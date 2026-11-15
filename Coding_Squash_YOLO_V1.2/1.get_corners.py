import cv2

points = []

def select_points(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(frame, f"{len(points)}", (x + 10, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Click 4 Court Corners", frame)
            
            if len(points) == 4:
                print("\nSuccess! Press any key in the image window to close.")
                print("Copy this array into your main.py file:")
                print("-" * 45)
                print("PSA_CAMERA_CORNERS = [")
                for p in points:
                    print(f"    {p},")
                print("]")

video_path = "C:/Users/user/Desktop/Coding Squash (YOLO)/vd3.mp4" 
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read video file.")
    exit()

print("Window opened. Click the 4 corners in this EXACT order:")
print("1. Front-Left, 2. Front-Right, 3. Back-Right, 4. Back-Left")

cv2.namedWindow("Click 4 Court Corners", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Click 4 Court Corners", select_points)
cv2.imshow("Click 4 Court Corners", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()