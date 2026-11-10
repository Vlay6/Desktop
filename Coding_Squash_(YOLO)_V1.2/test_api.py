import requests
import os

# Set the URL of your local FastAPI server
url = "http://127.0.0.1:8000/process-video/"

# Replace with the path to a test video file on your computer
video_path = r"C:\Users\user\Desktop\Coding_Squash_(YOLO)_V1.2\vvd2.mp4"

try:
    with open(video_path, "rb") as f:
        files = {"file": (video_path, f, "video/mp4")}
        print(f"Sending {video_path} to {url}...")
        response = requests.post(url, files=files)
        
    print(f"Status Code: {response.status_code}")
    print("Response JSON:")
    print(response.json())
except Exception as e:
    print(f"An error occurred: {e}")