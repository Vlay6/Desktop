import streamlit as st
import requests
import pandas as pd
import time
import cv2
import tempfile
import json
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

API_URL = "https://vlay6--squash-ai-backend-serve.us-east.modal.run"

st.set_page_config(page_title="Squash AI Tracker", layout="wide")
st.title("Squash AI Tracker Dashboard")

if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False
if 'corners' not in st.session_state:
    st.session_state.corners = []
if 'last_uploaded' not in st.session_state:
    st.session_state.last_uploaded = None

tab1, tab2 = st.tabs(["🎾 Process New Match", "📊 Match History"])

with tab1:
    st.header("Step 1: Upload Video")
    
    col1, col2 = st.columns(2)
    with col1:
        player1_name = st.text_input("Player 1 Name", value="Player 1")
    with col2:
        player2_name = st.text_input("Player 2 Name", value="Player 2")
    
    uploaded_file = st.file_uploader("Choose a squash match video", type=["mp4", "mov", "avi"])
    
    if uploaded_file is not None:
        # Reset corners if a brand new video is uploaded
        if st.session_state.last_uploaded != uploaded_file.name:
            st.session_state.corners = []
            st.session_state.last_uploaded = uploaded_file.name
            
        st.info(f"Video '{uploaded_file.name}' selected!")
        
        # --- FRAME EXTRACTION ---
        file_bytes = uploaded_file.getvalue()
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
            tfile.write(file_bytes)
            temp_path = tfile.name
            
        cap = cv2.VideoCapture(temp_path)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # Resize exactly to backend processing size (640x360)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (640, 360))
            img = Image.fromarray(frame)
            
            st.write("---")
            st.header("Step 2: Calibrate Court Corners")
            
            # --- CALIBRATION UI ---
            if len(st.session_state.corners) < 4:
                st.warning(f"Click the 4 corners of the floor on the image below. ({len(st.session_state.corners)}/4 selected)")
                st.write("**Order:** 1. Front-Left, 2. Front-Right, 3. Back-Right, 4. Back-Left")
                
                # Draw already clicked points
                draw = ImageDraw.Draw(img)
                for pt in st.session_state.corners:
                    r = 4
                    draw.ellipse((pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r), fill='red', outline='white')
                    
                value = streamlit_image_coordinates(img, key=f"coords_{len(st.session_state.corners)}")
                if value is not None:
                    point = [value["x"], value["y"]]
                    if point not in st.session_state.corners:
                        st.session_state.corners.append(point)
                        st.rerun()
            else:
                st.success("4 corners selected! Ready to process.")
                
                # Draw final points in green
                draw = ImageDraw.Draw(img)
                for pt in st.session_state.corners:
                    r = 4
                    draw.ellipse((pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r), fill='green', outline='white')
                st.image(img)
                
                if st.button("Reset Corners"):
                    st.session_state.corners = []
                    st.rerun()
                    
                st.write("---")
                st.header("Step 3: Track Players")
                    
                if st.button("Process Match", disabled=st.session_state.is_processing):
                    st.session_state.is_processing = True
                    
                    placeholder = st.empty()
                    placeholder.info("Sending video and calibration data to the cloud GPU...")
                    
                    uploaded_file.seek(0)
                    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                    
                    try:
                        init_res = requests.get(f"{API_URL}/sessions/")
                        st.session_state.initial_count = len(init_res.json()) if init_res.status_code == 200 else 0
                    except Exception:
                        st.session_state.initial_count = 0
                    
                    # --- INJECT CUSTOM CORNERS AS JSON STRING ---
                    payload = {
                        "player1_name": player1_name,
                        "player2_name": player2_name,
                        "custom_corners": json.dumps(st.session_state.corners) 
                    }
                    
                    try:
                        response = requests.post(f"{API_URL}/process-video/", files=files, data=payload)
                        
                        if response.status_code == 200:
                            placeholder.success("Video uploaded! The cloud GPU is analyzing the match. Check the Match History tab in a few minutes.")
                            time.sleep(2)
                            st.rerun()
                        else:
                            st.session_state.is_processing = False
                            placeholder.error(f"Backend Error {response.status_code}: {response.text}")
                            
                    except requests.exceptions.ConnectionError:
                        st.session_state.is_processing = False
                        placeholder.error("Could not connect to the backend. Make sure your Modal server is Live.")

with tab2:
    st.header("Historical Match Data")
    st.write("Review previous sessions, heatmaps, and datasets saved in the cloud.")
    
    if st.session_state.is_processing:
        st.warning("⏳ A match is currently processing in the background. Auto-refreshing data...")
    
    if st.button("Refresh Match History") or st.session_state.is_processing:
        try:
            response = requests.get(f"{API_URL}/sessions/")
            
            if response.status_code == 200:
                sessions = response.json()
                
                if sessions:
                    df = pd.DataFrame(sessions)
                    df = df.sort_values(by="id", ascending=True)
                    
                    df = df.rename(columns={
                        "id": "Session ID", 
                        "filename": "Session Name", 
                        "drive_file_id": "Drive Link"
                    })
                    
                    df["Drive Link"] = "https://drive.google.com/drive/folders/" + df["Drive Link"]
                    
                    st.dataframe(
                        df, 
                        width='stretch', 
                        hide_index=True,
                        column_config={
                            "Drive Link": st.column_config.LinkColumn(
                                "Match Assets",
                                display_text="Open Match Folder ↗"
                            )
                        }
                    )
                    
                    if st.session_state.is_processing and 'sessions' in locals() and sessions and len(sessions) > st.session_state.get('initial_count', 0):
                        st.session_state.is_processing = False
                        st.success("✅ Match processing complete! New session loaded below.")
                        time.sleep(2)
                        st.rerun()
                    
                else:
                    st.info("No match sessions found in the database yet.")
            else:
                st.error(f"Error fetching data: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("Failed to connect to the API. Is Modal running?")
            
        if st.session_state.is_processing:
            time.sleep(5)
            st.rerun()
