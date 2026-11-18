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

# --- INITIALIZE SESSION STATE ---
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False
if 'corners' not in st.session_state:
    st.session_state.corners = []
if 'last_uploaded' not in st.session_state:
    st.session_state.last_uploaded = None
if 'current_point' not in st.session_state:
    st.session_state.current_point = None
if 'last_click_value' not in st.session_state:
    st.session_state.last_click_value = None
if 'x_offset' not in st.session_state:
    st.session_state.x_offset = 0
if 'y_offset' not in st.session_state:
    st.session_state.y_offset = 0
if 'completed_drive_link' not in st.session_state:
    st.session_state.completed_drive_link = None
if 'player1_name' not in st.session_state:
    st.session_state.player1_name = "Player 1"
if 'player2_name' not in st.session_state:
    st.session_state.player2_name = "Player 2"
if 'initial_ids' not in st.session_state:
    st.session_state.initial_ids = set()

tab1, tab2 = st.tabs(["🎾 Process New Match", "📊 Match History"])

with tab1:
    st.header("Step 1: Upload Video")
    uploaded_file = st.file_uploader("Choose a squash match video", type=["mp4", "mov", "avi"], disabled=st.session_state.is_processing)
    
    if uploaded_file is not None:
        if st.session_state.last_uploaded != uploaded_file.name:
            st.session_state.corners = []
            st.session_state.current_point = None
            st.session_state.last_click_value = None
            st.session_state.completed_drive_link = None
            st.session_state.is_processing = False
            st.session_state.last_uploaded = uploaded_file.name
            
        st.info(f"Video '{uploaded_file.name}' selected!")
        
        file_bytes = uploaded_file.getvalue()
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
            tfile.write(file_bytes)
            temp_path = tfile.name
            
        cap = cv2.VideoCapture(temp_path)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (640, 360))
            img = Image.fromarray(frame)
            
            st.write("---")
            st.header("Step 2: Calibrate Court Corners")
            
            if len(st.session_state.corners) < 4:
                corner_names = ["1. Front-Left", "2. Front-Right", "3. Back-Right", "4. Back-Left"]
                st.warning(f"Tap roughly on **{corner_names[len(st.session_state.corners)]}** to place a pin.")
                
                fx, fy = None, None
                if st.session_state.current_point is not None:
                    fx = st.session_state.current_point[0] + st.session_state.x_offset
                    fy = st.session_state.current_point[1] + st.session_state.y_offset
                
                draw = ImageDraw.Draw(img)
                for i, pt in enumerate(st.session_state.corners):
                    draw.ellipse((pt[0]-4, pt[1]-4, pt[0]+4, pt[1]+4), fill='green', outline='white')
                    draw.text((pt[0]+6, pt[1]-6), str(i+1), fill='green')
                
                if fx is not None and fy is not None:
                    draw.ellipse((fx-4, fy-4, fx+4, fy+4), fill='red', outline='white')
                
                value = streamlit_image_coordinates(img, key=f"coords_{len(st.session_state.corners)}")
                
                if value is not None and value != st.session_state.last_click_value:
                    st.session_state.current_point = [value["x"], value["y"]]
                    st.session_state.last_click_value = value
                    st.session_state.x_offset = 0
                    st.session_state.y_offset = 0
                    st.rerun()
                    
                if st.session_state.current_point is not None and fx is not None and fy is not None:
                    st.write("### Tap & Nudge (Fine-Tune)")
                    st.write("Use the sliders to drag the red target perfectly into the corner.")
                    
                    col_preview, col_controls = st.columns([1, 2])
                    with col_preview:
                        box = (fx - 30, fy - 30, fx + 30, fy + 30)
                        crop_img = img.crop(box).resize((150, 150), Image.NEAREST)
                        draw_crop = ImageDraw.Draw(crop_img)
                        draw_crop.line((65, 75, 85, 75), fill="red", width=2)
                        draw_crop.line((75, 65, 75, 85), fill="red", width=2)
                        st.image(crop_img, caption="Zoomed Target", use_column_width=False)
                        
                    with col_controls:
                        st.session_state.x_offset = st.slider("Left / Right Nudge", -50, 50, st.session_state.x_offset)
                        st.session_state.y_offset = st.slider("Up / Down Nudge", -50, 50, st.session_state.y_offset)
                        
                        if st.button("Confirm Corner ✅", use_container_width=True, type="primary"):
                            st.session_state.corners.append([fx, fy])
                            st.session_state.current_point = None
                            st.session_state.last_click_value = None
                            st.session_state.x_offset = 0
                            st.session_state.y_offset = 0
                            st.rerun()
            
            else:
                st.success("✅ 4 corners calibrated!")
                draw = ImageDraw.Draw(img)
                for i, pt in enumerate(st.session_state.corners):
                    draw.ellipse((pt[0]-4, pt[1]-4, pt[0]+4, pt[1]+4), fill='green', outline='white')
                    draw.text((pt[0]+6, pt[1]-6), str(i+1), fill='white')
                st.image(img)
                
                if st.button("Reset Corners 🔄"):
                    st.session_state.corners = []
                    st.session_state.current_point = None
                    st.rerun()
                    
                st.write("### Player Setup")
                st.info("Look at the image above. Specify the names of the players currently on the Left and Right sides of the court.")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.session_state.player1_name = st.text_input("Player 1 Name (Left Side)", value=st.session_state.player1_name)
                with col2:
                    st.session_state.player2_name = st.text_input("Player 2 Name (Right Side)", value=st.session_state.player2_name)

                st.write("---")
                st.header("Step 3: Track Players")
                
                # --- STATE 1: READY TO PROCESS ---
                if not st.session_state.is_processing and not st.session_state.completed_drive_link:
                    if st.button("🚀 Process Match", use_container_width=True, type="primary"):
                        
                        # 1. Fetch exact existing IDs, not just a count
                        try:
                            init_res = requests.get(f"{API_URL}/sessions/", timeout=10)
                            if init_res.status_code == 200:
                                st.session_state.initial_ids = {s['id'] for s in init_res.json()}
                            else:
                                st.session_state.initial_ids = set()
                        except Exception:
                            st.session_state.initial_ids = set()
                        
                        uploaded_file.seek(0)
                        files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                        payload = {
                            "player1_name": st.session_state.player1_name,
                            "player2_name": st.session_state.player2_name,
                            "custom_corners": json.dumps(st.session_state.corners) 
                        }
                        
                        # 2. Strict Upload Validation
                        with st.spinner("Uploading video and booting Cloud GPU..."):
                            try:
                                # Increased timeout to survive cold starts without dropping
                                response = requests.post(f"{API_URL}/process-video/", files=files, data=payload, timeout=120)
                                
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
                    
                    # 3. Emergency Cancel Button
                    if st.button("🛑 Cancel Polling (Stop waiting)", type="secondary"):
                        st.session_state.is_processing = False
                        st.rerun()

                    with st.spinner("Analyzing player movements and generating heatmaps..."):
                        try:
                            res = requests.get(f"{API_URL}/sessions/", timeout=10)
                            if res.status_code == 200:
                                current_sessions = res.json()
                                # Only grab sessions with IDs that didn't exist before we clicked process
                                new_sessions = [s for s in current_sessions if s['id'] not in st.session_state.initial_ids]
                                
                                if new_sessions:
                                    latest_session = new_sessions[-1]
                                    st.session_state.completed_drive_link = f"https://drive.google.com/drive/folders/{latest_session['drive_file_id']}"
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
                        unsafe_allow_html=True
                    )
                    if st.button("Process Another Video"):
                        st.session_state.completed_drive_link = None
                        st.session_state.corners = []
                        st.session_state.current_point = None
                        st.session_state.is_processing = False
                        st.rerun()

# --- MATCH HISTORY TAB ---
with tab2:
    st.header("Historical Match Data")
    
    # --- ADMIN LOCK ---
    # type="password" hides your email as asterisks when you type it in public
    admin_email = st.text_input("Admin Access", placeholder="Enter owner Gmail to unlock...", type="password")
    
    # Replace this with your actual Gmail address
    if admin_email == "fakefakerofgod@gmail.com":
        
        # --- YOUR EXISTING CODE (Just indented one level in) ---
        if st.button("Refresh Match History"):
            try:
                response = requests.get(f"{API_URL}/sessions/")
                if response.status_code == 200:
                    sessions = response.json()
                    if sessions:
                        df = pd.DataFrame(sessions)
                        df = df.sort_values(by="id", ascending=True)
                        df = df.rename(columns={"id": "Session ID", "filename": "Session Name", "drive_file_id": "Drive Link"})
                        df["Drive Link"] = "https://drive.google.com/drive/folders/" + df["Drive Link"]
                        
                        st.dataframe(
                            df, 
                            width='stretch', 
                            hide_index=True,
                            column_config={
                                "Drive Link": st.column_config.LinkColumn("Match Assets", display_text="Open Match Folder ↗")
                            }
                        )
                    else:
                        st.info("No match sessions found in the database yet.")
            except Exception:
                st.error("Failed to fetch history.")
                
    elif admin_email != "":
        # Shows an error if someone guesses the wrong email
        st.error("🚫 Access Denied. Owner authorization required.")