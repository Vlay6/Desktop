import streamlit as st
import requests
import pandas as pd
import time

# Update this if your backend URL is different
API_URL = "https://vlay6--squash-ai-backend-serve.us-east.modal.run"

st.set_page_config(page_title="Squash AI Tracker", layout="wide")
st.title("Squash AI Tracker Dashboard")

# --- NEW: Initialize a session state to track processing status ---
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False

# Create two tabs for a clean UI
tab1, tab2 = st.tabs(["🎾 Process New Match", "📊 Match History"])

with tab1:
    st.header("Upload & Process Video")
    
    col1, col2 = st.columns(2)
    with col1:
        player1_name = st.text_input("Player 1 Name", value="Player 1")
    with col2:
        player2_name = st.text_input("Player 2 Name", value="Player 2")
    
    uploaded_file = st.file_uploader("Choose a squash match video", type=["mp4", "mov", "avi"])
    
    if uploaded_file is not None:
        st.info(f"Video '{uploaded_file.name}' selected! Ready for AI tracking.")
        
        # Disable the button if a video is currently processing
        if st.button("Process Match", disabled=st.session_state.is_processing):
            # Inside tab1, right inside `if st.button("Process Match", ...):`
            st.session_state.is_processing = True
            try:
                init_res = requests.get(f"{API_URL}/sessions/")
                st.session_state.initial_count = len(init_res.json()) if init_res.status_code == 200 else 0
            except Exception:
                st.session_state.initial_count = 0

            # ... and update payload keys:
            payload = {
                "player1_name": player1_name,
                "player2_name": player2_name
            }
            
            try:
                # The backend handles this quickly now because of BackgroundTasks
                response = requests.post(f"{API_URL}/process-video/", files=files, data=payload)
                
                if response.status_code == 200:
                    placeholder.success("Video uploaded! The cloud GPU is analyzing the match. Check the Match History tab in a few minutes.")
                    # Automatically trigger a UI refresh to start the polling loop in tab 2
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
    
    # --- NEW: Auto-refresh polling loop if processing is active ---
    # --- The Polling Mechanism ---
        if st.session_state.is_processing:
            if 'sessions' in locals() and sessions and len(sessions) > st.session_state.get('initial_count', 0):
                st.session_state.is_processing = False
                st.success("✅ Match processing complete! New session loaded below.")
                st.rerun()
            else:
                time.sleep(5) # Wait 5 seconds before checking again
                st.rerun()    # Force the UI to refresh
    
    # Allow manual refresh anytime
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
                    
                    # --- NEW: Check if the polling loop should end ---
                    # If we are processing, and the total sessions count increased, it means the background job finished.
                    # For a robust check, you might compare against a previous count stored in st.session_state.
                    # For now, we'll let the user manually stop the polling or wait for a timeout.
                    
                else:
                    st.info("No match sessions found in the database yet.")
            else:
                st.error(f"Error fetching data: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("Failed to connect to the API. Is Modal running?")
            
        # --- NEW: The Polling Mechanism ---
        if st.session_state.is_processing:
            time.sleep(5) # Wait 5 seconds before checking again
            st.rerun()    # Force the UI to refresh
            
    # Add a manual override to stop the auto-refresh loop
    if st.session_state.is_processing:
         if st.button("Stop Auto-Refresh"):
             st.session_state.is_processing = False
             st.rerun()