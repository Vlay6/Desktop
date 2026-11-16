import streamlit as st
import requests
import pandas as pd

# Update this if your backend URL is different
API_URL = "https://vlay6--squash-ai-backend-serve.us-east.modal.run"

st.set_page_config(page_title="Squash AI Tracker", layout="wide")
st.title("Squash AI Tracker Dashboard")

# Create two tabs for a clean UI
tab1, tab2 = st.tabs(["🎾 Process New Match", "📊 Match History"])

with tab1:
    st.header("Upload & Process Video")
    
    # --- NEW: Text inputs for player names ---
    col1, col2 = st.columns(2)
    with col1:
        player1_name = st.text_input("Player 1 Name", value="Player 1")
    with col2:
        player2_name = st.text_input("Player 2 Name", value="Player 2")
    # -----------------------------------------
    
    # 1. Create the drag-and-drop file uploader
    uploaded_file = st.file_uploader("Choose a squash match video", type=["mp4", "mov", "avi"])
    
    # 2. Only show the process button if a file is selected
    if uploaded_file is not None:
        st.info(f"Video '{uploaded_file.name}' selected! Ready for AI tracking.")
        
        if st.button("Process Match"):
            # Show a loading spinner while YOLO does the heavy lifting
            with st.spinner("Processing video... This will take a few minutes."):
                
                # Package the file to send to your FastAPI backend
                files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                
                # --- NEW: Package the custom names as form data ---
                payload = {
                    "p1_name": player1_name,
                    "p2_name": player2_name
                }
                # --------------------------------------------------
                
                try:
                    # --- NEW: Added data=payload to the request ---
                    response = requests.post(f"{API_URL}/process-video/", files=files, data=payload)
                    # ----------------------------------------------
                    
                    if response.status_code == 200:
                        st.success("Match processed successfully! Go to the Match History tab to view the data.")
                    else:
                        st.error(f"Backend Error {response.status_code}: {response.text}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("Could not connect to the backend. Make sure your Render server is Live.")
    

with tab2:
    st.header("Historical Match Data")
    st.write("Review previous sessions, heatmaps, and datasets saved in the cloud.")
    
    if st.button("Refresh Match History"):
        try:
            response = requests.get(f"{API_URL}/sessions/")
            
            if response.status_code == 200:
                # 4 spaces of indentation here!
                sessions = response.json()
                
                if sessions:
                    # 8 spaces of indentation here!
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
                else:
                    st.info("No match sessions found in the database yet.")
            else:
                st.error(f"Error fetching data: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("Failed to connect to the API_URL API. Is Uvicorn running?")

