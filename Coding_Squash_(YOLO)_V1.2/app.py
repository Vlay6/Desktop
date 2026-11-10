import streamlit as st
import requests


# This URL points to your backend. We will update this to your Render URL later.
BACKEND_URL = "http://localhost:8000/process-video/" 

st.set_page_config(page_title="Squash AI Tracker", layout="centered")
st.title("Squash AI Tracker v1.2")
st.write("Upload your squash match video to generate court heatmaps and movement stats.")

uploaded_file = st.file_uploader("Upload Match Video", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    if st.button("Process Video"):
        with st.spinner("Uploading and processing... This may take a few minutes."):
            # Send the file to the FastAPI backend
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            response = requests.post(BACKEND_URL, files=files)
            
            if response.status_code == 200:
                st.success("Analysis Complete!")
                st.json(response.json()) # Displays the stats returned by FastAPI
            else:
                st.error("An error occurred during processing.")