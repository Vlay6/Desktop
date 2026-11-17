import os
import glob
import urllib.parse
import datetime

# FastAPI and Pydantic Imports
from fastapi import FastAPI, File, UploadFile, Form, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List

# Database Imports
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Google OAuth Imports
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

import main  # Your existing main.py import
import os
# Force the working directory so relative paths like 'client_secret.json' always work
os.chdir('/root/app')

# ---------------------------------------------------------
# DATABASE CONFIGURATION
# ---------------------------------------------------------
raw_password = "Squash@2026#Tracker"
encoded_password = urllib.parse.quote_plus(raw_password)
DATABASE_URL = f"postgresql://postgres.jphplwteukpzeqswypux:{encoded_password}@aws-1-ap-southeast-1.pooler.supabase.com:6543/postgres"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
    
class MatchSession(Base):
    __tablename__ = "match_sessions"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String)
    drive_file_id = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ---------------------------------------------------------
# GOOGLE DRIVE CONFIGURATION
# ---------------------------------------------------------
SCOPES = ['https://www.googleapis.com/auth/drive.file']
TARGET_FOLDER_ID = '1Vyu_iYE8XtMfkP86RxiQ3zzHg3NciW8C' 

def get_user_credentials():
    creds = None
    token_path = '/root/app/token.json'
    secret_path = '/root/app/client_secret.json'

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            # Save the refreshed token back to the container temporarily
            with open(token_path, 'w') as token:
                token.write(creds.to_json())
        else:
            # FAIL FAST: If the token is entirely missing or invalid, crash immediately.
            # Do NOT use run_local_server() in the cloud.
            raise Exception("CRITICAL: Valid token.json not found in the cloud container. Authenticate locally first.")
            
    return creds

def create_gdrive_folder(folder_name):
    """Creates a new folder inside TARGET_FOLDER_ID and makes ONLY this subfolder public."""
    try:
        creds = get_user_credentials()
        service = build('drive', 'v3', credentials=creds)
        folder_metadata = {
            'name': folder_name,
            'mimeType': 'application/vnd.google-apps.folder',
            'parents': [TARGET_FOLDER_ID]
        }
        folder = service.files().create(body=folder_metadata, fields='id').execute()
        folder_id = folder.get('id')

        # Make ONLY this individual session subfolder public (Anyone with the link can view)
        permission = {
            'type': 'anyone',
            'role': 'reader'
        }
        service.permissions().create(
            fileId=folder_id,
            body=permission
        ).execute()

        return folder_id
    except Exception as e:
        print(f"Failed to create folder in Google Drive: {e}")
        return None
    
def upload_to_gdrive(local_file_path, drive_file_name, parent_folder_id):
    """Uploads a file INTO the newly created parent folder."""
    try:
        creds = get_user_credentials()
        service = build('drive', 'v3', credentials=creds)
        file_metadata = {
            'name': drive_file_name, 
            'parents': [parent_folder_id] 
        }
        media = MediaFileUpload(local_file_path, resumable=True)
        uploaded_file = service.files().create(body=file_metadata, media_body=media, fields='id').execute()
        print(f"Successfully uploaded {drive_file_name}")
        return uploaded_file.get('id')
    except Exception as e:
        print(f"Failed to upload to Google Drive: {e}")
        return None

# ---------------------------------------------------------
# FASTAPI APP & ROUTES
# ---------------------------------------------------------
app = FastAPI(title="Squash AI Tracker API")

@app.get("/")
def read_root():
    return {"message": "Squash AI Backend is active."}

def process_video_background(temp_file_path: str, player1_name: str, player2_name: str, custom_corners: str = None):
    """Runs the YOLO tracking and Google Drive uploads behind the scenes."""
    try:
        # 1. YOLOv8 tracking and heatmap code
        main.main(
            video_target=temp_file_path, 
            mode='B', 
            recalibrate=False, 
            player1=player1_name,
            player2=player2_name,
            custom_corners=custom_corners
        )

        # 2. Google Drive upload logic (Grouped Folder Workflow)
        outputs_dir = "/tmp/Outputs"
        
        if os.path.exists(outputs_dir):
            subfolders = [f.path for f in os.scandir(outputs_dir) if f.is_dir()]
            
            if subfolders:
                latest_folder = max(subfolders, key=os.path.getctime)
                session_name = os.path.basename(latest_folder)
                print(f"Found latest session folder: {latest_folder}")
                
                # A. CREATE THE GOOGLE DRIVE FOLDER
                drive_folder_id = create_gdrive_folder(session_name)
                
                if drive_folder_id:
                    # B. UPLOAD FILES INTO THE NEW FOLDER
                    for file_path in glob.glob(os.path.join(latest_folder, "*.*")):
                        file_name = os.path.basename(file_path)
                        print(f"Uploading {file_name} to Google Drive...")
                        upload_to_gdrive(file_path, file_name, drive_folder_id)
                    
                    # C. SAVE DB RECORD
                    db = SessionLocal()
                    new_session = MatchSession(filename=session_name, drive_file_id=drive_folder_id)
                    db.add(new_session)
                    db.commit()
                    db.close()
    finally:
        # 3. Always clean up the temporary video file when finished
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@app.post("/process-video/")
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    player1_name: str = Form("Player 1"),
    player2_name: str = Form("Player 2"),
    custom_corners: str = Form(None)
):
    # 1. Save the incoming video temporarily on the server
    safe_filename = os.path.basename(file.filename)
    temp_file_path = f"/tmp/temp_{safe_filename}"
    with open(temp_file_path, "wb") as buffer:
        buffer.write(await file.read())
        
    # 2. Hand off the heavy processing to the background worker
    background_tasks.add_task(
        process_video_background, 
        temp_file_path=temp_file_path, 
        player1_name=player1_name, 
        player2_name=player2_name,
        custom_corners=custom_corners
    )
    
    # 3. Return an immediate response to Streamlit to prevent timeouts
    return {
        "filename": safe_filename, 
        "status": "Upload successful! Processing video in the background."
    }

class SessionResponse(BaseModel):
    id: int
    filename: str
    drive_file_id: str

    class Config:
        from_attributes = True

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/sessions/", response_model=List[SessionResponse])
def get_sessions(db: Session = Depends(get_db)):
    """Fetch all match sessions from the database."""
    sessions = db.query(MatchSession).all()
    return sessions