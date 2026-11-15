# 1. NEW OAUTH IMPORTS
import os
import glob
from fastapi import FastAPI, File, UploadFile
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import main  # Your existing main.py import

import urllib.parse
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
from fastapi import FastAPI, UploadFile, File, Form

# 1. Put your exact Supabase password inside these quotes
raw_password = "Squash@2026#Tracker"

# 2. This safely encodes special characters like @, #, or ]
encoded_password = urllib.parse.quote_plus(raw_password)

# 3. Inject the encoded password into the connection string using an f-string
DATABASE_URL = f"postgresql://postgres.jphplwteukpzeqswypux:{encoded_password}@aws-1-ap-southeast-1.pooler.supabase.com:6543/postgres"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
    
# ... (Keep your MatchSession class and Base.metadata.create_all below this)

class MatchSession(Base):
    __tablename__ = "match_sessions"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String)
    drive_file_id = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

Base.metadata.create_all(bind=engine)

# 2. OAUTH CONFIGURATION & FUNCTIONS
SCOPES = ['https://www.googleapis.com/auth/drive.file']
TARGET_FOLDER_ID = '1Vyu_iYE8XtMfkP86RxiQ3zzHg3NciW8C'  # Keep your folder ID

def get_user_credentials():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('client_secret.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return creds

# ---------------------------------------------------------
# NEW AND UPDATED GOOGLE DRIVE FUNCTIONS
# ---------------------------------------------------------
def create_gdrive_folder(folder_name):
    """Creates a new folder inside your main TARGET_FOLDER_ID."""
    try:
        creds = get_user_credentials()
        service = build('drive', 'v3', credentials=creds)
        folder_metadata = {
            'name': folder_name,
            'mimeType': 'application/vnd.google-apps.folder',
            'parents': [TARGET_FOLDER_ID]
        }
        folder = service.files().create(body=folder_metadata, fields='id').execute()
        return folder.get('id')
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
            'parents': [parent_folder_id] # Uses the new folder ID instead of TARGET_FOLDER_ID
        }
        media = MediaFileUpload(local_file_path, resumable=True)
        uploaded_file = service.files().create(body=file_metadata, media_body=media, fields='id').execute()
        print(f"Successfully uploaded {drive_file_name}")
        return uploaded_file.get('id')
    except Exception as e:
        print(f"Failed to upload to Google Drive: {e}")
        return None

# ---------------------------------------------------------
# UPDATED FASTAPI ENDPOINT
# ---------------------------------------------------------
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List
import os
import glob

app = FastAPI(title="Squash AI Tracker API")

@app.get("/")
def read_root():
    return {"message": "Squash AI Backend is active."}

# --- UPDATED: Added Form imports for player names ---
@app.post("/process-video/")
async def process_video(
    file: UploadFile = File(...),
    player1_name: str = Form("Player 1"),
    player2_name: str = Form("Player 2")
):
    # 1. Save the incoming video temporarily on the server
    safe_filename = os.path.basename(file.filename)
    temp_file_path = f"temp_{safe_filename}"
    with open(temp_file_path, "wb") as buffer:
        buffer.write(await file.read())
        
    # 2. YOLOv8 tracking and heatmap code
    # --- UPDATED: Pass the custom names to your YOLO tracker ---
    main.main(
        video_target=temp_file_path, 
        mode='B', 
        recalibrate=False, 
        player1=player1_name,   # Connects to 'player1' in main.py
        player2=player2_name    # Connects to 'player2' in main.py
    )

    # 3. Google Drive upload logic (Grouped Folder Workflow)
    outputs_dir = "Outputs"
    uploaded_records = []
    
    if os.path.exists(outputs_dir):
        subfolders = [f.path for f in os.scandir(outputs_dir) if f.is_dir()]
        
        if subfolders:
            latest_folder = max(subfolders, key=os.path.getctime)
            session_name = os.path.basename(latest_folder) # e.g., "Player_1_Player_2_20261115_153749"
            print(f"Found latest session folder: {latest_folder}")
            
            # A. CREATE THE GOOGLE DRIVE FOLDER FIRST
            drive_folder_id = create_gdrive_folder(session_name)
            
            if drive_folder_id:
                # B. LOOP THROUGH FILES AND UPLOAD THEM INTO THE NEW FOLDER
                for file_path in glob.glob(os.path.join(latest_folder, "*.*")):
                    file_name = os.path.basename(file_path)
                    print(f"Uploading {file_name} to Google Drive...")
                    
                    file_id = upload_to_gdrive(file_path, file_name, drive_folder_id)
                    if file_id:
                        uploaded_records.append({
                            "file": file_name,
                            "drive_file_id": file_id
                        })
                
                # C. SAVE ONLY *ONE* RECORD TO THE DATABASE USING THE FOLDER ID
                db = SessionLocal()
                new_session = MatchSession(filename=session_name, drive_file_id=drive_folder_id)
                db.add(new_session)
                db.commit()
                db.close()

    # 4. Clean up the temporary video file to save server space
    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)
    
    # 5. Return success data
    return {
        "filename": safe_filename, 
        "status": "Successfully processed and uploaded to Google Drive",
        "uploaded_files": uploaded_records
    }


# (Add this new Pydantic schema for sending data out)
class SessionResponse(BaseModel):
    id: int
    filename: str
    drive_file_id: str

    class Config:
        from_attributes = True  # Updated from orm_mode for Pydantic V2

# (Add this Dependency to get the DB session)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- ADD THIS NEW GET ROUTE ---
@app.get("/sessions/", response_model=List[SessionResponse])
def get_sessions(db: Session = Depends(get_db)):
    """Fetch all match sessions from the database."""
    # Queries the MatchSession table and returns all records
    sessions = db.query(MatchSession).all()
    return sessions