# 1. NEW OAUTH IMPORTS (Replace the old google ones with these)
import os
import glob
from fastapi import FastAPI, File, UploadFile
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import main  # Your existing main.py import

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

def upload_to_gdrive(local_file_path, drive_file_name):
    try:
        creds = get_user_credentials()
        service = build('drive', 'v3', credentials=creds)
        file_metadata = {'name': drive_file_name, 'parents': [TARGET_FOLDER_ID]}
        media = MediaFileUpload(local_file_path, resumable=True)
        uploaded_file = service.files().create(body=file_metadata, media_body=media, fields='id').execute()
        print(f"Successfully uploaded {drive_file_name}")
        return uploaded_file.get('id')
    except Exception as e:
        print(f"Failed to upload to Google Drive: {e}")
        return None

# 3. YOUR EXISTING FASTAPI CODE STAYS EXACTLY THE SAME BELOW THIS LINE
app = FastAPI(title="Squash AI Tracker API")

@app.get("/")
def read_root():
    return {"message": "Squash AI Backend is active."}

@app.post("/process-video/")
async def process_video(file: UploadFile = File(...)):
    # 1. Save the incoming video temporarily on the server
    temp_file_path = f"temp_{file.filename}"
    with open(temp_file_path, "wb") as buffer:
        buffer.write(await file.read())
        
    # 2. YOLOv8 tracking and heatmap code
    # Call the main function from main.py to process the video
    main.main(video_target=temp_file_path, mode='B', recalibrate=False)

    # 3. Google Drive upload logic (Dynamic Folder Support)
    outputs_dir = "Outputs"
    if os.path.exists(outputs_dir):
        # Find all subdirectories inside the Outputs folder
        subfolders = [f.path for f in os.scandir(outputs_dir) if f.is_dir()]
        
        if subfolders:
            # Grab the most recently created folder
            latest_folder = max(subfolders, key=os.path.getctime)
            print(f"Found latest session folder: {latest_folder}")
            
            # Find and upload every file (CSV and JPEGs) in that newest folder
            for file_path in glob.glob(os.path.join(latest_folder, "*.*")):
                file_name = os.path.basename(file_path)
                print(f"Uploading {file_name} to Google Drive...")
                upload_to_gdrive(file_path, file_name)

    
    # 4. Clean up the temporary file to save server space
    os.remove(temp_file_path)
    
    return {"filename": file.filename, "status": "Video processed successfully (Placeholder)"}