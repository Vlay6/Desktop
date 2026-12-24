import base64
import datetime
import glob
import io
import os
import re
import time
import urllib.parse
import subprocess
import requests
import numpy as np
from typing import List, Optional

import cv2

# FastAPI and Pydantic Imports
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

# Database Imports
from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

# Google OAuth & Drive Imports
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

import main  # Your existing main.py import
from auto_calibrate import auto_detect_court_7pt

# Force the working directory so relative paths like 'client_secret.json' always work
if os.path.isdir("/root/app"):
    os.chdir("/root/app")

# ---------------------------------------------------------
# DATABASE CONFIGURATION
# ---------------------------------------------------------
DATABASE_URL = os.environ["DATABASE_URL"]
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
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
SCOPES = ["https://www.googleapis.com/auth/drive"]
TARGET_FOLDER_ID = "1Vyu_iYE8XtMfkP86RxiQ3zzHg3NciW8C"
CACHE_DIR = "/tmp/squash_cache"

_FOLDER_URL_RE = re.compile(r"/drive/(?:u/\d+/)?folders/")
_DRIVE_ID_PATTERNS = (
    re.compile(r"/file/d/([a-zA-Z0-9_-]+)"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]+)"),
    re.compile(r"^([a-zA-Z0-9_-]{15,})$"),
)

def get_drive_media_url(video_id: str) -> str:
    return f"https://www.googleapis.com/drive/v3/files/{video_id}?alt=media&supportsAllDrives=true"


def fetch_drive_metadata(video_id: str, creds) -> dict:
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    try:
        meta = (
            service.files()
            .get(
                fileId=video_id,
                fields="id,name,mimeType,size,thumbnailLink",
                supportsAllDrives=True,
            )
            .execute()
        )
    except HttpError as exc:
        status = getattr(exc.resp, "status", None)
        if status in (403, 404):
            raise ValueError(
                "Cannot access that Google Drive video. Share it with your backend Google account "
                "or set sharing to 'Anyone with the link (Viewer)'."
            ) from exc
        raise

    mime_type = meta.get("mimeType", "")
    if mime_type.startswith("application/vnd.google-apps."):
        raise ValueError(f"Expected a video file, not a Google Workspace file ({mime_type}).")
    if not (mime_type.startswith("video/") or mime_type == "application/octet-stream"):
        raise ValueError(f"Unsupported file type: {mime_type}. Please link to an MP4, MOV, or AVI video.")
    return meta


def extract_first_frame_fast(video_id: str, creds, meta: dict) -> bytes:
    """Grab frame 0 (640x360 JPEG) directly via FFmpeg HTTP Range requests without downloading the whole video."""
    media_url = get_drive_media_url(video_id)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-headers", f"Authorization: Bearer {creds.token}\r\n",
        "-i", media_url,
        "-frames:v", "1",
        "-vf", "scale=640:360",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "4",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=45)
        if proc.returncode == 0 and proc.stdout:
            print(f"[Drive Preview] FFmpeg extracted frame 0 ({len(proc.stdout)} bytes)", flush=True)
            return proc.stdout
        print(f"[Drive Preview] FFmpeg fallback needed: {proc.stderr.decode(errors='ignore')}", flush=True)
    except subprocess.TimeoutExpired:
        print("[Drive Preview] FFmpeg timed out at 45s, falling back to Drive thumbnail", flush=True)

    # Fast fallback: use Google Drive's generated thumbnail resized to 640x360
    thumb_url = meta.get("thumbnailLink")
    if thumb_url:
        thumb_url = re.sub(r"=s\d+$", "=s640", thumb_url)
        r = requests.get(thumb_url, headers={"Authorization": f"Bearer {creds.token}"}, timeout=20)
        if r.status_code == 200 and r.content:
            arr = np.frombuffer(r.content, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frame = cv2.resize(frame, (640, 360))
                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    print("[Drive Preview] Used Drive thumbnail fallback", flush=True)
                    return encoded.tobytes()

    raise RuntimeError("Could not extract a preview frame from this Google Drive video.")


def download_drive_video_to_tmp(drive_url: str) -> tuple[str, str, str]:
    """Stream full Drive video directly to fast local /tmp SSD in 8 MB chunks."""
    video_id = extract_drive_file_id(drive_url)
    creds = get_user_credentials()
    meta = fetch_drive_metadata(video_id, creds)

    raw_name = os.path.basename(meta.get("name") or f"{video_id}.mp4")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    total_bytes = int(meta["size"]) if meta.get("size") else 0

    os.makedirs(CACHE_DIR, exist_ok=True)
    local_path = os.path.join(CACHE_DIR, f"{video_id}_{int(time.time())}_{safe_name}")
    media_url = get_drive_media_url(video_id)

    start_t = time.time()
    downloaded = 0
    last_pct = -1

    with requests.get(
        media_url,
        headers={"Authorization": f"Bearer {creds.token}"},
        stream=True,
        timeout=(15, 120),
    ) as resp:
        resp.raise_for_status()
        with open(local_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int((downloaded / total_bytes) * 100)
                    if pct >= last_pct + 10:
                        elapsed = max(time.time() - start_t, 0.1)
                        mbps = (downloaded / (1024 * 1024)) / elapsed
                        print(f"[Drive] Downloaded {safe_name}: {pct}% ({mbps:.1f} MB/s)", flush=True)
                        last_pct = pct

    print(f"[Drive] Finished download to {local_path} in {time.time() - start_t:.1f}s", flush=True)
    return local_path, video_id, raw_name


def process_drive_background(
    drive_url: str,
    video_id: Optional[str],
    filename: Optional[str],
    player1_name: str,
    player2_name: str,
    custom_corners: Optional[str],
    front_wall_corners: Optional[str] = None,
):
    """Downloads the Drive video to local /tmp SSD in the background and runs tracking."""
    local_path, _, _ = download_drive_video_to_tmp(drive_url)
    process_video_background(
        temp_file_path=local_path,
        player1_name=player1_name,
        player2_name=player2_name,
        custom_corners=custom_corners,
        front_wall_corners=front_wall_corners,
    )


def extract_drive_file_id(url_or_id: str) -> str:
    """Extract the Google Drive file ID from a share link or raw ID."""
    text = (url_or_id or "").strip()
    if not text:
        raise ValueError("Please paste a Google Drive video link.")
    if _FOLDER_URL_RE.search(text):
        raise ValueError("That is a Google Drive folder link. Open the video file and copy its Share link.")

    for pattern in _DRIVE_ID_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)

    raise ValueError(
        "Unrecognized Google Drive link. Use a link like "
        "https://drive.google.com/file/d/.../view?usp=sharing"
    )


def get_user_credentials():
    import json

    creds = None
    token_b64 = os.environ.get("GDRIVE_TOKEN_B64")
    token_path = "/tmp/token.json" if token_b64 else (
        "/root/app/token.json" if os.path.exists("/root/app/token.json") else "token.json"
    )

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    elif token_b64:
        info = json.loads(base64.b64decode(token_b64).decode("utf-8"))
        creds = Credentials.from_authorized_user_info(info, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            try:
                with open(token_path, "w") as token:
                    token.write(creds.to_json())
            except OSError:
                pass
        else:
            raise Exception(
                "CRITICAL: Valid token.json or GDRIVE_TOKEN_B64 not found. Authenticate locally first."
            )

    return creds


def cleanup_stale_cache(max_age_seconds: int = 6 * 3600):
    """Remove abandoned preview videos older than max_age_seconds from CACHE_DIR."""
    if not os.path.isdir(CACHE_DIR):
        return
    now = time.time()
    for entry in os.scandir(CACHE_DIR):
        if entry.is_file() and (now - entry.stat().st_mtime) > max_age_seconds:
            try:
                os.remove(entry.path)
            except OSError:
                pass



def create_gdrive_folder(folder_name):
    """Creates a new folder inside TARGET_FOLDER_ID and makes ONLY this subfolder public."""
    try:
        creds = get_user_credentials()
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
        folder_metadata = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [TARGET_FOLDER_ID],
        }
        folder = service.files().create(body=folder_metadata, fields="id").execute()
        folder_id = folder.get("id")

        # Make ONLY this individual session subfolder public (Anyone with the link can view)
        permission = {"type": "anyone", "role": "reader"}
        service.permissions().create(fileId=folder_id, body=permission).execute()

        return folder_id
    except Exception as e:
        print(f"Failed to create folder in Google Drive: {e}")
        return None


def upload_to_gdrive(local_file_path, drive_file_name, parent_folder_id):
    """Uploads a file INTO the newly created parent folder."""
    try:
        creds = get_user_credentials()
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
        file_metadata = {
            "name": drive_file_name,
            "parents": [parent_folder_id],
        }
        media = MediaFileUpload(local_file_path, resumable=True)
        uploaded_file = service.files().create(body=file_metadata, media_body=media, fields="id").execute()
        print(f"Successfully uploaded {drive_file_name}")
        return uploaded_file.get("id")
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


def process_video_background(
    temp_file_path: str,
    player1_name: str,
    player2_name: str,
    custom_corners: str = None,
    front_wall_corners: str = None,
):
    """Runs the YOLO tracking and Google Drive uploads behind the scenes."""
    try:
        # 1. YOLOv8 tracking and heatmap code
        main.main(
            video_target=temp_file_path,
            mode="B",
            recalibrate=False,
            player1=player1_name,
            player2=player2_name,
            custom_corners=custom_corners,
            front_wall_corners=front_wall_corners,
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
        # 3. Always clean up the temporary/cached video file when finished
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError:
                pass



class DrivePreviewRequest(BaseModel):
    drive_url: str



class DriveProcessRequest(BaseModel):
    drive_url: str
    video_id: Optional[str] = None
    filename: Optional[str] = None
    player1_name: str = "Player 1"
    player2_name: str = "Player 2"
    custom_corners: Optional[str] = None
    front_wall_corners: Optional[str] = None


@app.post("/drive-preview/")
def drive_preview(payload: DrivePreviewRequest):
    """Extract a 640x360 first-frame JPEG in seconds and auto-detect the 7 court landmarks."""
    try:
        video_id = extract_drive_file_id(payload.drive_url)
        creds = get_user_credentials()
        meta = fetch_drive_metadata(video_id, creds)
        jpeg_bytes = extract_first_frame_fast(video_id, creds, meta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load Drive preview: {exc}") from exc

    try:
        auto_cal = auto_detect_court_7pt(jpeg_bytes)
    except Exception as exc:
        auto_cal = {"detected": False, "reason": f"Auto-calibration skipped: {exc}"}

    return {
        "video_id": video_id,
        "filename": meta.get("name") or f"{video_id}.mp4",
        "preview_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
        "auto_calibration": auto_cal,
    }


class AutoCalibrateRequest(BaseModel):
    image_b64: str


@app.post("/auto-calibrate/")
def auto_calibrate_image(payload: AutoCalibrateRequest):
    """Run 7-point court auto-detection on a base64-encoded 640x360 JPEG frame."""
    try:
        jpeg_bytes = base64.b64decode(payload.image_b64)
        return auto_detect_court_7pt(jpeg_bytes)
    except Exception as exc:
        return {"detected": False, "reason": f"Auto-calibration error: {exc}"}

@app.post("/process-drive/")
def process_drive(payload: DriveProcessRequest, background_tasks: BackgroundTasks):
    """Start background YOLO tracking on a Google Drive video."""
    try:
        video_id = payload.video_id or extract_drive_file_id(payload.drive_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    background_tasks.add_task(
        process_drive_background,
        drive_url=payload.drive_url,
        video_id=video_id,
        filename=payload.filename,
        player1_name=payload.player1_name,
        player2_name=payload.player2_name,
        custom_corners=payload.custom_corners,
        front_wall_corners=payload.front_wall_corners,
    )

    return {
        "video_id": video_id,
        "filename": payload.filename or f"{video_id}.mp4",
        "status": "Google Drive video queued! Processing in the background.",
    }


@app.post("/process-video/")
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    player1_name: str = Form("Player 1"),
    player2_name: str = Form("Player 2"),
    custom_corners: str = Form(None),
    front_wall_corners: str = Form(None),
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
        custom_corners=custom_corners,
        front_wall_corners=front_wall_corners,
    )

    # 3. Return an immediate response to Streamlit to prevent timeouts
    return {
        "filename": safe_filename,
        "status": "Upload successful! Processing video in the background.",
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