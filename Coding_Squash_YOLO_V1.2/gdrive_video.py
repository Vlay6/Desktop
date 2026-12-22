import io
import os
import re
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]
_FOLDER_RE = re.compile(r"/drive/(?:u/\d+/)?folders/")
_ID_PATTERNS = (
    re.compile(r"/file/d/([a-zA-Z0-9_-]+)"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]+)"),
    re.compile(r"^([a-zA-Z0-9_-]{15,})$"),
)


def extract_drive_key(url_or_key: str) -> str:
    """Extract a Google Drive file key from a share URL or raw key."""
    text = (url_or_key or "").strip()
    if not text:
        raise ValueError("Please paste a Google Drive video link.")
    if _FOLDER_RE.search(text):
        raise ValueError("That is a Drive folder link. Open the video and copy the file's Share link.")

    for pattern in _ID_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)

    raise ValueError(
        "Unrecognized Google Drive link. Use a link like "
        "https://drive.google.com/file/d/.../view?usp=sharing"
    )


def get_drive_service(token_path: str = "token.json"):
    """Load and refresh OAuth credentials for Google Drive API v3."""
    if not os.path.exists(token_path):
        raise FileNotFoundError(f"Missing OAuth token at {token_path}")

    creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            # Best-effort write (ignored if container mount is read-only)
            try:
                with open(token_path, "w", encoding="utf-8") as fh:
                    fh.write(creds.to_json())
            except OSError:
                pass
        else:
            raise RuntimeError("Google Drive token is expired or lacks a refresh token.")

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def download_drive_video(
    url_or_key: str,
    dest_dir: str = "/tmp",
    token_path: str = "token.json",
    chunk_mb: int = 32,
) -> tuple[str, dict]:
    """Stream a Drive video directly to disk in chunks."""
    drive_key = extract_drive_key(url_or_key)
    service = get_drive_service(token_path=token_path)

    meta = (
        service.files()
        .get(
            fileId=drive_key,
            fields="id,name,mimeType,size",
            supportsAllDrives=True,
        )
        .execute()
    )

    mime_type = meta.get("mimeType", "")
    if mime_type.startswith("application/vnd.google-apps."):
        raise ValueError(f"Expected a video file, not a Google Workspace file ({mime_type}).")
    if not (mime_type.startswith("video/") or mime_type == "application/octet-stream"):
        raise ValueError(f"Unsupported file type: {mime_type}. Please link to a video file.")

    raw_name = os.path.basename(meta.get("name") or f"{drive_key}.mp4")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    os.makedirs(dest_dir, exist_ok=True)
    local_path = os.path.join(dest_dir, f"{drive_key}_{safe_name}")

    request = service.files().get_media(fileId=drive_key, supportsAllDrives=True)
    chunksize = chunk_mb * 1024 * 1024

    with io.FileIO(local_path, mode="wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=chunksize)
        done = False
        last_pct = -1
        while not done:
            status, done = downloader.next_chunk(num_retries=5)
            if status:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 10:
                    print(f"[Drive] Downloaded {safe_name}: {pct}%", flush=True)
                    last_pct = pct

    return local_path, meta