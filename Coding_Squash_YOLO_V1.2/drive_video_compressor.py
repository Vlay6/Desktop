"""
Auto-compress large videos (> 9.5 MB) in a Google Drive folder so they stay
under the 10 MB download limit for AI review.

Designed for Windows 10 (and works on macOS/Linux). Uses local relative
`client_secret.json` and `token.json` by default.

Install requirements:
    pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib

Install FFmpeg on Windows (if not already installed):
    winget install Gyan.FFmpeg

Usage:
    # Run once (good for manual runs or Windows Task Scheduler)
    python drive_video_compressor.py

    # Watch folder continuously every 60 seconds
    python drive_video_compressor.py --watch --interval 60

    # Preview which files would be compressed without making changes
    python drive_video_compressor.py --dry-run

    # Also move large originals into an "Originals" subfolder after uploading
    python drive_video_compressor.py --archive-originals
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
except ImportError:
    print(
        "Missing Google API packages. Install them with:\n"
        "  pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib",
        file=sys.stderr,
    )
    sys.exit(1)

SCOPES = ["https://www.googleapis.com/auth/drive"]

# Default: Vincent's "Inspirations" folder
DEFAULT_FOLDER_ID = "10E4XSAp5xq5p4qzoebKl1o73aQAbpV9M"
MAX_SIZE_MB = 9.5       # Skip videos already at or below this size
TARGET_SIZE_MB = 8.8    # Target size (leaves headroom below the 10 MB limit)
HARD_LIMIT_MB = 9.8     # Safety ceiling before triggering a tighter re-encode
COMPRESSED_SUFFIX = "_compressed"


def check_ffmpeg() -> None:
    """Verify ffmpeg and ffprobe are available on PATH."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        print(
            f"Missing required tool(s): {', '.join(missing)}\n"
            "Install FFmpeg on Windows via PowerShell/CMD:\n"
            "  winget install Gyan.FFmpeg\n"
            "Then restart your terminal and run this script again.",
            file=sys.stderr,
        )
        sys.exit(1)


def get_drive_service(credentials_path: Path, token_path: Path) -> Any:
    """Authenticate with Google Drive API using OAuth2."""
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as exc:
                print(f"Token refresh failed ({exc}); starting browser OAuth login...")
                creds = None

        if not creds:
            if not credentials_path.exists():
                print(
                    f"OAuth credentials file not found: {credentials_path}\n"
                    "Place your client_secret.json in this folder or pass --credentials <path>.",
                    file=sys.stderr,
                )
                sys.exit(1)
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
            creds = flow.run_local_server(port=0)

        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


def list_folder_videos(service: Any, folder_id: str) -> list[dict[str, Any]]:
    """Return all non-trashed video files in the target Drive folder."""
    files: list[dict[str, Any]] = []
    page_token = None
    query = f"'{folder_id}' in parents and mimeType contains 'video/' and trashed = false"

    while True:
        resp = (
            service.files()
            .list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(id, name, size, mimeType, modifiedTime)",
                pageSize=100,
                pageToken=page_token,
            )
            .execute()
        )
        files.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return files


def get_or_create_subfolder(service: Any, parent_id: str, name: str) -> str:
    """Find or create a subfolder inside parent_id."""
    query = (
        f"'{parent_id}' in parents and name = '{name}' "
        "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    resp = service.files().list(q=query, spaces="drive", fields="files(id, name)").execute()
    existing = resp.get("files", [])
    if existing:
        return existing[0]["id"]

    meta = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    created = service.files().create(body=meta, fields="id").execute()
    return created["id"]


def download_file(service: Any, file_id: str, dest_path: Path) -> None:
    """Download a Drive file to dest_path."""
    request = service.files().get_media(fileId=file_id)
    with io.FileIO(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                print(f"    Downloading... {pct}%", end="\r", flush=True)
    print("    Downloading... 100%")


def upload_mp4(service: Any, local_path: Path, folder_id: str, drive_name: str) -> str:
    """Upload compressed MP4 into folder_id and return its file ID."""
    meta = {"name": drive_name, "parents": [folder_id]}
    media = MediaFileUpload(str(local_path), mimetype="video/mp4", resumable=True)
    request = service.files().create(body=meta, media_body=media, fields="id, name")
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            print(f"    Uploading... {pct}%", end="\r", flush=True)
    print("    Uploading... 100%")
    return response["id"]


def move_file_to_folder(service: Any, file_id: str, old_parent_id: str, new_parent_id: str) -> None:
    """Move a Drive file from old_parent_id to new_parent_id."""
    service.files().update(
        fileId=file_id,
        addParents=new_parent_id,
        removeParents=old_parent_id,
        fields="id, parents",
    ).execute()


def probe_video(input_path: Path) -> tuple[float, bool]:
    """Return (duration_seconds, has_audio) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type",
        "-of",
        "json",
        str(input_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    duration = float(info.get("format", {}).get("duration", 0.0))
    if duration <= 0:
        raise RuntimeError(f"Could not determine duration for {input_path.name}")
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return duration, has_audio


def choose_encoding_profile(total_kbps: float, has_audio: bool) -> tuple[int, int, int, int]:
    """
    Pick (video_kbps, audio_kbps, max_height, max_fps) tailored to keep
    UI text sharp on screen recordings within the target file size.
    """
    if not has_audio:
        audio_kbps = 0
    elif total_kbps >= 350:
        audio_kbps = 64
    elif total_kbps >= 180:
        audio_kbps = 48
    else:
        audio_kbps = 32

    # Reserve ~15 kbps for MP4 container overhead
    video_kbps = max(60, int(total_kbps - audio_kbps - 15))

    if video_kbps >= 450:
        max_height, max_fps = 720, 30
    elif video_kbps >= 250:
        max_height, max_fps = 540, 24
    elif video_kbps >= 130:
        max_height, max_fps = 480, 20
    else:
        max_height, max_fps = 360, 15

    return video_kbps, audio_kbps, max_height, max_fps


def run_two_pass_encode(
    input_path: Path,
    output_path: Path,
    passlog_prefix: Path,
    video_kbps: int,
    audio_kbps: int,
    max_height: int,
    max_fps: int,
) -> None:
    """Run 2-pass H.264 encoding via ffmpeg."""
    # Even dimensions (-2) prevent H.264 failures on odd screen-recording resolutions
    vf = f"scale=-2:'min(ih,{max_height})',fps='min(source_fps,{max_fps})'"
    common_video = [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-b:v",
        f"{video_kbps}k",
        "-maxrate",
        f"{int(video_kbps * 1.35)}k",
        "-bufsize",
        f"{int(video_kbps * 2)}k",
        "-vf",
        vf,
        "-pix_fmt",
        "yuv420p",
        "-passlogfile",
        str(passlog_prefix),
    ]

    pass1_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        *common_video,
        "-pass",
        "1",
        "-an",
        "-f",
        "mp4",
        os.devnull,
    ]
    subprocess.run(pass1_cmd, check=True)

    audio_args = ["-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ac", "1"] if audio_kbps > 0 else ["-an"]
    pass2_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        *common_video,
        "-pass",
        "2",
        *audio_args,
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(pass2_cmd, check=True)


def compress_to_target(input_path: Path, output_path: Path, target_mb: float) -> float:
    """Compress input_path to <= HARD_LIMIT_MB and return final size in MB."""
    duration, has_audio = probe_video(input_path)
    total_kbps = (target_mb * 8192.0) / duration
    video_kbps, audio_kbps, max_height, max_fps = choose_encoding_profile(total_kbps, has_audio)

    passlog = output_path.parent / "ffmpeg2pass"
    print(
        f"    Compressing ({duration:.1f}s -> {max_height}p @{max_fps}fps, "
        f"{video_kbps}k video, {audio_kbps}k audio)..."
    )
    run_two_pass_encode(input_path, output_path, passlog, video_kbps, audio_kbps, max_height, max_fps)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    if size_mb > HARD_LIMIT_MB:
        # Safety retry with 80% of the previous video bitrate
        retry_video_kbps = max(50, int(video_kbps * 0.8))
        print(f"    Output was {size_mb:.2f} MB (> {HARD_LIMIT_MB} MB); retrying at {retry_video_kbps}k...")
        run_two_pass_encode(
            input_path, output_path, passlog, retry_video_kbps, audio_kbps, max_height, max_fps
        )
        size_mb = output_path.stat().st_size / (1024 * 1024)

    return size_mb


def process_once(
    service: Any,
    folder_id: str,
    target_mb: float,
    dry_run: bool,
    archive_originals: bool,
) -> int:
    """Scan folder_id once and compress any video over MAX_SIZE_MB that isn't compressed yet."""
    videos = list_folder_videos(service, folder_id)
    existing_names = {f["name"].lower() for f in videos}
    archive_folder_id: str | None = None
    processed_count = 0

    for item in videos:
        name: str = item["name"]
        stem = Path(name).stem
        size_bytes = int(item.get("size", 0))
        size_mb = size_bytes / (1024 * 1024)

        if stem.lower().endswith(COMPRESSED_SUFFIX):
            continue
        if size_mb <= MAX_SIZE_MB:
            continue

        compressed_name = f"{stem}{COMPRESSED_SUFFIX}.mp4"
        if compressed_name.lower() in existing_names:
            continue

        print(f"\n[+] Found large video: {name} ({size_mb:.2f} MB)")
        if dry_run:
            print(f"    [DRY RUN] Would compress and upload as: {compressed_name}")
            processed_count += 1
            continue

        with tempfile.TemporaryDirectory(prefix="drive_compress_") as tmp:
            tmp_dir = Path(tmp)
            raw_path = tmp_dir / name
            out_path = tmp_dir / compressed_name

            download_file(service, item["id"], raw_path)
            final_mb = compress_to_target(raw_path, out_path, target_mb)
            print(f"    Compressed: {size_mb:.2f} MB -> {final_mb:.2f} MB")

            upload_mp4(service, out_path, folder_id, compressed_name)
            existing_names.add(compressed_name.lower())

            if archive_originals:
                if archive_folder_id is None:
                    archive_folder_id = get_or_create_subfolder(service, folder_id, "Originals")
                move_file_to_folder(service, item["id"], folder_id, archive_folder_id)
                print(f"    Moved original to 'Originals' subfolder.")

            processed_count += 1

    return processed_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-compress large videos in a Google Drive folder to under 10 MB."
    )
    parser.add_argument(
        "--folder-id",
        default=DEFAULT_FOLDER_ID,
        help=f"Google Drive folder ID to scan (default: {DEFAULT_FOLDER_ID})",
    )
    parser.add_argument(
        "--credentials",
        type=Path,
        default=Path("client_secret.json"),
        help="Path to OAuth client_secret.json (default: ./client_secret.json)",
    )
    parser.add_argument(
        "--token",
        type=Path,
        default=Path("token.json"),
        help="Path to OAuth token.json (default: ./token.json)",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=TARGET_SIZE_MB,
        help=f"Target compressed file size in MB (default: {TARGET_SIZE_MB})",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep running and poll the Drive folder periodically.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Polling interval in seconds when --watch is enabled (default: 60)",
    )
    parser.add_argument(
        "--archive-originals",
        action="store_true",
        help="Move large original videos into an 'Originals' subfolder after uploading compressed copies.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List videos that would be compressed without downloading or uploading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_ffmpeg()
    service = get_drive_service(args.credentials, args.token)

    print(f"Connected to Google Drive. Monitoring folder: {args.folder_id}")
    if not args.watch:
        count = process_once(
            service, args.folder_id, args.target_mb, args.dry_run, args.archive_originals
        )
        print(f"\nDone. Processed {count} video(s).")
        return

    print(f"Watch mode active (checking every {args.interval}s). Press Ctrl+C to stop.")
    try:
        while True:
            count = process_once(
                service, args.folder_id, args.target_mb, args.dry_run, args.archive_originals
            )
            if count:
                print(f"Cycle complete: compressed {count} new video(s).")
            time.sleep(max(10, args.interval))
    except KeyboardInterrupt:
        print("\nStopped watching.")


if __name__ == "__main__":
    main()