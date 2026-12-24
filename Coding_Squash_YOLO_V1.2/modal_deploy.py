import modal

app = modal.App("squash-ai-backend")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg", "libsm6", "libxext6")
    .pip_install(
        "fastapi[standard]",
        "python-multipart",
        "ultralytics",
        "scipy",
        "sqlalchemy",
        "psycopg2-binary",
        "psycopg[binary]",
        "opencv-python-headless",
        "google-api-python-client",
        "google-auth-oauthlib",
        "google-auth-httplib2",
        "requests",
    )
    .run_commands(
        "pip uninstall -y opencv-python opencv-python-headless",
        "pip install opencv-python-headless",
    )
    .add_local_dir(
        ".",
        remote_path="/root/app",
        ignore=[
            ".venv",
            "venv",
            ".git",
            "__pycache__",
            "*.mp4",
            "*.mov",
            "*.avi",
            ".DS_Store",
            "client_secret.json",
            "token.json",
        ],
    )
    .add_local_file("client_secret.json", remote_path="/root/app/client_secret.json")
    .add_local_file("token.json", remote_path="/root/app/token.json")
)


@app.function(
    image=image,
    gpu="any",
    timeout=3600,
    secrets=[
        modal.Secret.from_name("supabase-db"),
        modal.Secret.from_name("gdrive-oauth"),
    ],
)

@modal.asgi_app()
def serve():
    import os
    import sys

    sys.path.append("/root/app")
    os.chdir("/root/app")

    from api import app as web_app
    return web_app

keepalive_image = modal.Image.debian_slim(python_version="3.11").pip_install("psycopg[binary]")


@app.function(
    image=keepalive_image,
    secrets=[modal.Secret.from_name("supabase-db")],
    schedule=modal.Cron("0 9 * * 1,4", timezone="Asia/Kuala_Lumpur"),
    timeout=60,
)
def keep_supabase_alive():
    import os
    import psycopg

    # prepare_threshold=None is required for Supabase Transaction Pooler (port 6543)
    with psycopg.connect(os.environ["DATABASE_URL"], prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM match_sessions;")
            count = cur.fetchone()[0]
    print(f"[Keep-Alive] Supabase active — match_sessions rows: {count}")

@app.function(secrets=[modal.Secret.from_name("supabase-db")])                                                                                                                                                        
def some_function():                                                                                                                                                                                                  
    os.getenv("DATABASE_URL") 