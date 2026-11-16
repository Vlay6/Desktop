import modal

# 1. Define the Modal application
app = modal.App("squash-ai-backend")

# 2. Configure the cloud environment and upload your local files
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0") 
    .pip_install(
        "fastapi[standard]", 
        "python-multipart", 
        "ultralytics", 
        "scipy", 
        "sqlalchemy", 
        "psycopg2-binary", 
        "psycopg[binary]",
        "opencv-python-headless",   # FIXED: Replaces GUI OpenCV with cloud version
        "google-api-python-client", 
        "google-auth-oauthlib",
        "google-auth-httplib2"
    )
    .add_local_dir(".", remote_path="/root/app")
)

# 3. Request the T4 GPU, set a 30-minute timeout, and expose the FastAPI app
# (Removed the old mounts=[] parameter from the decorator)
@app.function(image=image, gpu="T4", timeout=1800)
@modal.asgi_app()
def serve():
    import sys
    sys.path.append("/root/app")
    
    # Imports your exact FastAPI configuration from api.py
    from api import app as web_app
    return web_app