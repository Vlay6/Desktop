import modal

app = modal.App("squash-ai-backend")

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
        "google-api-python-client", 
        "google-auth-oauthlib",
        "google-auth-httplib2"
    )
    # THIS IS THE KILLSHOT FOR THE XCB ERROR:
    .run_commands(
        "pip uninstall -y opencv-python opencv-python-headless",
        "pip install opencv-python-headless"
    )
    .add_local_dir(".", remote_path="/root/app")
)

@app.function(image=image, gpu="T4", timeout=1800)
@modal.asgi_app()
def serve():
    import sys
    sys.path.append("/root/app")
    
    from api import app as web_app
    return web_app