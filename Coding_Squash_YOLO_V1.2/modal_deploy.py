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
        "google-auth-httplib2"
    )
    .run_commands(
        "pip uninstall -y opencv-python opencv-python-headless",
        "pip install opencv-python-headless"
    )
    .add_local_dir(".", remote_path="/root/app")
    .add_local_file("client_secret.json", remote_path="/root/app/client_secret.json")
    .add_local_file("token.json", remote_path="/root/app/token.json")
)

@app.function(image=image, gpu="any", timeout=3600)
@modal.asgi_app()
def serve():
    import sys
    sys.path.append("/root/app")
    
    # This guarantees the server always looks in the right folder for your Drive tokens
    import os
    os.chdir("/root/app")
    
    from api import app as web_app
    return web_app

@modal.asgi_app()
def serve():
    import sys
    sys.path.append("/root/app")
    
    # This guarantees the server always looks in the right folder for your Drive tokens
    import os
    os.chdir("/root/app")
    
    from api import app as web_app
    return web_app