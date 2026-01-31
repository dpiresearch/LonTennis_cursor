"""
Lon Tennis Analysis — FastAPI app for uploading .m4v/.mov and running
real-time-style analysis using the Vision Agents stack (YOLO pose + Gemini).
"""

import os
import shutil
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.analysis import GEMINI_MODEL, process_video_simple

load_dotenv()

ALLOWED_EXTENSIONS = {".m4v", ".mov", ".mp4"}
UPLOAD_DIR = Path(tempfile.gettempdir()) / "lon_tennis_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Lon Tennis Analysis",
    description="Upload tennis video (.m4v / .mov) for real-time analysis (YOLO pose + Gemini)",
    version="0.1.0",
)


def _check_extension(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_EXTENSIONS


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the upload and analysis UI."""
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse(
        content="<p>Upload UI not found. Create static/index.html.</p>",
        status_code=404,
    )


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Accept .m4v or .mov upload; save to temp and return job id and video URL."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}. Got: {ext or 'unknown'}",
        )

    job_id = str(uuid.uuid4())
    safe_name = f"{job_id}{ext}"
    dest = UPLOAD_DIR / safe_name

    try:
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Save failed: {e}")

    return JSONResponse(
        {
            "job_id": job_id,
            "video_path": f"/api/video/{job_id}",
            "filename": file.filename,
        }
    )


@app.get("/api/video/{job_id}")
async def get_video(job_id: str):
    """Return the uploaded video file for playback (by job_id)."""
    for ext in ALLOWED_EXTENSIONS:
        path = UPLOAD_DIR / f"{job_id}{ext}"
        if path.exists():
            return FileResponse(path, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="Video not found")


@app.post("/api/analyze/{job_id}")
async def analyze_video(
    job_id: str,
    sample_every_n_frames: int = 30,
    max_frames: int = 10,
    use_pose: bool = True,
):
    """
    Run tennis analysis on the uploaded video for the given job_id.
    Uses YOLO pose + Gemini (Vision Agents stack). Returns analysis text and sample frames (base64).
    """
    path = None
    for ext in ALLOWED_EXTENSIONS:
        p = UPLOAD_DIR / f"{job_id}{ext}"
        if p.exists():
            path = p
            break
    if not path:
        raise HTTPException(status_code=404, detail="Video not found for this job")

    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY or GOOGLE_API_KEY not set. Add to .env.",
        )

    try:
        result = process_video_simple(
            path,
            sample_every_n_frames=sample_every_n_frames,
            max_frames=max_frames,
            use_pose=use_pose,
        )
        return JSONResponse(result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    return {"status": "ok", "gemini_configured": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))}


@app.get("/api/config")
async def config():
    """Return model string and API key for display in the UI."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return {"model": GEMINI_MODEL, "api_key": api_key}


# Mount static assets if present
static_dir = Path(__file__).resolve().parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
