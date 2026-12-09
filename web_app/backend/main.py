"""
main.py - FastAPI app: /health, /predict/video, /predict/image
Run locally:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import detector as det

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

ALLOWED_VIDEO_EXT = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg",
    ".mts", ".m2ts", ".ts", ".wmv", ".3gp", ".flv", ".ogv", ".mxf",
}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2000"))   # 2 GB max upload
MAX_SECONDS = float(os.getenv("MAX_SECONDS", "0"))        # 0 = no duration limit (processes full video)
OUTPUT_TTL_MIN = int(os.getenv("OUTPUT_TTL_MIN", "180"))

state = {"detector": None, "load_error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        d = det.Detector()
        d.warmup()
        state["detector"] = d
    except Exception as e:
        state["load_error"] = str(e)
    yield


app = FastAPI(title="Football ML Video Analytics", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


def get_detector() -> det.Detector:
    if state["detector"] is None:
        raise HTTPException(503, f"Model not loaded: {state['load_error'] or 'still starting'}")
    return state["detector"]


def cleanup_outputs():
    cutoff = time.time() - OUTPUT_TTL_MIN * 60
    for p in OUTPUT_DIR.iterdir():
        if p.name != ".gitkeep" and p.is_file() and p.stat().st_mtime < cutoff:
            p.unlink(missing_ok=True)


@app.get("/")
def root():
    return {"service": "Football ML Video Analytics", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    d = state["detector"]
    if d is None:
        return {"status": "error", "model_loaded": False, "error": state["load_error"]}
    return {
        "status": "ok",
        "model_loaded": True,
        "ffmpeg": det._get_ffmpeg_exe() is not None,
        "max_seconds": MAX_SECONDS,
        **d.info(),
    }


@app.post("/predict/video")
def predict_video(
    file: UploadFile = File(...),
    imgsz: int = Form(det.DEFAULT_IMGSZ),
    conf: float = Form(det.DEFAULT_CONF),
    frame_stride: int = Form(det.DEFAULT_STRIDE),
    team1_color: str = Form("#d7665c"),
    team2_color: str = Form("#9a80d9"),
):
    detector = get_detector()
    ext = Path(file.filename or "").suffix.lower()
    content_type = (file.content_type or "").lower()
    if ext not in ALLOWED_VIDEO_EXT and not content_type.startswith("video/"):
        raise HTTPException(400, "Choose a video file in a format the local video decoder supports.")
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", ext):
        ext = ".video"
    frame_stride = min(max(frame_stride, 1), 10)
    cleanup_outputs()

    tmp_dir = tempfile.mkdtemp()
    in_path = os.path.join(tmp_dir, f"input{ext}")
    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = str(OUTPUT_DIR / out_name)
    try:
        size = 0
        with open(in_path, "wb") as f:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")
                f.write(chunk)

        try:
            stats = detector.process_video(
                in_path, out_path, imgsz=imgsz, conf=conf,
                frame_stride=frame_stride, max_seconds=MAX_SECONDS,
                team1_color=team1_color, team2_color=team2_color,
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(500, str(e))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"video_url": f"/outputs/{out_name}", "frame_stride": frame_stride,
            "clip_limit_seconds": MAX_SECONDS, **stats}


@app.post("/predict/image")
def predict_image(
    file: UploadFile = File(...),
    imgsz: int = Form(det.DEFAULT_IMGSZ),
    conf: float = Form(det.DEFAULT_CONF),
):
    detector = get_detector()
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode the image.")
    cleanup_outputs()

    out_name = f"{uuid.uuid4().hex}.jpg"
    try:
        result = detector.process_image(img, str(OUTPUT_DIR / out_name), imgsz=imgsz, conf=conf)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return {"image_url": f"/outputs/{out_name}", **result}
