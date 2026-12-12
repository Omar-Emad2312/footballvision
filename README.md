<div align="center">

# FootballVision

**End-to-end computer vision and match analytics for broadcast football footage.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11s-0052FF?style=flat-square)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-H.264-007808?style=flat-square&logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)

[Overview](#overview) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-reference) · [Configuration](#configuration) · [Project Structure](#project-structure)

</div>

---

## Overview

**FootballVision** transforms raw broadcast football video into annotated playback and structured match telemetry. It combines a custom-trained **YOLOv11s** detector, **ByteTrack** multi-object tracking, **CIE LAB Gaussian Mixture** team clustering, FPS-independent possession & pass analytics, and a local **FastAPI + HTML5 Canvas** analysis console.

### Core Capabilities

| Module | What it does |
| :--- | :--- |
| **Object Detection** | Batched GPU/CPU **YOLOv11s** inference (`960px`) detecting players, officials, and the ball. Applies cross-class person NMS, ball-vs-player disambiguation, geometric sanity checks, and HSV pitch-mask filtering to eliminate stand/spectator noise. |
| **Tracking & Scene Cuts** | Two-stage **ByteTrack** association with FPS-scaled confirmation and occluded-player recovery. Hard camera cuts are detected automatically via HSV histogram correlation, resetting tracker state with non-colliding IDs so highlight cuts never merge identities. |
| **Team Assignment** | Extracts shadow-resistant **CIE LAB** jersey medians from tight torso crops with explicit HSV grass masking, samples preferentially from non-overlapping frames, and fits a balanced 2-team **GMM** on outfield tracks. Players wearing distinct kits (such as goalkeepers) are treated as regular players and matched spatially to their defending team. |
| **Ball Trajectory Cleaning** | Removes single-frame teleport outliers per scene segment and linearly interpolates only short occluded gaps (`<= 0.24s`) for smooth overlays and reliable contact detection. |
| **Possession & Pass Counting** | FPS-independent ball-to-foot proximity scoring with contested-touch filtering, switch hysteresis, loose-ball holds, and scene-cut resets. Pass counting tracks confirmed ball-to-player transfers between distinct teammates while rejecting turnovers and tracker ID swaps. |
| **Activity Heatmaps & Web Console** | Playback-synced HTML5 Canvas team heatmaps (`Full clip`, `15s`, `30s`, `60s` windows), customizable team overlay colors, two-pass H.264 (`libx264`, `+faststart`) MP4 export, and live hardware telemetry. |

---

## Architecture

```mermaid
flowchart LR
    A["Broadcast Video<br/>(MP4 / MOV / AVI / MKV)"] --> B["Batched YOLOv11s<br/>(imgsz=960, FP16/CPU)"]
    B --> C["Post-Processing<br/>Cross-Class NMS · Pitch Filter"]
    C --> D["ByteTrack +<br/>Scene-Cut Reset"]
    D --> E["Ball Cleaning<br/>Outlier Rejection · Short Gaps"]
    D --> F["CIE LAB Torso GMM<br/>+ Spatial Distinct-Kit Matching"]
    E --> G["Match Analytics<br/>Possession · Passes · Heatmaps"]
    F --> G
    G --> H["Two-Pass H.264 Encoder<br/>(OpenCV + FFmpeg)"]
    G --> I["FastAPI JSON Telemetry<br/>& Web Console"]
    H --> I
```

> **Why two-pass video encoding?** Pass 1 runs detection, tracking, and kit sampling across the full clip so every player's team assignment is locked consistently before Pass 2 renders rings, track IDs, and ball markers from frame 1.

---

## Project Structure

```text
footballvision/
├── pipeline/                        # Standalone CLI video-analysis pipeline
│   ├── main.py                      # End-to-end clip processor & CSV export
│   ├── tracker.py                   # YOLOv11 detection, filtering, ByteTrack & ball cleaning
│   ├── team_assigner.py             # CIE LAB torso extraction & 2-team GMM clustering
│   └── utils/                       # Bounding-box center, width & foot-position helpers
├── notebooks/                       # Model training & experimentation notebooks
│   ├── model.ipynb                  # YOLOv11 training & validation notebook
│   ├── team_possession_calculation.ipynb
│   ├── football_tactical_lines.ipynb
│   └── football_tactical_lines_in_video.ipynb
└── web_app/                         # Full-stack local match analysis console
    ├── start.bat                    # 1-click Windows launcher (auto-venv + API + browser)
    ├── Dockerfile                   # Containerized backend image (Python 3.11 + FFmpeg)
    ├── WEBAPP_README.md             # Backend & CUDA acceleration guide
    ├── backend/
    │   ├── main.py                  # FastAPI routes (/health, /predict/video, /predict/image)
    │   ├── detector.py              # Batched video/image orchestration & H.264 export
    │   ├── tracker.py               # Detection filtering, ByteTrack, scene-cut & ball cleaning
    │   ├── team_assigner.py         # CIE LAB torso GMM team clustering
    │   ├── football_analytics.py    # Possession, pass counting & dynamic heatmap packing
    │   ├── requirements.txt         # Python dependencies
    │   ├── utils/                   # Geometry helpers
    │   └── weights/best.pt          # Custom-trained YOLOv11s weights
    └── frontend/
        ├── index.html               # Match analysis console layout
        ├── style.css                # Warm obsidian-graphite dark-mode design system
        └── app.js                   # Upload progress, telemetry rendering & Canvas heatmaps
```

---

## Quick Start

### 1. Web Console (Recommended)

#### Windows (1-click launch)
Double-click `web_app/start.bat`. On first launch it automatically creates `web_app/backend/.venv`, installs dependencies, starts FastAPI on `http://localhost:8000`, and opens `web_app/frontend/index.html` in your default browser.

#### Manual Launch (Windows / macOS / Linux)
```bash
cd web_app/backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
Then open `web_app/frontend/index.html` in your browser. Once connected, the top-right status indicator displays **`Service online · <GPU/CPU>`**.

#### Docker
```bash
docker build -t footballvision-api -f web_app/Dockerfile web_app/backend
docker run --rm -p 8000:8000 footballvision-api
```

> **NVIDIA GPU Acceleration:** PyTorch defaults to CPU on Windows `pip` installs. To enable CUDA acceleration inside `web_app/backend/.venv`, see [web_app/WEBAPP_README.md](web_app/WEBAPP_README.md).

---

### 2. Standalone CLI Pipeline

```bash
python pipeline/main.py
```
Configure `VIDEO_PATH`, `STUB_PATH`, and `OUTPUT_PATH` at the top of `pipeline/main.py`. The pipeline automatically falls back to `web_app/backend/weights/best.pt`, writes the annotated video to `output_videos/output.avi`, prints possession & pass totals, and exports `team_possession_log.csv`.

---

## API Reference

Interactive Swagger documentation is available at `http://localhost:8000/docs` while the server is running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and endpoint links |
| `GET` | `/health` | Model readiness, active compute device (`cuda:0` / `cpu`), GPU name, and FFmpeg availability |
| `POST` | `/predict/video` | Analyze an uploaded video (`file`, `frame_stride`, `team1_color`, `team2_color`, `imgsz`, `conf`) and return annotated MP4 URL + full telemetry |
| `POST` | `/predict/image` | Run detection and annotation on a single image (`file`, `imgsz`, `conf`) |

### Example Request

```bash
curl -X POST http://localhost:8000/predict/video \
  -F "file=@match_clip.mp4" \
  -F "frame_stride=1" \
  -F "team1_color=#d96b62" \
  -F "team2_color=#8f86df"
```

### Example Response (abbreviated)

```json
{
  "video_url": "/outputs/a1b2c3d4.mp4",
  "counts": { "ball": 1, "player": 22, "referee": 3 },
  "unique_tracks": { "ball": 0, "player": 22, "referee": 4 },
  "detection_rate_percent": { "ball": 76.4, "player": 99.7, "referee": 99.5 },
  "frames_processed": 750,
  "scene_cuts_detected": 0,
  "video_fps": 25.0,
  "resolution": "1280x720",
  "possession": {
    "available": true,
    "team1_percent": 41.2,
    "team2_percent": 58.8,
    "team1_seconds": 7.4,
    "team2_seconds": 10.6,
    "loose_seconds": 12.0,
    "coverage_percent": 60.0
  },
  "passes": {
    "available": true,
    "team1_passes": 5,
    "team2_passes": 8,
    "total_passes": 13,
    "team1_percent": 38.5,
    "team2_percent": 61.5
  }
}
```

---

## Configuration

All backend runtime parameters can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | `web_app/backend/weights/best.pt` | Path to YOLO `.pt` weights file |
| `IMGSZ` | `960` | Inference resolution (matched to `best.pt` training size) |
| `CONF` | `0.25` | Base detection confidence threshold |
| `FRAME_STRIDE` | `1` | Default frame sampling stride (`1` = full frame rate) |
| `INFER_BATCH_SIZE` | `16` | Number of frames processed per YOLO inference batch |
| `MAX_OUTPUT_WIDTH` | `1280` | Maximum encoded video width in pixels |
| `MAX_UPLOAD_MB` | `2000` | Maximum upload file size (MB) |
| `MAX_SECONDS` | `0` | Optional clip duration cap in seconds (`0` = full video) |
| `OUTPUT_TTL_MIN` | `180` | Retention window before generated outputs are auto-cleaned |

---

## Methodology & Scope Notes

- **Visual Estimates:** Team assignment, possession, pass counts, and heatmaps are computed purely from broadcast video detections and tracking. Heavy occlusion, low-contrast kits, rapid camera pans, or missed ball detections can affect estimates.
- **Screen-Space Heatmaps:** Activity heatmaps aggregate one tracked position per player per second on wide pitch shots in screen coordinates rather than homography-calibrated pitch coordinates.
- **UI Attribution:** Dashboard styling incorporates design direction adapted from [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0).
