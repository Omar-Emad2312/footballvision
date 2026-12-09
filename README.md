# FootballVision

Football match video analysis with player tracking, kit-color team assignment, possession estimation, pass counting, tactical line classification, and playback-synced activity heatmaps.

## Project Structure

```text
footballvision/
├── pipeline/                  # Standalone CLI video-analysis pipeline
│   ├── main.py                # Entry point for clip processing and CSV export
│   ├── tracker.py             # YOLO detection, ByteTrack tracking, annotations
│   ├── team_assigner.py       # KMeans kit-color clustering and majority voting
│   ├── tactical_lines.py      # Image-space DEF / MID / FWD line classification
│   └── utils/                 # Bounding-box and foot-position helpers
├── notebooks/                 # Training and experimentation notebooks
└── web_app/                   # Local web dashboard (FastAPI + HTML/CSS/JS)
    ├── start.bat              # Windows 1-click launcher
    ├── Dockerfile             # Backend container image
    ├── backend/               # FastAPI server, detector, analytics, weights
    └── frontend/              # Web UI (video upload, stats, passes, heatmaps)
```

## Quick Start

### 1. Web Dashboard
On Windows, run `web_app/start.bat` (creates `web_app/backend/.venv`, installs dependencies, starts `uvicorn` on port `8000`, and opens `web_app/frontend/index.html`).

### 2. CLI Pipeline
```powershell
python pipeline/main.py
```
Ensure `runs/detect/football_detector_v2-3/weights/best.pt` exists or update `MODEL_PATH` in `pipeline/main.py`.
