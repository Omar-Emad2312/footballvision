# FootballVision

### Match footage in. A clearer picture of the game out.

FootballVision is a football video analysis project that turns match clips into tracked detections and useful team-level summaries. It combines an Ultralytics YOLO detector, ByteTrack identities, kit-color team assignment, and a local FastAPI dashboard.

The project has two ways to explore the work: a browser-based analyzer for uploaded clips, and a Python pipeline with notebooks for experiments.

---

## What it can do

| Capability | What FootballVision provides |
|---|---|
| Object detection | Detects players, referees, and the ball with the included model checkpoint. Goalkeepers are grouped with their team as players. |
| Player tracking | Assigns track IDs across nearby frames using ByteTrack. IDs can change after long occlusions or difficult camera cuts. |
| Team assignment | Groups player tracks by shirt-color appearance and applies the selected team overlay colors. Similar kits, lighting, and occlusion can affect the assignment. |
| Match video | Adds team-colored oval markers and player IDs, then encodes a downloadable annotated video. |
| Estimated possession | Estimates team control from ball-to-player proximity, with short holds and switch smoothing. This is a visual estimate, not an official event feed. |
| Pass estimate | Counts likely transfers between distinct teammates from ball and player tracks. Treat it as an estimate until checked against labelled match events. |
| Team activity | Shows a playback-synced tracking heatmap for each team. It samples player locations about once per second in image coordinates. |
| Team shape | Summarizes tracked positions in image-space thirds. It is not a calibrated tactical pitch map. |
| Image analysis | The API can also analyze a single image and return detections. |

### Heatmap data, clearly defined

The dashboard heatmaps use **player tracking data**: where the detector observed tracked players over time, including movement away from the ball. They do not use **event data** such as passes, tackles, shots, or touches. A **ball-territory map** would use ball coordinates alone and is not currently produced.

These heatmaps use screen coordinates. Camera pans, zooms, and cuts move the image-space pattern; the project does not currently calibrate each view onto real pitch coordinates. The maps are useful for reviewing activity within a clip, but should not be read as a calibrated field-position report.

## Analysis flow

```mermaid
flowchart LR
    A[Match clip] --> B[YOLO detections]
    B --> C[ByteTrack identities]
    C --> D[Kit-color team assignment]
    D --> E[Possession and pass estimates]
    D --> F[Team activity and shape]
    E --> G[Annotated video and dashboard]
    F --> G
```

---

## Run the web dashboard

### Requirements

- Windows 10 or 11
- Python 3.10 or newer
- The included model at `web_app/backend/weights/best.pt`
- Optional: an NVIDIA GPU with a compatible CUDA-enabled PyTorch installation

### One-click launch

1. Open the repository folder.
2. Double-click `web_app/start.bat`.
3. On the first launch, the script creates `web_app/backend/.venv` and installs the backend requirements. Allow it to finish.
4. The FastAPI server starts on port `8000`; the dashboard opens in your browser.
5. Upload a match clip, choose the team overlay colors, and select **Analyze video**.

The high-detail setting processes every frame at the configured inference size. It provides denser tracking, but takes longer and uses more compute than the Balanced or Quick options.

The default input limit is 2,000 MB. The backend accepts common video extensions including MP4, MOV, AVI, MKV, WebM, M4V, MPEG/MPG, MTS/M2TS, TS, WMV, 3GP, FLV, OGV, and MXF; the local OpenCV/FFmpeg build must support the file's codec.

### Manual backend launch

After the first `start.bat` setup, the server can be started from PowerShell:

```powershell
cd web_app\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open `web_app/frontend/index.html`. The API health check is available at `http://127.0.0.1:8000/health`; interactive API documentation is at `http://127.0.0.1:8000/docs`.

### GPU acceleration

The launcher installs the dependencies listed in `web_app/backend/requirements.txt`, which currently points PyTorch at its CPU package index. For an NVIDIA GPU, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose Windows, Pip, and a CUDA build suited to the installed driver. Run the generated install command with the virtual environment's Python so it replaces the CPU build in `.venv`.

Verify the environment in PowerShell:

```powershell
cd web_app\backend
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

When CUDA is available, the detector selects the GPU automatically. The `/health` response and dashboard status show the selected device.

### Useful backend settings

| Environment variable | Default | Purpose |
|---|---:|---|
| `MODEL_PATH` | `backend/weights/best.pt` | Use a different compatible Ultralytics checkpoint. |
| `IMGSZ` | `900` | Default inference image size. Larger inputs can help with small distant players but cost more time and memory. |
| `CONF` | `0.20` | Detection confidence threshold. Lower values may find more objects and may add false positives. |
| `FRAME_STRIDE` | `1` | Analyze every frame by default; a larger stride skips frames. |
| `MAX_OUTPUT_WIDTH` | `1280` | Maximum width of the rendered output video. |
| `MAX_UPLOAD_MB` | `2000` | Maximum uploaded file size in megabytes. |
| `MAX_SECONDS` | `0` | Optional clip limit; `0` processes the full video. |
| `OUTPUT_TTL_MIN` | `180` | Remove generated outputs older than this many minutes. |

Set variables before starting `start.bat`, or edit the defaults in the backend configuration.

---

## API

The local FastAPI service exposes:

| Route | Purpose |
|---|---|
| `GET /health` | Reports model load state, runtime device, and server settings. |
| `POST /predict/video` | Accepts a video and returns an annotated video URL plus detection, tracking, team, possession, pass, tactics, and heatmap summaries. |
| `POST /predict/image` | Accepts one image and returns detections plus an annotated image URL. |
| `GET /docs` | Opens the interactive OpenAPI interface. |

Generated files are served from `/outputs/` and are cleaned up according to `OUTPUT_TTL_MIN`.

---

## Repository map

```text
footballvision/
├── notebooks/
│   ├── model.ipynb                         # Roboflow/Ultralytics training experiment
│   ├── team_possession_calculation.ipynb    # Possession analysis experiment
│   └── football_tactical_lines*.ipynb       # Tactical-line experiments
├── pipeline/
│   ├── main.py                              # Standalone video-analysis pipeline
│   ├── tracker.py                           # YOLO inference and ByteTrack association
│   ├── team_assigner.py                     # Kit-color clustering and team assignment
│   ├── tactical_lines.py                    # Image-space thirds classification
│   └── utils/                               # Bounding-box and position helpers
└── web_app/
    ├── start.bat                            # Windows environment setup and launcher
    ├── WEBAPP_README.md                     # Additional dashboard notes
    ├── backend/
    │   ├── main.py                          # FastAPI routes
    │   ├── detector.py                      # Video/image inference and summaries
    │   ├── tracker.py, team_assigner.py      # Tracking and team grouping
    │   ├── football_analytics.py            # Possession, passes, heatmaps, team shape
    │   ├── requirements.txt
    │   └── weights/best.pt                  # Dashboard model checkpoint
    └── frontend/
        ├── index.html
        ├── app.js
        └── style.css
```

Training datasets, caches, and generated training-run folders are not included in the current project tree. The web dashboard checkpoint remains at `web_app/backend/weights/best.pt`.

---

## Training notebook

`notebooks/model.ipynb` downloads the Roboflow football-players dataset in YOLO format and trains an Ultralytics model. The notebook currently uses 20 epochs, `imgsz=900`, batch size 16, and GPU device 0.

To run it on Kaggle:

1. Upload or open `notebooks/model.ipynb` in a Kaggle Notebook and enable a GPU accelerator.
2. Add a Kaggle Secret named `ROBOFLOW_API_KEY`, attach it to the notebook, and run the notebook from the top. The code reads it through Kaggle's [`UserSecretsClient`](https://www.kaggle.com/product-feedback/114053); do not paste the key into a notebook cell.
3. Provide the initial `best.pt` checkpoint expected by the model-loading cell. The API key alone is not enough if that checkpoint is not available in the Kaggle session; attach it as notebook input or update the model path to the starting weights you intend to train from.
4. Confirm the downloaded dataset's `data.yaml` path matches the path used by the training cell before starting the long run.
5. After training, copy the resulting `best.pt` into `web_app/backend/weights/` if you want the dashboard to use it. Keep a copy of the previous checkpoint before replacing it.

The Roboflow dataset and its terms are managed by Roboflow; they are downloaded when the notebook runs rather than stored in this repository.

### Standalone pipeline note

`pipeline/main.py` is a separate research/demo workflow. Its default `MODEL_PATH` points to `runs/detect/football_detector_v2-3/weights/best.pt`, but training-run artifacts are excluded from the current tree. Before using the standalone pipeline, provide a compatible checkpoint and update `MODEL_PATH` in that file. The dashboard launcher is the ready-to-run entry point because its model checkpoint is included.

---

## Project KPI

The latest recorded `football_detector_v2-3` validation report provides this detection baseline:

| Metric | Recorded result |
|---|---:|
| Precision | **94.9%** |
| Recall | **86.8%** |
| mAP@50 | **86.9%** |
| mAP@50–95 | **63.0%** |

That run used 20 epochs and a 900-pixel image size. These are object-detection validation metrics from the v2-3 run; they do not measure tracking identity quality, ball-only recall, possession accuracy, or pass-count accuracy. The v2-3 run artifacts are not in the current tree, so validate the exact checkpoint you deploy before presenting these numbers as its score.

For the next evaluation round, report a held-out match set with player/ball precision and recall, IDF1 or HOTA for track continuity, and agreement with manually labelled possession and passes. Those analytics do not yet have a published benchmark in this repository.

---

## Project team

| Student ID | Team member |
|---:|---|
| 21027422 | Rahma Hatem Hassan Ahmed |
| 21125836 | Masry El-Sayed Masry Moawad |
| 21049054 | Omar Emad Hamdy Mohamed |
| 21011347 | Amr Ashraf Hussein Ahmed |
| 21034903 | Youssef Hany Barakat Malek |
| 21043652 | Hisham Mohamed El-Morsy Khalil |

**Instructor:** Abdelrahman el Mashtoly

---

## Current limits

- Possession and pass counts are estimates from detected ball/player proximity, not official event data.
- Heatmaps and team thirds use image-space positions; moving cameras are not yet mapped to a calibrated football pitch.
- Track IDs can fragment when a player is hidden for a long time, leaves the frame, or the camera cuts.
- The validation KPI above belongs to one recorded training run. Accuracy depends on the exact checkpoint, video, and camera conditions.

---

## Credential note

The Roboflow credential in the notebook has been moved to Kaggle Secrets in the current file. Because it appeared in an earlier commit on the remote `temp` branch, revoke and replace that key in Roboflow before the next push; editing the latest notebook does not erase credentials from Git history.
