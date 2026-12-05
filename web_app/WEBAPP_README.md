# ⚽ Football Match Video Analytics

End-to-end football computer-vision and tactical analytics web application built with **YOLOv11**, **BoT-SORT + Visual PlayerReID**, **FastAPI**, and a responsive **HTML/CSS/JS** dashboard.

---

## 📁 Project Structure

```text
football app/
├── backend/
│   ├── weights/
│   │   └── best.pt          # YOLOv11 model weights (place your .pt file here)
│   ├── outputs/             # Auto-generated annotated H.264 videos (gitignored)
│   ├── detector.py          # Video/image inference, tracking, annotation & FFmpeg encoding
│   ├── reid.py              # Persistent PlayerReID across frame exits & re-entries
│   ├── main.py              # FastAPI REST endpoints (/health, /predict/video, /predict/image)
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── index.html           # Web dashboard UI
│   ├── app.js               # Upload, progress tracking, API calls & results rendering
│   └── style.css            # Dark-mode sports analytics styling
├── start.bat                # 1-click Windows launcher (auto-setup + starts app)
├── run.py                   # Cross-platform Python launcher (Windows / macOS / Linux)
├── .gitignore
└── README.md
```

---

## 🚀 1. Quick Start (1-Click Launch — No Terminal Needed)

### Windows Users (`start.bat`)
1. Place your trained YOLO weights file inside **`backend/weights/best.pt`**.
2. Double-click **`start.bat`** in the root folder.
   * On the **first run**, it automatically creates `backend/.venv` and installs all required libraries.
   * On **every run**, it starts the FastAPI backend and opens `frontend/index.html` in your default browser automatically.

### Windows, macOS, or Linux (`run.py`)
1. Place your weights file inside **`backend/weights/best.pt`**.
2. Open **`run.py`** in VS Code and click the **▶ Run** button (or run `python run.py` once).
3. It sets up the environment if missing, launches the server, and opens the dashboard in your browser.

> **Verification:** Once the webpage opens, check the top-right status pill—it will turn green and read **`API online · <Your GPU/CPU>`**.

---

## ⚡ 2. Enabling NVIDIA GPU Acceleration (Recommended)

By default, `pip` on Windows installs the CPU-only version of PyTorch. If you have an NVIDIA GPU (such as an RTX 3060), run these two commands once inside `backend/` after the first setup to enable CUDA acceleration:

```powershell
cd backend
.\.venv\Scripts\pip.exe uninstall -y torch torchvision torchaudio
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

*(If your `C:` drive has limited free space during download, set `$env:TEMP="D:\pip_tmp"; $env:TMP="D:\pip_tmp"` before running `pip install`.)*

---

## 🧠 3. Replacing or Removing the Model

* **To use your own re-trained YOLO model:** Simply replace `backend/weights/best.pt` with your `.pt` file. No code changes are required as long as your classes are `player`, `goalkeeper`, `referee`, and `ball` (case-insensitive).
* **To keep `.pt` files off GitHub:** Uncomment `# *.pt` in `.gitignore` and share `best.pt` via Google Drive instead.
* **To replace YOLOv11 with a different detector:** Update `Detector.__init__`, `process_image`, and `process_video` inside `backend/detector.py`. Note that `backend/reid.py` uses PyTorch's built-in `MobileNetV3-Small` and does not depend on `best.pt`.

---

