"""
detector.py - YOLO inference, tracking, annotation and H.264 encoding.
"""
import os
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

# ---- Configuration (override with environment variables) --------------------
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "weights" / "best.pt"))
DEFAULT_IMGSZ = int(os.getenv("IMGSZ", "640"))
DEFAULT_CONF = float(os.getenv("CONF", "0.25"))
DEFAULT_STRIDE = int(os.getenv("FRAME_STRIDE", "2"))
MAX_OUTPUT_WIDTH = int(os.getenv("MAX_OUTPUT_WIDTH", "1280"))
TRACKER = os.getenv("TRACKER", "bytetrack.yaml")

EXPECTED_CLASSES = [c.strip() for c in os.getenv("EXPECTED_CLASSES", "").split(",") if c.strip()]

CLASS_COLORS = {
    "player": (80, 200, 60),
    "goalkeeper": (0, 215, 255),
    "referee": (60, 60, 255),
    "ball": (255, 255, 255),
}
FALLBACK_PALETTE = [
    (255, 128, 0), (255, 0, 128), (0, 200, 200), (180, 105, 255),
    (128, 255, 0), (255, 200, 100), (100, 100, 255), (200, 200, 0),
]


def _get_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class Detector:
    def __init__(self, model_path: str = MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Put your .pt file in backend/weights/ "
                f"or set the MODEL_PATH environment variable."
            )
        self.model_path = model_path
        self.use_gpu = torch.cuda.is_available()
        self.device = 0 if self.use_gpu else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.use_gpu else "CPU"

        if not self.use_gpu:
            torch.set_num_threads(os.cpu_count() or 4)

        self.model = YOLO(model_path)
        self.names = {int(k): v for k, v in self.model.names.items()}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ utils
    def info(self) -> dict:
        loaded = sorted(self.names.values(), key=str.lower)
        warning = None
        if EXPECTED_CLASSES and sorted(EXPECTED_CLASSES, key=str.lower) != loaded:
            warning = f"Model classes {loaded} differ from EXPECTED_CLASSES {EXPECTED_CLASSES}"
        return {
            "model_path": self.model_path,
            "device": "cuda:0" if self.use_gpu else "cpu",
            "gpu_name": self.gpu_name,
            "classes": self.names,
            "class_warning": warning,
            "default_imgsz": DEFAULT_IMGSZ,
            "default_frame_stride": DEFAULT_STRIDE,
        }

    def warmup(self):
        dummy = np.zeros((DEFAULT_IMGSZ, DEFAULT_IMGSZ, 3), dtype=np.uint8)
        with self.lock:
            self.model.predict(
                dummy, imgsz=DEFAULT_IMGSZ, device=self.device, half=self.use_gpu, verbose=False
            )

    def _color(self, cls_id: int):
        name = self.names.get(cls_id, str(cls_id)).lower()
        return CLASS_COLORS.get(name, FALLBACK_PALETTE[cls_id % len(FALLBACK_PALETTE)])

    @staticmethod
    def _extract(result) -> list:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
        return [
            {"box": xyxy[i], "cls": int(cls[i]), "conf": float(conf[i]),
             "id": (int(ids[i]) if ids[i] is not None else None)}
            for i in range(len(cls))
        ]

    def _annotate(self, frame: np.ndarray, dets: list) -> np.ndarray:
        scale = max(frame.shape[1] / 1280.0, 0.5)
        thick = max(int(round(2 * scale)), 1)
        font_scale = 0.5 * scale
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            color = self._color(d["cls"])
            name = self.names.get(d["cls"], str(d["cls"]))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            label = f"{name} #{d['id']}" if d["id"] is not None else name
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = max(y1, th + base + 2)
            cv2.rectangle(frame, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
            cv2.putText(frame, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------ image
    def process_image(self, image_bgr: np.ndarray, out_path: str,
                      imgsz: int = DEFAULT_IMGSZ, conf: float = DEFAULT_CONF) -> dict:
        with self.lock:
            result = self.model.predict(
                image_bgr, imgsz=imgsz, conf=conf, device=self.device, half=self.use_gpu, verbose=False
            )[0]
        dets = self._extract(result)
        annotated = self._annotate(image_bgr.copy(), dets)
        cv2.imwrite(out_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        counts = defaultdict(int)
        for d in dets:
            counts[self.names.get(d["cls"], str(d["cls"]))] += 1
        return {
            "counts": {n: counts.get(n, 0) for n in self.names.values()},
            "detections": [
                {"class": self.names.get(d["cls"], str(d["cls"])),
                 "confidence": round(d["conf"], 3),
                 "box": [round(float(v), 1) for v in d["box"]]}
                for d in dets
            ],
        }

    # ------------------------------------------------------------------ video
    def process_video(self, in_path: str, out_path: str,
                      imgsz: int = DEFAULT_IMGSZ, conf: float = DEFAULT_CONF,
                      frame_stride: int = DEFAULT_STRIDE, max_seconds: float = 0) -> dict:
        frame_stride = max(1, int(frame_stride))

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        src_fps = src_fps if src_fps and src_fps == src_fps and src_fps > 1 else 25.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w <= 0 or src_h <= 0:
            cap.release()
            raise ValueError("Video has invalid dimensions.")

        ratio = min(1.0, MAX_OUTPUT_WIDTH / src_w)
        out_w = int(src_w * ratio) // 2 * 2
        out_h = int(src_h * ratio) // 2 * 2
        max_frames = int(max_seconds * src_fps) if max_seconds and max_seconds > 0 else 0

        ffmpeg_exe = _get_ffmpeg_exe()
        ffmpeg_cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
            "-r", f"{src_fps:.3f}", "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_path,
        ]
        ff = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        peak = defaultdict(int)
        unique_ids = defaultdict(set)
        frames_with = defaultdict(int)
        written = 0
        inferred = 0
        last_dets: list = []
        t0 = time.time()

        with self.lock:
            self.model.predictor = None
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or (max_frames and written >= max_frames):
                        break
                    if (out_w, out_h) != (frame.shape[1], frame.shape[0]):
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    if written % frame_stride == 0:
                        result = self.model.track(
                            frame, persist=True, tracker=TRACKER,
                            imgsz=imgsz, conf=conf,
                            device=self.device, half=self.use_gpu, verbose=False,
                        )[0]
                        last_dets = self._extract(result)
                        inferred += 1

                        per_frame = defaultdict(int)
                        for d in last_dets:
                            name = self.names.get(d["cls"], str(d["cls"]))
                            per_frame[name] += 1
                            if d["id"] is not None:
                                unique_ids[name].add(d["id"])
                        for name, n in per_frame.items():
                            peak[name] = max(peak[name], n)
                            frames_with[name] += 1

                    try:
                        ff.stdin.write(self._annotate(frame, last_dets).tobytes())
                    except BrokenPipeError:
                        break
                    written += 1
            finally:
                cap.release()
                try:
                    ff.stdin.close()
                except Exception:
                    pass
                ff.wait()
                self.model.predictor = None

        elapsed = max(time.time() - t0, 1e-6)
        if ff.returncode != 0 or written == 0:
            raise RuntimeError("FFmpeg failed to encode the output video.")

        all_names = list(self.names.values())
        return {
            "counts": {n: int(peak.get(n, 0)) for n in all_names},
            "unique_tracks": {n: len(unique_ids.get(n, ())) for n in all_names},
            "frames_with_detection": {n: int(frames_with.get(n, 0)) for n in all_names},
            "frames_processed": written,
            "inference_frames": inferred,
            "fps": round(written / elapsed, 2),
            "video_fps": round(src_fps, 2),
            "resolution": f"{out_w}x{out_h}",
            "processing_seconds": round(elapsed, 2),
            "device": self.gpu_name,
        }