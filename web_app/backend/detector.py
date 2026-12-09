"""
detector.py - YOLO inference, tracking, annotation and H.264 encoding.
"""
import os
import re
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tracker import Tracker
from team_assigner import TeamAssigner
from football_analytics import (
    add_tactical_zones,
    build_dynamic_heatmap_series,
    count_passes_by_sample,
    possession_by_sample,
    tactical_summary,
)

BASE_DIR = Path(__file__).resolve().parent

# ---- Configuration (override with environment variables) --------------------
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "weights" / "best.pt"))
DEFAULT_IMGSZ = int(os.getenv("IMGSZ", "900"))
DEFAULT_CONF = float(os.getenv("CONF", "0.20"))
DEFAULT_STRIDE = int(os.getenv("FRAME_STRIDE", "1"))
MAX_OUTPUT_WIDTH = int(os.getenv("MAX_OUTPUT_WIDTH", "1280"))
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


def _get_ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _parse_team_color(value: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Convert a CSS #RRGGBB color to OpenCV BGR."""
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return fallback
    return (int(value[5:7], 16), int(value[3:5], 16), int(value[1:3], 16))


def _display_category(name: str) -> str:
    return "player" if name.lower() in {"player", "goalkeeper"} else name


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

        self.pipeline = Tracker(
            model_path, imgsz=DEFAULT_IMGSZ, conf=DEFAULT_CONF,
            device=self.device, half=self.use_gpu,
        )
        self.model = self.pipeline.model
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
            self.model.predictor = None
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

    def _annotate(self, frame: np.ndarray, dets: list,
                  track_teams: dict[int, int] | None = None,
                  team_colors: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None) -> np.ndarray:
        frame_h, frame_w = frame.shape[:2]
        scale = max(frame.shape[1] / 1280.0, 0.5)
        thick = max(int(round(1.6 * scale)), 1)
        font_scale = 0.5 * scale
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            name = self.names.get(d["cls"], str(d["cls"]))
            team = track_teams.get(d["id"]) if track_teams and d["id"] is not None else None
            category = _display_category(name).lower()

            if category == "player":
                color = team_colors[team] if team is not None and team_colors else (220, 225, 215)
                center_x = min(max((x1 + x2) // 2, 0), frame_w - 1)
                ring_y = min(max(y2 + max(2, int(2 * scale)), 0), frame_h - 5)
                box_w = max(x2 - x1, 12)
                axes = (max(9, int(box_w * 0.34)), max(4, int(box_w * 0.075)))
                cv2.ellipse(frame, (center_x, ring_y), axes, 0, 14, 346, color, thick, cv2.LINE_AA)
                if d["id"] is not None:
                    label = str(d["id"])
                    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    pad_x, pad_y = max(3, int(4 * scale)), max(2, int(2 * scale))
                    label_w, label_h = tw + pad_x * 2, th + base + pad_y * 2
                    label_x = min(max(center_x - label_w // 2, 0), max(0, frame_w - label_w))
                    baseline = min(frame_h - base - pad_y - 1, ring_y + axes[1] + th + pad_y + 2)
                    label_top = max(0, baseline - th - base - pad_y)
                    fill = tuple(int(channel * 0.86) for channel in color) if team is not None else (232, 233, 226)
                    luminance = 0.114 * fill[0] + 0.587 * fill[1] + 0.299 * fill[2]
                    text_color = (18, 20, 17) if luminance > 148 else (246, 247, 240)
                    cv2.rectangle(frame, (label_x, label_top), (label_x + label_w, baseline + pad_y), fill, -1)
                    cv2.putText(frame, label, (label_x + pad_x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale, text_color, 1, cv2.LINE_AA)
            elif category == "ball":
                marker_color = (72, 232, 78)
                point_x = min(max((x1 + x2) // 2, 0), frame_w - 1)
                point_y = min(max((y1 + y2) // 2, 0), frame_h - 1)
                size = max(6, int(8 * scale))
                triangle = np.array([
                    [point_x - size, point_y - 2 * size],
                    [point_x + size, point_y - 2 * size],
                    [point_x, point_y],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [triangle], marker_color, cv2.LINE_AA)
                cv2.polylines(frame, [triangle], True, (22, 27, 21), thick, cv2.LINE_AA)
            elif category == "referee":
                center_x = min(max((x1 + x2) // 2, 0), frame_w - 1)
                ring_y = min(max(y2 + max(2, int(2 * scale)), 0), frame_h - 5)
                box_w = max(x2 - x1, 12)
                axes = (max(9, int(box_w * 0.34)), max(4, int(box_w * 0.075)))
                cv2.ellipse(frame, (center_x, ring_y), axes, 0, 14, 346, (0, 225, 255), thick, cv2.LINE_AA)
            else:
                color = self._color(d["cls"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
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
            counts[_display_category(self.names.get(d["cls"], str(d["cls"]))) ] += 1
        categories = list(dict.fromkeys(_display_category(name) for name in self.names.values()))
        return {
            "counts": {n: counts.get(n, 0) for n in categories},
            "detections": [
                {"class": _display_category(self.names.get(d["cls"], str(d["cls"]))),
                 "confidence": round(d["conf"], 3),
                 "box": [round(float(v), 1) for v in d["box"]]}
                for d in dets
            ],
        }

    # ------------------------------------------------------------------ video
    def process_video(self, in_path: str, out_path: str,
                      imgsz: int = DEFAULT_IMGSZ, conf: float = DEFAULT_CONF,
                      frame_stride: int = DEFAULT_STRIDE, max_seconds: float = 0,
                      team1_color: str = "#d7665c", team2_color: str = "#9a80d9") -> dict:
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
        out_w = max(2, int(src_w * ratio) // 2 * 2)
        out_h = max(2, int(src_h * ratio) // 2 * 2)
        max_frames = int(max_seconds * src_fps) if max_seconds and max_seconds > 0 else 0

        peak = defaultdict(int)
        unique_ids = defaultdict(set)
        frames_with = defaultdict(int)
        written = 0
        inferred = 0
        last_dets: list = []
        detections_by_sample: list[list[dict]] = []
        kit_samples: dict[int, list[np.ndarray]] = defaultdict(list)
        outfield_ids: set[int] = set()
        team_assigner = TeamAssigner()
        class_ids = {str(name).lower(): int(cls_id) for cls_id, name in self.names.items()}
        player_cls_id = class_ids.get("player", class_ids.get("goalkeeper", 0))
        t0 = time.time()

        with self.lock:
            self.model.predictor = None
            self.pipeline.reset_tracker(frame_rate=src_fps / frame_stride)
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or (max_frames and written >= max_frames):
                        break
                    if (out_w, out_h) != (frame.shape[1], frame.shape[0]):
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    if written % frame_stride == 0:
                        tracked = self.pipeline.get_object_tracks(
                            [frame], imgsz=imgsz, conf=conf
                        )
                        outfield_tracks = tracked["players"][0]
                        outfield_ids.update(int(tid) for tid in outfield_tracks)
                        frame_tracks = dict(outfield_tracks)
                        frame_tracks.update(tracked.get("goalkeepers", [{}])[0])
                        last_dets = []
                        for track_id, player in frame_tracks.items():
                            box = player["bbox"]
                            name = "player"
                            color = team_assigner.get_player_color(frame, box)
                            if not np.allclose(color, 0) and len(kit_samples[track_id]) < 15:
                                kit_samples[track_id].append(color)
                            last_dets.append({"box": np.asarray(box), "cls": player_cls_id,
                                              "name": name, "conf": 1.0, "id": int(track_id)})
                        for track_id, referee in tracked["referees"][0].items():
                            last_dets.append({"box": np.asarray(referee["bbox"]),
                                              "cls": class_ids.get("referee", 0), "name": "referee",
                                              "conf": 1.0, "id": int(track_id)})
                        for ball in tracked["ball"][0].values():
                            last_dets.append({"box": np.asarray(ball["bbox"]),
                                              "cls": class_ids.get("ball", 0), "name": "ball",
                                              "conf": 1.0, "id": None})
                        inferred += 1

                        per_frame = defaultdict(int)
                        for d in last_dets:
                            name = _display_category(self.names.get(d["cls"], str(d["cls"])))
                            per_frame[name] += 1
                            if d["id"] is not None:
                                unique_ids[name].add(d["id"])
                        for name, n in per_frame.items():
                            peak[name] = max(peak[name], n)
                            frames_with[name] += 1

                        detections_by_sample.append(last_dets)
                    written += 1
            finally:
                cap.release()
                self.model.predictor = None

        if written == 0 or not detections_by_sample:
            raise ValueError("Video contained no readable frames.")

        try:
            kit_samples = {track_id: samples for track_id, samples in kit_samples.items() if samples}
            outfield_samples = {
                track_id: samples for track_id, samples in kit_samples.items() if track_id in outfield_ids
            }
            fit_samples = outfield_samples if len(outfield_samples) >= 2 else kit_samples
            if len(fit_samples) < 2:
                raise ValueError("Need samples from at least two player tracks.")
            team_assigner.assign_team_color_from_samples(fit_samples)
            track_teams = team_assigner.assign_teams_from_color_samples(kit_samples)
        except ValueError:
            track_teams = {}
        team_colors = (_parse_team_color(team1_color, (92, 103, 215)),
                       _parse_team_color(team2_color, (217, 128, 154)))

        sampled_players = []
        sampled_balls = []
        for sample in detections_by_sample:
            player_tracks = {}
            ball_tracks = {}
            for detection in sample:
                name = detection.get("name", "").lower()
                if name in {"player", "goalkeeper"} and detection["id"] is not None:
                    box = detection["box"].tolist()
                    x1, y1, x2, y2 = box
                    player_tracks[detection["id"]] = {
                        "bbox": box,
                        "team": track_teams.get(detection["id"]),
                        "position": ((x1 + x2) / 2, y1 + 0.92 * (y2 - y1)),
                    }
                elif name == "ball":
                    ball_tracks[1] = {"bbox": detection["box"].tolist()}
            sampled_players.append(player_tracks)
            sampled_balls.append(ball_tracks)

        sample_possession = possession_by_sample(
            sampled_players, sampled_balls, frame_stride=frame_stride
        )
        passes = count_passes_by_sample(
            sampled_players, sampled_balls, frame_stride=frame_stride, fps=src_fps
        )
        possessor_by_frame = [
            sample_possession[min(frame // frame_stride, len(sample_possession) - 1)]
            for frame in range(written)
        ] if sample_possession else [None] * written
        team_possession = [0, 0]
        for team in possessor_by_frame:
            if team in (0, 1):
                team_possession[team] += 1
        possession_frames = sum(team_possession)

        tactical_counts = add_tactical_zones(detections_by_sample, track_teams, out_w)
        tactics = tactical_summary(tactical_counts)

        # Re-read the source so team clusters discovered across the full clip
        # can be applied consistently to the annotated output from its first frame.
        ffmpeg_exe = _get_ffmpeg_exe()
        if not ffmpeg_exe:
            raise RuntimeError("FFmpeg is not installed or could not be found.")
        ffmpeg_cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
            "-r", f"{src_fps:.3f}", "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path,
        ]
        ff = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        output_cap = cv2.VideoCapture(in_path)
        output_frame = 0
        try:
            while output_frame < written:
                ok, frame = output_cap.read()
                if not ok:
                    break
                if (out_w, out_h) != (frame.shape[1], frame.shape[0]):
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                sample_index = min(output_frame // frame_stride, len(detections_by_sample) - 1)
                annotated = self._annotate(frame, detections_by_sample[sample_index], track_teams, team_colors)
                ff.stdin.write(annotated.tobytes())
                output_frame += 1
        except BrokenPipeError:
            pass
        finally:
            output_cap.release()
            try:
                ff.stdin.close()
            except Exception:
                pass
            ff.wait()

        elapsed = max(time.time() - t0, 1e-6)
        if ff.returncode != 0 or written == 0 or output_frame != written:
            raise RuntimeError("FFmpeg failed to encode the output video.")

        heatmaps = build_dynamic_heatmap_series(
            detections_by_sample, track_teams, out_w, out_h, src_fps,
            frame_stride, written,
        )
        all_names = list(dict.fromkeys(_display_category(name) for name in self.names.values()))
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
            "team_assignment": {
                "available": bool(track_teams),
                "method": "shared TeamAssigner kit-color clustering and majority vote",
                "team1_tracks": sum(team == 0 for team in track_teams.values()),
                "team2_tracks": sum(team == 1 for team in track_teams.values()),
            },
            "possession": {
                "available": possession_frames > 0,
                "team1_percent": round(100 * team_possession[0] / possession_frames, 1) if possession_frames else None,
                "team2_percent": round(100 * team_possession[1] / possession_frames, 1) if possession_frames else None,
                "observed_frames": possession_frames,
                "unassigned_frames": written - possession_frames,
                "coverage_percent": round(100 * possession_frames / written, 1) if written else 0.0,
                "method": "scaled ball-to-foot proximity, contested-touch filtering, delayed switches, short loose-ball hold",
            },
            "passes": passes,
            "tactics": tactics,
            "heatmaps": heatmaps,
        }
