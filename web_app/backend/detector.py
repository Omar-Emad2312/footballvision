"""
detector.py - YOLO inference, tracking, annotation and H.264 encoding.
"""
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tracker import Tracker, _box_iou_matrix, clean_ball_tracks
from team_assigner import TeamAssigner
from football_analytics import (
    build_dynamic_heatmap_series,
    count_passes_by_sample,
    possession_by_sample,
)

BASE_DIR = Path(__file__).resolve().parent

# ---- Configuration (override with environment variables) --------------------
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "weights" / "best.pt"))
DEFAULT_IMGSZ = int(os.getenv("IMGSZ", "960"))
DEFAULT_CONF = float(os.getenv("CONF", "0.25"))
DEFAULT_STRIDE = int(os.getenv("FRAME_STRIDE", "1"))
MAX_OUTPUT_WIDTH = int(os.getenv("MAX_OUTPUT_WIDTH", "1280"))
INFER_BATCH_SIZE = int(os.getenv("INFER_BATCH_SIZE", "16"))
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


def _assign_distinct_kit_player_teams(
    detections_by_sample: list[list[dict]],
    distinct_kit_ids: set[int],
    track_teams: dict[int, int],
) -> None:
    """Assign players wearing a distinct kit (e.g. goalkeepers) to the team they defend with.

    Uses both their defending side of the pitch (compared to each team's median x)
    and proximity to the nearest outfield defenders so team assignment stays accurate
    even in zoomed-in penalty-box shots.
    """
    near_votes: dict[int, Counter] = defaultdict(Counter)
    side_votes: dict[int, Counter] = defaultdict(Counter)

    for sample in detections_by_sample:
        outfield = []
        team_xs = {0: [], 1: []}
        targets = []
        for d in sample:
            tid = d.get("id")
            if tid is None or d.get("name") != "player":
                continue
            cx = (float(d["box"][0]) + float(d["box"][2])) * 0.5
            cy = float(d["box"][3])
            if tid in distinct_kit_ids:
                targets.append((tid, cx, cy))
            elif tid in track_teams:
                team = track_teams[tid]
                outfield.append((cx, cy, team))
                team_xs[team].append(cx)

        if not targets or len(outfield) < 2:
            continue

        mean0 = float(np.median(team_xs[0])) if team_xs[0] else None
        mean1 = float(np.median(team_xs[1])) if team_xs[1] else None

        for tid, tx, ty in targets:
            # Vote from the 3 nearest outfield players (strongest signal in penalty-box shots)
            nearest = sorted(outfield, key=lambda p: (p[0] - tx) ** 2 + (p[1] - ty) ** 2)[:3]
            for _, _, team in nearest:
                near_votes[tid][team] += 1
            # Vote from team horizontal side when teams are clearly separated left vs right
            if mean0 is not None and mean1 is not None and abs(mean0 - mean1) >= 40.0:
                closer_side = 0 if abs(tx - mean0) <= abs(tx - mean1) else 1
                side_votes[tid][closer_side] += 1

    for tid in distinct_kit_ids:
        combined = Counter()
        for team, count in near_votes.get(tid, {}).items():
            combined[team] += count * 2
        for team, count in side_votes.get(tid, {}).items():
            combined[team] += count
        if combined:
            track_teams[tid] = combined.most_common(1)[0][0]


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
                image_bgr, imgsz=imgsz, conf=conf, iou=0.55,
                device=self.device, half=self.use_gpu, verbose=False
            )[0]
        import supervision as sv
        cls_names_inv = {str(v).lower(): int(k) for k, v in self.names.items()}
        det_sv = sv.Detections.from_ultralytics(result)
        clean_persons, best_ball_box, _ = self.pipeline._filter_frame_detections(
            image_bgr, det_sv, cls_names_inv,
            person_conf_floor=float(conf), ball_conf_floor=min(float(conf), 0.16),
        )
        dets = []
        for idx in range(len(clean_persons)):
            dets.append({
                "box": clean_persons.xyxy[idx],
                "cls": int(clean_persons.class_id[idx]),
                "conf": float(clean_persons.confidence[idx]),
                "id": None,
            })
        if best_ball_box is not None and "ball" in cls_names_inv:
            dets.append({
                "box": np.asarray(best_ball_box),
                "cls": cls_names_inv["ball"],
                "conf": 1.0,
                "id": None,
            })

        annotated = self._annotate(image_bgr.copy(), dets)
        cv2.imwrite(out_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        counts = defaultdict(int)
        for d in dets:
            counts[_display_category(self.names.get(d["cls"], str(d["cls"])))] += 1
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
        eff_fps = src_fps / frame_stride

        written = 0
        inferred = 0
        detections_by_sample: list[list[dict]] = []
        raw_ball_by_sample: list[dict] = []
        scene_cuts: set[int] = set()
        wide_frame_mask: list[bool] = []
        role_votes: dict[int, Counter] = defaultdict(Counter)
        gk_hint_votes: dict[int, int] = defaultdict(int)
        clean_kit_samples: dict[int, list[np.ndarray]] = defaultdict(list)
        fallback_kit_samples: dict[int, list[np.ndarray]] = defaultdict(list)
        team_assigner = TeamAssigner()
        class_ids = {str(name).lower(): int(cls_id) for cls_id, name in self.names.items()}
        player_cls_id = class_ids.get("player", class_ids.get("goalkeeper", 0))
        ref_cls_id = class_ids.get("referee", 0)
        ball_cls_id = class_ids.get("ball", 0)
        t0 = time.time()

        def process_batch(batch_frames: list[np.ndarray]):
            nonlocal inferred
            if not batch_frames:
                return
            tracked = self.pipeline.get_object_tracks(
                batch_frames, imgsz=imgsz, conf=conf, frame_rate=eff_fps
            )
            batch_offset = len(detections_by_sample)
            for local_cut in tracked.get("scene_cuts", []):
                scene_cuts.add(batch_offset + local_cut)

            green_ratios = tracked.get("green_ratios", [1.0] * len(batch_frames))
            for b_idx, frame in enumerate(batch_frames):
                p_dict = tracked["players"][b_idx]
                gk_dict = tracked["goalkeepers"][b_idx]
                r_dict = tracked["referees"][b_idx]
                b_dict = tracked["ball"][b_idx]

                person_items: list[tuple[int, str, list[float], float]] = []
                for tid, info in p_dict.items():
                    tid_int = int(tid)
                    person_items.append((tid_int, "player", info["bbox"], info.get("conf", 1.0)))
                    role_votes[tid_int]["player"] += 1
                    if info.get("is_gk_hint"):
                        gk_hint_votes[tid_int] += 1
                for tid, info in gk_dict.items():
                    tid_int = int(tid)
                    person_items.append((tid_int, "player", info["bbox"], info.get("conf", 1.0)))
                    role_votes[tid_int]["player"] += 1
                    gk_hint_votes[tid_int] += 1
                for tid, info in r_dict.items():
                    person_items.append((int(tid), "referee", info["bbox"], info.get("conf", 1.0)))
                    role_votes[int(tid)]["referee"] += 1

                boxes_arr = (
                    np.asarray([item[2] for item in person_items], dtype=np.float32)
                    if person_items else np.zeros((0, 4), dtype=np.float32)
                )
                iou_mat = _box_iou_matrix(boxes_arr, boxes_arr)
                if len(iou_mat) > 0:
                    np.fill_diagonal(iou_mat, 0.0)

                heights = [item[2][3] - item[2][1] for item in person_items if item[1] != "referee"]
                med_h = float(np.median(heights)) if heights else 0.0
                is_wide = green_ratios[b_idx] >= 0.20 and med_h <= out_h * 0.38
                wide_frame_mask.append(is_wide)

                sample_dets = []
                for p_idx, (tid, role, box, score) in enumerate(person_items):
                    bh = box[3] - box[1]
                    max_overlap = float(iou_mat[p_idx].max()) if len(iou_mat) > 1 else 0.0
                    if role in {"player", "goalkeeper"} and bh <= out_h * 0.45:
                        if max_overlap < 0.15 and len(clean_kit_samples[tid]) < 15:
                            color = team_assigner.get_player_color(frame, box)
                            if not np.allclose(color, 0):
                                clean_kit_samples[tid].append(color)
                        elif len(clean_kit_samples[tid]) == 0 and len(fallback_kit_samples[tid]) < 10:
                            color = team_assigner.get_player_color(frame, box)
                            if not np.allclose(color, 0):
                                fallback_kit_samples[tid].append(color)

                    cls_id = ref_cls_id if role == "referee" else player_cls_id
                    sample_dets.append({
                        "box": np.asarray(box, dtype=np.float64),
                        "cls": cls_id,
                        "name": role,
                        "conf": score,
                        "id": tid,
                    })

                raw_ball_by_sample.append(dict(b_dict))
                detections_by_sample.append(sample_dets)
                inferred += 1

        with self.lock:
            self.model.predictor = None
            self.pipeline.reset_tracker(frame_rate=eff_fps)
            batch_buf: list[np.ndarray] = []
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or (max_frames and written >= max_frames):
                        break
                    if (out_w, out_h) != (frame.shape[1], frame.shape[0]):
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    if written % frame_stride == 0:
                        batch_buf.append(frame)
                        if len(batch_buf) >= INFER_BATCH_SIZE:
                            process_batch(batch_buf)
                            batch_buf = []
                    written += 1
                if batch_buf:
                    process_batch(batch_buf)
            finally:
                cap.release()
                self.model.predictor = None

        if written == 0 or not detections_by_sample:
            raise ValueError("Video contained no readable frames.")

        stable_role = {tid: counts.most_common(1)[0][0] for tid, counts in role_votes.items()}
        player_ids = {tid for tid, role in stable_role.items() if role == "player"}
        # Tracks with distinct GK kits are still treated as regular players,
        # but excluded from outfield color clustering and matched spatially to their team.
        distinct_kit_ids = {
            tid for tid in player_ids
            if gk_hint_votes.get(tid, 0) >= max(2, int(role_votes[tid]["player"] * 0.30))
        }
        outfield_ids = player_ids - distinct_kit_ids

        for sample in detections_by_sample:
            for d in sample:
                tid = d.get("id")
                if tid is not None and tid in stable_role:
                    role = stable_role[tid]
                    d["name"] = role
                    d["cls"] = ref_cls_id if role == "referee" else player_cls_id

        _, smoothed_balls = clean_ball_tracks(
            raw_ball_by_sample, fps=src_fps, frame_stride=frame_stride, scene_cuts=scene_cuts
        )
        for sample_dets, b_dict in zip(detections_by_sample, smoothed_balls):
            ball = b_dict.get(1)
            if ball is not None:
                sample_dets.append({
                    "box": np.asarray(ball["bbox"], dtype=np.float64),
                    "cls": ball_cls_id,
                    "name": "ball",
                    "conf": 1.0,
                    "id": None,
                })

        peak = defaultdict(int)
        sum_counts = defaultdict(int)
        unique_ids = defaultdict(set)
        frames_with = defaultdict(int)
        for sample_dets in detections_by_sample:
            per_frame = defaultdict(int)
            for d in sample_dets:
                cat = _display_category(self.names.get(d["cls"], str(d["cls"])))
                per_frame[cat] += 1
                if d["id"] is not None:
                    unique_ids[cat].add(d["id"])
            for cat, n in per_frame.items():
                peak[cat] = max(peak[cat], n)
                sum_counts[cat] += n
                frames_with[cat] += 1

        kit_samples = {}
        for tid in player_ids:
            samples = clean_kit_samples.get(tid) or fallback_kit_samples.get(tid)
            if samples:
                kit_samples[tid] = samples

        try:
            outfield_samples = {tid: s for tid, s in kit_samples.items() if tid in outfield_ids}
            fit_samples = outfield_samples if len(outfield_samples) >= 2 else kit_samples
            if len(fit_samples) < 2:
                raise ValueError("Need samples from at least two player tracks.")
            team_assigner.assign_team_color_from_samples(fit_samples)
            track_teams = team_assigner.assign_teams_from_color_samples(outfield_samples or kit_samples)

            # Also catch any distinct-kit player (e.g. goalkeeper missed by YOLO's gk label)
            # whose LAB kit color is a strong outlier from both outfield teams and sits at an extreme end.
            if team_assigner.gmm is not None and len(outfield_ids) >= 4:
                means = team_assigner.gmm.means_
                for tid, samples in kit_samples.items():
                    if tid in distinct_kit_ids:
                        continue
                    med = np.median(np.vstack(samples), axis=0)
                    min_dist = float(np.linalg.norm(means - med[None, :], axis=1).min())
                    if min_dist >= 28.0:
                        distinct_kit_ids.add(tid)

            if distinct_kit_ids:
                _assign_distinct_kit_player_teams(detections_by_sample, distinct_kit_ids, track_teams)
                unresolved = {
                    tid: kit_samples[tid]
                    for tid in distinct_kit_ids
                    if tid not in track_teams and tid in kit_samples
                }
                if unresolved:
                    track_teams.update(team_assigner.assign_teams_from_color_samples(unresolved))
        except ValueError:
            track_teams = {}

        team_colors = (
            _parse_team_color(team1_color, (92, 103, 215)),
            _parse_team_color(team2_color, (217, 128, 154)),
        )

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
                        "position": ((x1 + x2) * 0.5, y1 + 0.92 * (y2 - y1)),
                    }
                elif name == "ball":
                    ball_tracks[1] = {"bbox": detection["box"].tolist()}
            sampled_players.append(player_tracks)
            sampled_balls.append(ball_tracks)

        sample_possession = possession_by_sample(
            sampled_players,
            sampled_balls,
            frame_stride=frame_stride,
            fps=src_fps,
            scene_cuts=scene_cuts,
        )
        passes = count_passes_by_sample(
            sampled_players,
            sampled_balls,
            frame_stride=frame_stride,
            fps=src_fps,
            scene_cuts=scene_cuts,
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
        if possession_frames > 0:
            team1_pct = round(100.0 * team_possession[0] / possession_frames, 1)
            team2_pct = round(100.0 - team1_pct, 1)
        else:
            team1_pct = None
            team2_pct = None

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
            detections_by_sample,
            track_teams,
            out_w,
            out_h,
            src_fps,
            frame_stride,
            written,
            wide_frame_mask=wide_frame_mask,
        )
        all_names = list(dict.fromkeys(_display_category(name) for name in self.names.values()))
        return {
            "counts": {n: int(peak.get(n, 0)) for n in all_names},
            "avg_counts": {n: round(sum_counts.get(n, 0) / max(inferred, 1), 1) for n in all_names},
            "unique_tracks": {n: len(unique_ids.get(n, ())) for n in all_names},
            "frames_with_detection": {n: int(frames_with.get(n, 0)) for n in all_names},
            "detection_rate_percent": {
                n: round(100.0 * frames_with.get(n, 0) / max(inferred, 1), 1) for n in all_names
            },
            "frames_processed": written,
            "inference_frames": inferred,
            "scene_cuts_detected": len(scene_cuts),
            "fps": round(written / elapsed, 2),
            "video_fps": round(src_fps, 2),
            "resolution": f"{out_w}x{out_h}",
            "processing_seconds": round(elapsed, 2),
            "device": self.gpu_name,
            "team_assignment": {
                "available": bool(track_teams),
                "method": "CIE LAB torso GMM clustering on isolated outfield tracks with spatial goalkeeper assignment",
                "team1_tracks": sum(team == 0 for team in track_teams.values()),
                "team2_tracks": sum(team == 1 for team in track_teams.values()),
            },
            "possession": {
                "available": possession_frames > 0,
                "team1_percent": team1_pct,
                "team2_percent": team2_pct,
                "team1_seconds": round(team_possession[0] / src_fps, 2),
                "team2_seconds": round(team_possession[1] / src_fps, 2),
                "loose_seconds": round((written - possession_frames) / src_fps, 2),
                "observed_frames": possession_frames,
                "unassigned_frames": written - possession_frames,
                "coverage_percent": round(100.0 * possession_frames / written, 1) if written else 0.0,
                "method": "FPS-scaled ball-to-foot proximity, contested-touch filtering, scene-cut reset",
            },
            "passes": passes,
            "heatmaps": heatmaps,
        }
