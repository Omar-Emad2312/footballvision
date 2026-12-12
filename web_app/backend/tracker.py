from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import cv2
from utils import get_center_of_bbox, get_bbox_width, get_foot_position

GK_COLOR = (255, 0, 255)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0)


def _cross_class_nms(xyxy: np.ndarray, conf: np.ndarray, iou_threshold: float = 0.50) -> np.ndarray:
    """Return boolean keep mask after class-agnostic NMS sorted by confidence."""
    n = len(xyxy)
    if n <= 1:
        return np.ones(n, dtype=bool)
    order = np.argsort(-conf)
    keep = np.zeros(n, dtype=bool)
    suppressed = np.zeros(n, dtype=bool)
    ious = _box_iou_matrix(xyxy, xyxy)
    for idx in order:
        if suppressed[idx]:
            continue
        keep[idx] = True
        suppressed |= (ious[idx] >= iou_threshold)
    return keep


def _green_pitch_mask(frame: np.ndarray) -> np.ndarray:
    """Fast HSV mask highlighting pitch grass pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([25, 25, 25], dtype=np.uint8)
    upper = np.array([96, 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper) > 0


def is_scene_cut(prev_frame: np.ndarray | None, curr_frame: np.ndarray) -> bool:
    """Detect hard camera cuts between frames using HSV histogram + frame diff."""
    if prev_frame is None or prev_frame.shape != curr_frame.shape:
        return False
    small_prev = cv2.resize(prev_frame, (160, 90), interpolation=cv2.INTER_AREA)
    small_curr = cv2.resize(curr_frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv_prev = cv2.cvtColor(small_prev, cv2.COLOR_BGR2HSV)
    hsv_curr = cv2.cvtColor(small_curr, cv2.COLOR_BGR2HSV)
    hist_prev = cv2.calcHist([hsv_prev], [0, 1], None, [24, 16], [0, 180, 0, 256])
    hist_curr = cv2.calcHist([hsv_curr], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist_prev, hist_prev)
    cv2.normalize(hist_curr, hist_curr)
    corr = float(cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL))
    mean_diff = float(np.mean(np.abs(small_curr.astype(np.float32) - small_prev.astype(np.float32))))
    return corr < 0.55 and mean_diff > 26.0


def clean_ball_tracks(
    ball_frames: list[dict],
    fps: float = 25.0,
    frame_stride: int = 1,
    scene_cuts: set[int] | None = None,
    max_interp_seconds: float = 0.24,
) -> tuple[list[dict], list[dict]]:
    """Filter ball teleport outliers and interpolate only short occluded gaps.

    Returns (cleaned_raw, short_interpolated):
    - cleaned_raw: outliers removed, no synthetic positions.
    - short_interpolated: short gaps (<= max_interp_seconds) linearly filled
      within the same scene segment for smooth overlay and resilient contact checks.
    """
    n = len(ball_frames)
    if n == 0:
        return [], []

    cuts = sorted(c for c in (scene_cuts or set()) if 0 < c < n)
    boundaries = [0] + cuts + [n]
    eff_fps = max(1.0, float(fps) / max(1, int(frame_stride)))
    max_gap_samples = max(1, int(round(max_interp_seconds * eff_fps)))
    # Plausible max ball speed in 1280px broadcast space (~1500 px/sec -> ~60 px/frame @ 25fps)
    max_step_per_sec = 1750.0

    cleaned_raw = [{} for _ in range(n)]
    short_interp = [{} for _ in range(n)]

    for seg_start, seg_end in zip(boundaries[:-1], boundaries[1:]):
        pts: list[tuple[int, np.ndarray]] = []
        for idx in range(seg_start, seg_end):
            ball = ball_frames[idx].get(1)
            if ball is not None and len(ball.get("bbox", [])) == 4:
                pts.append((idx, np.asarray(ball["bbox"], dtype=np.float64)))

        if not pts:
            continue

        # Remove isolated single-frame teleport outliers relative to neighbors
        keep = [True] * len(pts)
        for k, (idx, box) in enumerate(pts):
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
            prev_ok = next_ok = True
            if k > 0:
                p_idx, p_box = pts[k - 1]
                dt = max(1, idx - p_idx) / eff_fps
                pcx, pcy = (p_box[0] + p_box[2]) * 0.5, (p_box[1] + p_box[3]) * 0.5
                prev_ok = np.hypot(cx - pcx, cy - pcy) <= max(95.0, max_step_per_sec * dt)
            if k + 1 < len(pts):
                n_idx, n_box = pts[k + 1]
                dt = max(1, n_idx - idx) / eff_fps
                ncx, ncy = (n_box[0] + n_box[2]) * 0.5, (n_box[1] + n_box[3]) * 0.5
                next_ok = np.hypot(cx - ncx, cy - ncy) <= max(95.0, max_step_per_sec * dt)

            if not prev_ok and not next_ok:
                # Both neighbors disagree with this point -> check if neighbors agree with each other
                if k > 0 and k + 1 < len(pts):
                    p_idx, p_box = pts[k - 1]
                    n_idx, n_box = pts[k + 1]
                    dt_pn = max(1, n_idx - p_idx) / eff_fps
                    pcx, pcy = (p_box[0] + p_box[2]) * 0.5, (p_box[1] + p_box[3]) * 0.5
                    ncx, ncy = (n_box[0] + n_box[2]) * 0.5, (n_box[1] + n_box[3]) * 0.5
                    if np.hypot(ncx - pcx, ncy - pcy) <= max(110.0, max_step_per_sec * dt_pn):
                        keep[k] = False

        valid_pts = [pt for pt, ok in zip(pts, keep) if ok]
        for idx, box in valid_pts:
            entry = {1: {"bbox": box.tolist()}}
            cleaned_raw[idx] = entry
            short_interp[idx] = {1: {"bbox": box.tolist()}}

        # Interpolate only short occluded gaps within the same scene segment
        for (i0, b0), (i1, b1) in zip(valid_pts[:-1], valid_pts[1:]):
            gap = i1 - i0 - 1
            if 1 <= gap <= max_gap_samples:
                c0 = ((b0[0] + b0[2]) * 0.5, (b0[1] + b0[3]) * 0.5)
                c1 = ((b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5)
                dt = (i1 - i0) / eff_fps
                if np.hypot(c1[0] - c0[0], c1[1] - c0[1]) <= max(120.0, max_step_per_sec * dt):
                    for step in range(1, gap + 1):
                        alpha = step / (gap + 1)
                        interp_box = ((1.0 - alpha) * b0 + alpha * b1).tolist()
                        short_interp[i0 + step] = {1: {"bbox": interp_box, "interpolated": True}}

    return cleaned_raw, short_interp


class Tracker:
    def __init__(self, model_path, imgsz=960, conf=0.25, device=None, half=False):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half
        self._id_offset = 0
        self._max_raw_id = 0
        self._prev_frame = None
        self.reset_tracker()

    def reset_tracker(self, frame_rate=30, keep_id_offset=False):
        effective_fps = max(1, int(round(frame_rate)))
        if keep_id_offset:
            self._id_offset += self._max_raw_id + 1
        else:
            self._id_offset = 0
            self._prev_frame = None
        self._max_raw_id = 0
        min_consec = 3 if effective_fps >= 20 else (2 if effective_fps >= 10 else 1)
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.38,
            lost_track_buffer=max(30, int(round(effective_fps * 3.5))),
            minimum_matching_threshold=0.80,
            frame_rate=effective_fps,
            minimum_consecutive_frames=min_consec,
        )

    def add_position_to_tracks(self, tracks):
        for object_name, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    if object_name == 'ball':
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object_name][frame_num][track_id]['position'] = position

    def interpolate_ball_positions(self, ball_positions, fps=25.0, frame_stride=1, scene_cuts=None):
        _, smoothed = clean_ball_tracks(
            ball_positions, fps=fps, frame_stride=frame_stride, scene_cuts=scene_cuts
        )
        return smoothed

    def detect_frames(self, frames, imgsz=None, conf=None):
        batch_size = 16
        # Run YOLO slightly lower than activation conf so ByteTrack's second-stage
        # association can recover occluded players and catch small fast balls.
        base_conf = self.conf if conf is None else float(conf)
        infer_conf = min(base_conf, 0.14)
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i + batch_size],
                imgsz=imgsz or self.imgsz,
                conf=infer_conf,
                iou=0.55,
                device=self.device,
                half=self.half,
                verbose=False,
            )
            detections += detections_batch
        return detections

    def _filter_frame_detections(
        self,
        frame: np.ndarray,
        det_sv: sv.Detections,
        cls_names_inv: dict[str, int],
        person_conf_floor: float = 0.18,
        ball_conf_floor: float = 0.16,
    ) -> tuple[sv.Detections, list[float] | None, float]:
        """Clean raw YOLO detections: cross-class person NMS, ball disambiguation, pitch filter."""
        frame_h, frame_w = frame.shape[:2]
        ball_class = cls_names_inv.get("ball")
        person_classes = {
            cid for name, cid in cls_names_inv.items()
            if name in {"player", "goalkeeper", "referee"}
        }

        green_mask = _green_pitch_mask(frame)
        green_ratio = float(green_mask.mean())
        is_wide_pitch = green_ratio >= 0.25

        # 1. Select best plausible ball detection
        best_ball_box = None
        if ball_class is not None and len(det_sv) > 0:
            ball_mask = (det_sv.class_id == ball_class) & (det_sv.confidence >= ball_conf_floor)
            ball_dets = det_sv[ball_mask]
            if len(ball_dets) > 0:
                valid_balls = []
                for idx in range(len(ball_dets)):
                    x1, y1, x2, y2 = ball_dets.xyxy[idx]
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    aspect = bw / bh
                    if not (0.45 <= aspect <= 2.2):
                        continue
                    if is_wide_pitch and max(bw, bh) > frame_h * 0.10:
                        continue
                    valid_balls.append((float(ball_dets.confidence[idx]), ball_dets.xyxy[idx]))
                if valid_balls:
                    valid_balls.sort(key=lambda item: item[0], reverse=True)
                    best_ball_box = valid_balls[0][1].tolist()

        # 2. Filter person detections (player / goalkeeper / referee)
        if len(det_sv) == 0:
            return det_sv[np.zeros(0, dtype=bool)], best_ball_box, green_ratio

        person_indices = []
        for idx in range(len(det_sv)):
            cid = int(det_sv.class_id[idx])
            score = float(det_sv.confidence[idx])
            if cid not in person_classes or score < person_conf_floor:
                continue

            x1, y1, x2, y2 = det_sv.xyxy[idx]
            bw, bh = float(x2 - x1), float(y2 - y1)
            if bw < 6.0 or bh < 14.0:
                continue
            if bw > frame_w * 0.70 or bh > frame_h * 0.96:
                continue
            aspect_h_w = bh / max(bw, 1.0)
            if aspect_h_w < 0.65 or aspect_h_w > 5.5:
                continue

            # Reject bogus person boxes drawn directly on top of the football
            if best_ball_box is not None:
                iou_ball = float(_box_iou_matrix(
                    np.asarray([[x1, y1, x2, y2]], dtype=np.float32),
                    np.asarray([best_ball_box], dtype=np.float32),
                )[0, 0])
                if iou_ball >= 0.38:
                    continue
                bx1, by1, bx2, by2 = best_ball_box
                ball_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                inter_x = max(0.0, min(x2, bx2) - max(x1, bx1))
                inter_y = max(0.0, min(y2, by2) - max(y1, by1))
                if (inter_x * inter_y) / ball_area > 0.75 and (bw * bh) <= ball_area * 3.5:
                    continue

            # In wide pitch shots, reject spectators/staff high in the stands with no grass near feet
            if is_wide_pitch:
                fx1 = max(0, int(x1 - bw * 0.45))
                fx2 = min(frame_w, int(x2 + bw * 0.45))
                fy1 = max(0, int(y2 - bh * 0.15))
                fy2 = min(frame_h, int(y2 + bh * 0.60))
                if fx2 > fx1 and fy2 > fy1:
                    foot_green = float(green_mask[fy1:fy2, fx1:fx2].mean())
                    if foot_green < 0.06 and y2 < frame_h * 0.45:
                        continue

            person_indices.append(idx)

        if not person_indices:
            return det_sv[np.zeros(len(det_sv), dtype=bool)], best_ball_box, green_ratio

        person_dets = det_sv[np.asarray(person_indices, dtype=int)]
        # Suppress cross-class duplicates (e.g. same person detected as both player & goalkeeper/referee)
        nms_keep = _cross_class_nms(person_dets.xyxy, person_dets.confidence, iou_threshold=0.50)
        return person_dets[nms_keep], best_ball_box, green_ratio

    def get_object_tracks(
        self,
        frames,
        read_from_stub=False,
        stub_path=None,
        imgsz=None,
        conf=None,
        frame_rate=30.0,
    ):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            print(f"Loading tracks from stub: {stub_path}")
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            if "goalkeepers" not in tracks:
                tracks["goalkeepers"] = [{} for _ in tracks["players"]]
            if "scene_cuts" not in tracks:
                tracks["scene_cuts"] = []
            return tracks

        detections = self.detect_frames(frames, imgsz=imgsz, conf=conf)
        person_floor = min(0.20, max(0.14, (self.conf if conf is None else float(conf)) * 0.85))

        tracks = {
            "players": [],
            "goalkeepers": [],
            "referees": [],
            "ball": [],
            "scene_cuts": [],
            "green_ratios": [],
        }

        for frame_num, (frame, detection) in enumerate(zip(frames, detections)):
            if is_scene_cut(self._prev_frame, frame):
                self.reset_tracker(frame_rate=frame_rate, keep_id_offset=True)
                tracks["scene_cuts"].append(frame_num)
            self._prev_frame = frame

            cls_names = detection.names
            cls_names_inv = {str(v).lower(): k for k, v in cls_names.items()}
            detection_supervision = sv.Detections.from_ultralytics(detection)

            clean_persons, best_ball_box, green_ratio = self._filter_frame_detections(
                frame, detection_supervision, cls_names_inv, person_conf_floor=person_floor
            )
            tracks["green_ratios"].append(green_ratio)

            detection_with_tracks = self.tracker.update_with_detections(clean_persons)

            tracks["players"].append({})
            tracks["goalkeepers"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                det_conf = float(frame_detection[2]) if frame_detection[2] is not None else 1.0
                cls_id = int(frame_detection[3])
                raw_track_id = frame_detection[4]
                if raw_track_id is None:
                    continue
                raw_tid = int(raw_track_id)
                if raw_tid > self._max_raw_id:
                    self._max_raw_id = raw_tid
                track_id = raw_tid + self._id_offset

                entry = {"bbox": bbox, "conf": det_conf}
                if cls_id == cls_names_inv.get('player'):
                    tracks["players"][frame_num][track_id] = entry
                elif 'goalkeeper' in cls_names_inv and cls_id == cls_names_inv['goalkeeper']:
                    entry["is_gk_hint"] = True
                    tracks["players"][frame_num][track_id] = entry
                elif cls_id == cls_names_inv.get('referee'):
                    tracks["referees"][frame_num][track_id] = entry

            if best_ball_box is not None:
                tracks["ball"][frame_num][1] = {"bbox": best_ball_box}

        if stub_path is not None:
            os.makedirs(os.path.dirname(stub_path) or ".", exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)
            print(f"Saved tracks stub: {stub_path}")

        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        color = tuple(int(c) for c in color)
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        rectangle_width = 40
        rectangle_height = 20
        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (y2 - rectangle_height // 2) + 15
        y2_rect = (y2 + rectangle_height // 2) + 15

        if track_id is not None:
            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED
            )

            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        return frame

    def draw_traingle(self, frame, bbox, color):
        color = tuple(int(c) for c in color)
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20],
        ], dtype=np.int32)
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)
        return frame

    def draw_goalkeeper_label(self, frame, bbox, color):
        color = tuple(int(c) for c in color)
        x, _ = get_center_of_bbox(bbox)
        y = int(bbox[1]) - 8
        cv2.putText(frame, "GK", (int(x) - 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, "GK", (int(x) - 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return frame

    def draw_possession_overlay(self, frame, frame_num, frame_assignments):
        h, w = frame.shape[:2]
        x1 = int(w * 0.68)
        y1 = int(h * 0.78)
        x2 = int(w * 0.99)
        y2 = int(h * 0.97)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        assigned = [t for t in frame_assignments[:frame_num + 1] if t in (1, 2)]
        team_1_num_frames = sum(1 for t in assigned if t == 1)
        team_2_num_frames = sum(1 for t in assigned if t == 2)
        total = max(1, len(assigned))
        team_1 = team_1_num_frames / total
        team_2 = team_2_num_frames / total

        cv2.putText(
            frame,
            f"Team 1 Possession: {team_1 * 100:.1f}%",
            (x1 + 20, y1 + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )
        cv2.putText(
            frame,
            f"Team 2 Possession: {team_2 * 100:.1f}%",
            (x1 + 20, y1 + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )
        return frame

    def draw_annotations(self, video_frames, tracks, frame_assignments=None):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            goalkeeper_dict = tracks.get("goalkeepers", [{} for _ in video_frames])[frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)
                if player.get('has_ball', False):
                    frame = self.draw_traingle(frame, player["bbox"], (0, 0, 255))

            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))

            for track_id, ball in ball_dict.items():
                frame = self.draw_traingle(frame, ball["bbox"], (0, 255, 0))

            if frame_assignments is not None:
                frame = self.draw_possession_overlay(frame, frame_num, frame_assignments)

            output_video_frames.append(frame)

        return output_video_frames
