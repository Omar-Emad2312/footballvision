from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import cv2
from utils import get_center_of_bbox, get_bbox_width, get_foot_position

GK_COLOR = (255, 0, 255)


class Tracker:
    def __init__(self, model_path, imgsz=640, conf=0.1, device=None, half=False):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half
        self.reset_tracker()

    def reset_tracker(self, frame_rate=30):
        effective_fps = max(1, int(round(frame_rate)))
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.2,
            lost_track_buffer=max(30, int(round(effective_fps * 5))),
            minimum_matching_threshold=0.9,
            frame_rate=effective_fps,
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

    def interpolate_ball_positions(self, ball_positions):
        if not ball_positions:
            return []
        ball_rows = [x.get(1, {}).get('bbox', []) for x in ball_positions]
        if not any(len(row) == 4 for row in ball_rows):
            return [{} for _ in ball_positions]
        df_ball_positions = pd.DataFrame(
            [row if len(row) == 4 else [np.nan, np.nan, np.nan, np.nan] for row in ball_rows],
            columns=['x1', 'y1', 'x2', 'y2'],
            dtype=float,
        )

        cx = (df_ball_positions['x1'] + df_ball_positions['x2']) / 2
        cy = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        med_x = cx.rolling(15, center=True, min_periods=1).median()
        med_y = cy.rolling(15, center=True, min_periods=1).median()
        outliers = ((cx - med_x).abs() > 80) | ((cy - med_y).abs() > 80)
        df_ball_positions[outliers] = float('nan')

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()
        df_ball_positions = df_ball_positions.ffill()

        result = []
        for row in df_ball_positions.to_numpy().tolist():
            if any(np.isnan(v) for v in row):
                result.append({})
            else:
                result.append({1: {"bbox": row}})
        return result

    def detect_frames(self, frames, imgsz=None, conf=None):
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i + batch_size],
                imgsz=imgsz or self.imgsz,
                conf=self.conf if conf is None else conf,
                device=self.device,
                half=self.half,
                verbose=False,
            )
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None,
                          imgsz=None, conf=None):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            print(f"Loading tracks from stub: {stub_path}")
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            if "goalkeepers" not in tracks:
                tracks["goalkeepers"] = [{} for _ in tracks["players"]]
            return tracks

        detections = self.detect_frames(frames, imgsz=imgsz, conf=conf)

        tracks = {
            "players": [],
            "goalkeepers": [],
            "referees": [],
            "ball": []
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {str(v).lower(): k for k, v in cls_names.items()}

            detection_supervision = sv.Detections.from_ultralytics(detection)
            ball_class = cls_names_inv.get('ball')
            if ball_class is not None:
                non_ball_dets = detection_supervision[detection_supervision.class_id != ball_class]
            else:
                non_ball_dets = detection_supervision
            detection_with_tracks = self.tracker.update_with_detections(non_ball_dets)

            tracks["players"].append({})
            tracks["goalkeepers"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]
                if track_id is None:
                    continue

                if cls_id == cls_names_inv.get('player'):
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}

                if 'goalkeeper' in cls_names_inv and cls_id == cls_names_inv['goalkeeper']:
                    tracks["goalkeepers"][frame_num][track_id] = {"bbox": bbox}

                if cls_id == cls_names_inv.get('referee'):
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            ball_mask = (detection_supervision.class_id == ball_class
                         if ball_class is not None
                         else np.zeros(len(detection_supervision), dtype=bool))
            ball_dets = detection_supervision[ball_mask]
            if len(ball_dets) > 0:
                best = ball_dets.confidence.argmax()
                tracks["ball"][frame_num][1] = {"bbox": ball_dets.xyxy[best].tolist()}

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

    def draw_line_label(self, frame, bbox, line_name, color):
        if not line_name:
            return frame
        color = tuple(int(c) for c in color)
        x, _ = get_center_of_bbox(bbox)
        y2 = int(bbox[3])
        text = str(line_name)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = int(x - tw // 2)
        ty = y2 + 42
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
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
                frame = self.draw_line_label(frame, player["bbox"], player.get("line"), color)
                if player.get('has_ball', False):
                    frame = self.draw_traingle(frame, player["bbox"], (0, 0, 255))

            for track_id, gk in goalkeeper_dict.items():
                frame = self.draw_ellipse(frame, gk["bbox"], GK_COLOR, track_id)
                frame = self.draw_goalkeeper_label(frame, gk["bbox"], GK_COLOR)

            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))

            for track_id, ball in ball_dict.items():
                frame = self.draw_traingle(frame, ball["bbox"], (0, 255, 0))

            if frame_assignments is not None:
                frame = self.draw_possession_overlay(frame, frame_num, frame_assignments)

            output_video_frames.append(frame)

        return output_video_frames
