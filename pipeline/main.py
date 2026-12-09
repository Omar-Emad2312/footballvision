import os
import sys
import subprocess
from collections import Counter, deque
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tracker import Tracker
from team_assigner import TeamAssigner

# ----------------------------- CONFIG -----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
YOUTUBE_URL = "https://www.youtube.com/watch?v=TSIV7SW8nq8"
CLIP_START = "55:40"
CLIP_END = "56:10"

MODEL_PATH = str(ROOT_DIR / "runs/detect/football_detector_v2-3/weights/best.pt")
VIDEO_PATH = str(ROOT_DIR / "input_videos/clip.mp4")       # same clip every run (downloaded once)
STUB_PATH = str(ROOT_DIR / "stubs/track_stubs.pkl")        # delete this file if you change the clip
OUTPUT_PATH = str(ROOT_DIR / "output_videos/output.avi")

# Possession settings
MIN_DIST = 50          # px: minimum distance from ball to a player's feet to count as "close"
DIST_RATIO = 0.5       # or half of the player's height, whichever is bigger
SWITCH_FRAMES = 8      # the other team must be closest for this many frames to take possession
HOLD_FRAMES = 10       # keep possession for this many frames when the ball is not close to anyone
BALL_HOLD = 5          # reuse the last seen ball position for this many frames if the ball is missed

# Tactical lines settings (x position in the image)
TEAM_DIRECTIONS = {1: "right", 2: "left"}   # change if the teams attack the other way
DEFENSE_END = 0.35
MIDFIELD_END = 0.70
LINE_SMOOTH = 15
LINE_COLORS = {"DEF": (255, 100, 0), "MID": (0, 220, 255), "FWD": (0, 80, 255)}  # BGR
# ------------------------------------------------------------------


def download_clip(video_path):
    os.makedirs(os.path.dirname(video_path) or ".", exist_ok=True)
    subprocess.run([
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=1080][ext=mp4]",
        "--download-sections", f"*{CLIP_START}-{CLIP_END}",
        "-o", video_path,
        YOUTUBE_URL,
    ], check=True)


def read_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"Video contained no readable frames: {path}")
    return frames, fps


def save_video(frames, path, fps):
    if not frames:
        raise ValueError("Cannot save an empty video.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def compute_possession(tracks, raw_ball, fps):
    """
    Returns a list with the team (1, 2 or None) in possession for every frame.
    - the ball must be close to a player's feet
    - possession only switches after SWITCH_FRAMES in a row
    - a loose ball keeps the last possession for HOLD_FRAMES, then becomes None
    """
    assignments = []
    current = None
    cand, cand_count = None, 0
    since_close = 10 ** 6
    last_ball, ball_age = None, 10 ** 6

    for i, players in enumerate(tracks["players"]):
        ball = raw_ball[i].get(1)
        if ball is not None:
            x1, y1, x2, y2 = ball["bbox"]
            last_ball = ((x1 + x2) / 2, (y1 + y2) / 2)
            ball_age = 0
        else:
            ball_age += 1
        ball_c = last_ball if ball_age <= BALL_HOLD else None

        team = None
        if ball_c is not None and players:
            best_d, best_p = None, None
            for p in players.values():
                if p.get("team") is None:
                    continue
                fx, fy = p["position"]
                d = float(np.hypot(ball_c[0] - fx, ball_c[1] - fy))
                if best_d is None or d < best_d:
                    best_d, best_p = d, p
            if best_p is not None:
                bbox_h = best_p["bbox"][3] - best_p["bbox"][1]
                if best_d <= max(MIN_DIST, DIST_RATIO * bbox_h):
                    team = int(best_p["team"])

        if team is None:
            since_close += 1
            cand, cand_count = None, 0
        else:
            since_close = 0
            if team == current:
                cand, cand_count = None, 0
            else:
                if team == cand:
                    cand_count += 1
                else:
                    cand, cand_count = team, 1
                needed = 3 if current is None else SWITCH_FRAMES
                if cand_count >= needed:
                    current = team
                    cand, cand_count = None, 0

        if current is not None and since_close <= HOLD_FRAMES:
            assignments.append(current)
        else:
            assignments.append(None)

    return assignments


def compute_passes(tracks, raw_ball, fps):
    """Count same-team passes between distinct tracked players."""
    pass_counts = {1: 0, 2: 0}
    last_pid = None
    last_team = None
    last_ball_pos = None
    last_control_frame = None
    cand_pid = None
    cand_count = 0
    last_pass_frame = -(10 ** 6)
    max_gap_frames = max(1, int(round(4.0 * fps)))
    cooldown_frames = max(2, int(round(0.35 * fps)))

    for i, players in enumerate(tracks["players"]):
        ball = raw_ball[i].get(1)
        if ball is None:
            cand_pid, cand_count = None, 0
            continue

        bx1, by1, bx2, by2 = ball["bbox"]
        ball_c = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)

        best_d, second_d, best_pid, best_p = None, None, None, None
        for pid, p in players.items():
            if p.get("team") not in (1, 2):
                continue
            fx, fy = p["position"]
            d = float(np.hypot(ball_c[0] - fx, ball_c[1] - fy))
            if best_d is None or d < best_d:
                second_d = best_d
                best_d, best_pid, best_p = d, pid, p
            elif second_d is None or d < second_d:
                second_d = d

        if best_p is None:
            cand_pid, cand_count = None, 0
            continue

        bbox_w = best_p["bbox"][2] - best_p["bbox"][0]
        bbox_h = best_p["bbox"][3] - best_p["bbox"][1]
        if best_d > max(MIN_DIST, DIST_RATIO * bbox_h):
            cand_pid, cand_count = None, 0
            continue
        if second_d is not None and (second_d - best_d) < 8.0:
            cand_pid, cand_count = None, 0
            continue

        best_team = int(best_p["team"])
        if best_pid == last_pid:
            cand_pid, cand_count = None, 0
            last_ball_pos = ball_c
            last_control_frame = i
            continue

        if best_pid == cand_pid:
            cand_count += 1
        else:
            cand_pid, cand_count = best_pid, 1

        if cand_count >= 2:
            if (
                last_pid is not None
                and last_team == best_team
                and last_control_frame is not None
                and (i - last_control_frame) <= max_gap_frames
                and (i - last_pass_frame) >= cooldown_frames
            ):
                ball_moved = (
                    float(np.hypot(ball_c[0] - last_ball_pos[0], ball_c[1] - last_ball_pos[1]))
                    if last_ball_pos is not None else 0.0
                )
                prev_p = players.get(last_pid)
                distinct_players = (
                    prev_p is not None
                    and float(np.hypot(
                        prev_p["position"][0] - best_p["position"][0],
                        prev_p["position"][1] - best_p["position"][1],
                    )) >= max(25.0, 0.8 * bbox_w)
                )
                if ball_moved >= max(25.0, 0.8 * bbox_w) or distinct_players:
                    pass_counts[best_team] += 1
                    last_pass_frame = i

            last_pid = best_pid
            last_team = best_team
            last_ball_pos = ball_c
            last_control_frame = i
            cand_pid, cand_count = None, 0

    return pass_counts


def classify_line(bbox, team_id, frame_width):
    direction = TEAM_DIRECTIONS.get(team_id)
    if direction is None:
        return "?"
    cx = (bbox[0] + bbox[2]) / 2.0
    nx = float(np.clip(cx / frame_width, 0, 1))
    progress = nx if direction == "right" else 1 - nx
    if progress < DEFENSE_END:
        return "DEF"
    if progress < MIDFIELD_END:
        return "MID"
    return "FWD"


def add_tactical_lines(tracks, frame_width):
    history = {}
    for players in tracks["players"]:
        for pid, p in players.items():
            raw = classify_line(p["bbox"], p.get("team"), frame_width)
            hist = history.setdefault(pid, deque(maxlen=LINE_SMOOTH))
            hist.append(raw)
            p["line"] = Counter(hist).most_common(1)[0][0]


def draw_tactical_lines(frame, players):
    """Connect the feet of players in the same team and line (DEF / MID / FWD)."""
    groups = {}
    for p in players.values():
        team = p.get("team")
        line = p.get("line")
        if team is None or line not in LINE_COLORS:
            continue
        x1, y1, x2, y2 = p["bbox"]
        groups.setdefault((int(team), line), []).append((int((x1 + x2) / 2), int(y2)))

    for (team, line), pts in groups.items():
        color = LINE_COLORS[line]
        pts = sorted(pts, key=lambda q: q[0])
        if len(pts) >= 2:
            poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [poly], False, color, 3, cv2.LINE_AA)
        else:
            cv2.circle(frame, pts[0], 7, color, 2)

    # Legend
    y = 80
    for name, color in LINE_COLORS.items():
        cv2.line(frame, (20, y - 5), (55, y - 5), color, 4)
        cv2.putText(frame, name, (65, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        y += 28
    return frame


def draw_scoreboard(frame, name1, name2, c1, c2, pct1, pct2, active, loose_seconds):
    h, w = frame.shape[:2]
    bar_w = min(820, w - 40)
    bar_h = 45
    x1, y1 = (w - bar_w) // 2, 15
    x2, y2 = x1 + bar_w, y1 + bar_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    cv2.rectangle(frame, (x1 + 8, y1 + 8), (x1 + 26, y2 - 8), c1, -1)
    t1 = f"{name1}: {pct1:.1f}%"
    if active == 1:
        cv2.rectangle(frame, (x1 + 30, y1 + 4), (x1 + 255, y2 - 4), c1, 2)
        t1 = "> " + t1
    cv2.putText(frame, t1, (x1 + 35, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    div1 = x1 + 265
    cv2.line(frame, (div1, y1 + 8), (div1, y2 - 8), (100, 100, 100), 1)

    s2 = div1 + 15
    cv2.rectangle(frame, (s2, y1 + 8), (s2 + 18, y2 - 8), c2, -1)
    t2 = f"{name2}: {pct2:.1f}%"
    if active == 2:
        cv2.rectangle(frame, (s2 + 22, y1 + 4), (s2 + 245, y2 - 4), c2, 2)
        t2 = "> " + t2
    cv2.putText(frame, t2, (s2 + 26, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    div2 = s2 + 255
    cv2.line(frame, (div2, y1 + 8), (div2, y2 - 8), (100, 100, 100), 1)
    cv2.putText(frame, f"LOOSE BALL: {loose_seconds:.1f}s", (div2 + 15, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return frame


def main():
    os.makedirs(os.path.dirname(STUB_PATH), exist_ok=True)

    if not os.path.exists(VIDEO_PATH):
        download_clip(VIDEO_PATH)
    frames, fps = read_video(VIDEO_PATH)
    frame_h, frame_w = frames[0].shape[:2]
    print("frames:", len(frames), "fps:", fps)

    tracker = Tracker(MODEL_PATH)
    tracks = tracker.get_object_tracks(frames, read_from_stub=True, stub_path=STUB_PATH)

    # Goalkeepers are treated as normal players (goalkeeper feature removed)
    for i in range(len(tracks["players"])):
        tracks["players"][i].update(tracks["goalkeepers"][i])
        tracks["goalkeepers"][i] = {}

    tracker.add_position_to_tracks(tracks)

    # Keep original ball detections (before interpolation) for possession
    raw_ball = list(tracks["ball"])
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Teams (fixed per track_id by majority vote)
    assigner = TeamAssigner()
    assigner.assign_team_color(frames, tracks["players"])
    assigner.assign_teams_majority_vote(frames, tracks["players"])

    # Tactical lines (DEF / MID / FWD)
    add_tactical_lines(tracks, frame_w)

    # Possession & passes
    assignments = compute_possession(tracks, raw_ball, fps)
    pass_counts = compute_passes(tracks, raw_ball, fps)
    dt = 1.0 / fps
    sec = {1: 0.0, 2: 0.0}
    loose = 0.0
    cum = []
    for a in assignments:
        if a in (1, 2):
            sec[a] += dt
        else:
            loose += dt
        cum.append((sec[1], sec[2], loose))

    # Draw
    output_frames = tracker.draw_annotations(frames, tracks)
    c1 = tuple(int(c) for c in assigner.team_colors[1])
    c2 = tuple(int(c) for c in assigner.team_colors[2])
    for i, frame in enumerate(output_frames):
        s1, s2, lo = cum[i]
        total = s1 + s2
        p1 = s1 / total * 100 if total > 0 else 0.0
        p2 = s2 / total * 100 if total > 0 else 0.0
        draw_tactical_lines(frame, tracks["players"][i])
        draw_scoreboard(frame, "TEAM 1", "TEAM 2", c1, c2, p1, p2, assignments[i], lo)

    save_video(output_frames, OUTPUT_PATH, fps)
    print("saved:", OUTPUT_PATH)

    # Final report + CSVs
    total = sec[1] + sec[2]
    print("========== POSSESSION ==========")
    for t in (1, 2):
        pct = sec[t] / total * 100 if total > 0 else 0.0
        print(f"Team {t}: {sec[t]:.2f}s ({pct:.1f}%) | Passes: {pass_counts[t]}")
    print(f"Loose ball: {loose:.2f}s")
    print("================================")

    pd.DataFrame({"frame": range(len(assignments)), "team_in_possession": assignments}) \
        .to_csv(ROOT_DIR / "team_possession_log.csv", index=False)

    rows = []
    for i, players in enumerate(tracks["players"]):
        for pid, p in players.items():
            rows.append({"frame": i, "player_id": pid, "team": p.get("team"), "line": p.get("line")})
    pd.DataFrame(rows).to_csv(ROOT_DIR / "player_tactical_lines.csv", index=False)
    print("saved: team_possession_log.csv, player_tactical_lines.csv")


if __name__ == "__main__":
    main()
 