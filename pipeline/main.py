import os
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tracker import Tracker, clean_ball_tracks
from team_assigner import TeamAssigner

# ----------------------------- CONFIG -----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
YOUTUBE_URL = "https://www.youtube.com/watch?v=TSIV7SW8nq8"
CLIP_START = "55:40"
CLIP_END = "56:10"

_DEFAULT_WEIGHTS = ROOT_DIR / "runs/detect/football_detector_v2-3/weights/best.pt"
_WEBAPP_WEIGHTS = ROOT_DIR / "web_app/backend/weights/best.pt"
MODEL_PATH = str(_DEFAULT_WEIGHTS if _DEFAULT_WEIGHTS.exists() else _WEBAPP_WEIGHTS)
VIDEO_PATH = str(ROOT_DIR / "input_videos/clip.mp4")       # same clip every run (downloaded once)
STUB_PATH = str(ROOT_DIR / "stubs/track_stubs.pkl")        # delete this file if you change the clip
OUTPUT_PATH = str(ROOT_DIR / "output_videos/output.avi")

# Possession & pass settings (in seconds so any FPS behaves identically)
INITIAL_CONTROL_SECONDS = 0.12
SWITCH_CONTROL_SECONDS = 0.32
LOOSE_HOLD_SECONDS = 0.45
PASS_CONFIRM_SECONDS = 0.08
PASS_MAX_GAP_SECONDS = 4.0
PASS_COOLDOWN_SECONDS = 0.40
MAX_CONTACT_SCORE = 1.55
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
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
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


def _contact_score(ball_center, ball_box, player):
    x1, y1, x2, y2 = map(float, player["bbox"])
    width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    fx, fy = player.get("position", ((x1 + x2) * 0.5, y1 + 0.92 * height))
    bx1, by1, bx2, by2 = map(float, ball_box)
    bw, bh = max(0.0, bx2 - bx1), max(0.0, by2 - by1)
    rx = max(12.0, width * 0.65, height * 0.10) + bw * 0.5
    ry = max(10.0, height * 0.18) + bh * 0.5
    return float(np.hypot((ball_center[0] - float(fx)) / rx, (ball_center[1] - float(fy)) / ry))


def compute_possession(tracks, ball_frames, fps, scene_cuts=None):
    """Return the team (1, 2 or None) in possession for every frame."""
    fps = float(fps) if fps and fps > 0 else 25.0
    initial_n = max(1, int(round(INITIAL_CONTROL_SECONDS * fps)))
    switch_n = max(1, int(round(SWITCH_CONTROL_SECONDS * fps)))
    hold_n = max(1, int(round(LOOSE_HOLD_SECONDS * fps)))
    cuts = set(scene_cuts or ())

    assignments = []
    current = None
    cand, cand_count = None, 0
    since_close = 10 ** 6

    for i, players in enumerate(tracks["players"]):
        if i in cuts:
            current = None
            cand, cand_count = None, 0
            since_close = 10 ** 6

        ball = ball_frames[i].get(1)
        if ball is None:
            since_close += 1
            cand, cand_count = None, 0
            assignments.append(current if current is not None and since_close <= hold_n else None)
            continue

        x1, y1, x2, y2 = map(float, ball["bbox"])
        ball_c = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        scored = []
        if players:
            for p in players.values():
                if p.get("team") not in (1, 2):
                    continue
                scored.append((_contact_score(ball_c, ball["bbox"], p), int(p["team"])))

        scored.sort(key=lambda item: item[0])
        team = None
        if scored and scored[0][0] <= MAX_CONTACT_SCORE:
            best_score, best_team = scored[0]
            contested = any(
                score - best_score <= max(0.22, best_score * 0.18)
                for score, t in scored[1:]
                if t != best_team and score <= MAX_CONTACT_SCORE
            )
            if not contested:
                team = best_team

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
                needed = initial_n if current is None else switch_n
                if cand_count >= needed:
                    current = team
                    cand, cand_count = None, 0

        assignments.append(current if current is not None and since_close <= hold_n else None)

    return assignments


def compute_passes(tracks, ball_frames, fps, scene_cuts=None):
    """Count same-team passes between distinct tracked players."""
    fps = float(fps) if fps and fps > 0 else 25.0
    confirm_n = max(2, int(round(PASS_CONFIRM_SECONDS * fps)))
    max_gap_frames = max(2, int(np.ceil(PASS_MAX_GAP_SECONDS * fps)))
    cooldown_frames = max(2, int(np.ceil(PASS_COOLDOWN_SECONDS * fps)))
    cuts = set(scene_cuts or ())

    pass_counts = {1: 0, 2: 0}
    last_pid = None
    last_team = None
    last_ball_pos = None
    last_control_frame = None
    cand_pid = None
    cand_count = 0
    cand_misses = 0
    cand_first_pos = None
    cand_first_frame = None
    last_pass_frame = -(10 ** 6)

    def reset_cand():
        nonlocal cand_pid, cand_count, cand_misses, cand_first_pos, cand_first_frame
        cand_pid = None
        cand_count = 0
        cand_misses = 0
        cand_first_pos = None
        cand_first_frame = None

    for i, players in enumerate(tracks["players"]):
        if i in cuts:
            last_pid = None
            last_team = None
            last_ball_pos = None
            last_control_frame = None
            reset_cand()

        ball = ball_frames[i].get(1)
        if ball is None:
            if cand_pid is not None:
                cand_misses += 1
                if cand_misses > 1:
                    reset_cand()
            continue

        bx1, by1, bx2, by2 = map(float, ball["bbox"])
        ball_c = ((bx1 + bx2) * 0.5, (by1 + by2) * 0.5)

        scored = []
        for pid, p in players.items():
            if p.get("team") not in (1, 2):
                continue
            scored.append((_contact_score(ball_c, ball["bbox"], p), int(p["team"]), pid, p))

        scored.sort(key=lambda item: item[0])
        if not scored or scored[0][0] > MAX_CONTACT_SCORE:
            if cand_pid is not None:
                cand_misses += 1
                if cand_misses > 1:
                    reset_cand()
            continue

        best_score, best_team, best_pid, best_p = scored[0]
        contested = any(
            score - best_score <= max(0.22, best_score * 0.18)
            for score, t, _, _ in scored[1:]
            if t != best_team and score <= MAX_CONTACT_SCORE
        )
        ambiguous = any(
            score - best_score <= 0.12
            for score, t, pid, _ in scored[1:]
            if t == best_team and pid != best_pid and score <= MAX_CONTACT_SCORE
        )
        if contested or ambiguous:
            reset_cand()
            continue

        if best_pid == last_pid:
            last_team = best_team
            last_ball_pos = ball_c
            last_control_frame = i
            reset_cand()
            continue

        if best_pid == cand_pid:
            cand_count += 1
            cand_misses = 0
        else:
            cand_pid = best_pid
            cand_count = 1
            cand_misses = 0
            cand_first_pos = ball_c
            cand_first_frame = i

        if cand_count >= confirm_n:
            if (
                last_pid is not None
                and last_team == best_team
                and last_control_frame is not None
                and cand_first_frame is not None
                and (cand_first_frame - last_control_frame) <= max_gap_frames
                and (cand_first_frame - last_pass_frame) >= cooldown_frames
            ):
                bbox_w = max(1.0, float(best_p["bbox"][2]) - float(best_p["bbox"][0]))
                min_ball_move = max(24.0, 0.85 * bbox_w)
                ball_moved = (
                    float(np.hypot(
                        cand_first_pos[0] - last_ball_pos[0],
                        cand_first_pos[1] - last_ball_pos[1],
                    ))
                    if last_ball_pos is not None and cand_first_pos is not None else 0.0
                )
                prev_p = players.get(last_pid)
                distinct_players = (
                    prev_p is not None
                    and float(np.hypot(
                        prev_p["position"][0] - best_p["position"][0],
                        prev_p["position"][1] - best_p["position"][1],
                    )) >= max(28.0, 1.0 * bbox_w)
                    and ball_moved >= max(14.0, 0.45 * bbox_w)
                )
                if ball_moved >= min_ball_move or distinct_players:
                    pass_counts[best_team] += 1
                    last_pass_frame = cand_first_frame

            last_pid = best_pid
            last_team = best_team
            last_ball_pos = ball_c
            last_control_frame = i
            reset_cand()

    return pass_counts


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
    print("frames:", len(frames), "fps:", fps)

    tracker = Tracker(MODEL_PATH)
    tracks = tracker.get_object_tracks(frames, read_from_stub=True, stub_path=STUB_PATH, frame_rate=fps)
    scene_cuts = set(tracks.get("scene_cuts", []))

    # Goalkeepers are merged into players; exclude GK-hinted tracks from outfield GMM fit
    # and assign their team spatially by nearest defenders so their kit color doesn't misassign them.
    gk_hint_counts = {}
    total_counts = {}
    for frame_players in tracks["players"]:
        for tid, info in frame_players.items():
            total_counts[tid] = total_counts.get(tid, 0) + 1
            if info.get("is_gk_hint"):
                gk_hint_counts[tid] = gk_hint_counts.get(tid, 0) + 1
    distinct_kit_ids = {
        tid for tid, tot in total_counts.items()
        if gk_hint_counts.get(tid, 0) >= max(2, int(tot * 0.30))
    }
    outfield_tracks = [
        {tid: info for tid, info in frame_players.items() if tid not in distinct_kit_ids}
        for frame_players in tracks["players"]
    ]

    tracker.add_position_to_tracks(tracks)

    # Clean ball outliers and interpolate only short occluded gaps
    _, smoothed_ball = clean_ball_tracks(tracks["ball"], fps=fps, scene_cuts=scene_cuts)
    tracks["ball"] = smoothed_ball

    # Teams (LAB torso GMM trained on outfield tracks, locked per track_id)
    assigner = TeamAssigner()
    assigner.assign_team_color(frames, outfield_tracks)
    assigner.assign_teams_majority_vote(frames, tracks["players"])

    # Re-assign distinct-kit players (goalkeepers) to the team whose defenders they play beside
    if distinct_kit_ids:
        from collections import Counter
        votes = {tid: Counter() for tid in distinct_kit_ids}
        for frame_players in tracks["players"]:
            outfield = [
                (p["position"][0], p["position"][1], p["team"])
                for pid, p in frame_players.items()
                if pid not in distinct_kit_ids and p.get("team") in (1, 2)
            ]
            if len(outfield) < 2:
                continue
            for tid in distinct_kit_ids:
                if tid in frame_players:
                    gx, gy = frame_players[tid]["position"]
                    nearest = sorted(outfield, key=lambda o: (o[0] - gx) ** 2 + (o[1] - gy) ** 2)[:3]
                    for _, _, t in nearest:
                        votes[tid][t] += 1
        for tid, counter in votes.items():
            if counter:
                team = counter.most_common(1)[0][0]
                color = tuple(int(c) for c in assigner.team_colors[team])
                for frame_players in tracks["players"]:
                    if tid in frame_players:
                        frame_players[tid]["team"] = team
                        frame_players[tid]["team_color"] = color

    # Possession & passes
    assignments = compute_possession(tracks, smoothed_ball, fps, scene_cuts=scene_cuts)
    pass_counts = compute_passes(tracks, smoothed_ball, fps, scene_cuts=scene_cuts)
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
        if total > 0:
            p1 = round(s1 / total * 100.0, 1)
            p2 = round(100.0 - p1, 1)
        else:
            p1, p2 = 0.0, 0.0
        draw_scoreboard(frame, "TEAM 1", "TEAM 2", c1, c2, p1, p2, assignments[i], lo)

    save_video(output_frames, OUTPUT_PATH, fps)
    print("saved:", OUTPUT_PATH)

    # Final report + CSV
    total = sec[1] + sec[2]
    print("========== MATCH STATS ==========")
    if total > 0:
        pct1 = round(sec[1] / total * 100.0, 1)
        pct2 = round(100.0 - pct1, 1)
    else:
        pct1, pct2 = 0.0, 0.0
    print(f"Team 1: {sec[1]:.2f}s ({pct1:.1f}%) | Passes: {pass_counts[1]}")
    print(f"Team 2: {sec[2]:.2f}s ({pct2:.1f}%) | Passes: {pass_counts[2]}")
    print(f"Loose ball: {loose:.2f}s")
    print("=================================")

    pd.DataFrame({"frame": range(len(assignments)), "team_in_possession": assignments}) \
        .to_csv(ROOT_DIR / "team_possession_log.csv", index=False)
    print("saved: team_possession_log.csv")


if __name__ == "__main__":
    main()
