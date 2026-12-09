"""Adapters for possession, tactical lines, and screen-space activity maps."""
from collections import Counter, deque
import base64

import cv2
import numpy as np
from tactical_lines import classify_player_line

SWITCH_FRAMES = 8
HOLD_FRAMES = 10
MAX_CONTACT_SCORE = 1.55
LINE_SMOOTH = 15
POINT_SMOOTH = 5
LINE_COLORS = {"DEF": (255, 100, 0), "MID": (0, 220, 255), "FWD": (0, 80, 255)}
TEAM_LINE_FALLBACKS = ((92, 103, 215), (217, 128, 154))
MAX_DYNAMIC_POINTS = 24


def _contact_score(ball_center, ball_box, player):
    """Scale ball-to-foot distance by player size and the detected ball size."""
    x1, y1, x2, y2 = map(float, player["bbox"])
    width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    foot_x, foot_y = player.get("position", ((x1 + x2) / 2, y1 + 0.92 * height))
    bx1, by1, bx2, by2 = map(float, ball_box)
    ball_w, ball_h = max(0.0, bx2 - bx1), max(0.0, by2 - by1)

    # Separate horizontal and vertical tolerances prevent a large player's
    # height from making an implausibly distant ball count as controlled.
    radius_x = max(12.0, width * 0.65, height * 0.10) + ball_w * 0.5
    radius_y = max(10.0, height * 0.18) + ball_h * 0.5
    dx = (ball_center[0] - float(foot_x)) / radius_x
    dy = (ball_center[1] - float(foot_y)) / radius_y
    return float(np.hypot(dx, dy))


def possession_by_sample(player_frames, ball_frames, frame_stride=1):
    """Estimate control from fresh ball detections, player scale, and time hysteresis.

    Unclear or contested contacts do not start a team switch. A previous team is
    retained briefly during loose play, matching the root project's approach.
    """
    stride = max(1, int(frame_stride))
    switch_n = max(1, int(np.ceil(SWITCH_FRAMES / stride)))
    hold_n = max(1, int(np.ceil(HOLD_FRAMES / stride)))
    initial_n = max(1, int(np.ceil(3 / stride)))
    assignments = []
    current = candidate = None
    candidate_count = 0
    since_close = 10**6

    for players, balls in zip(player_frames, ball_frames):
        ball = balls.get(1)
        if ball is None:
            # Do not infer a new touch from a stale ball location. Only preserve
            # an existing owner for the short loose/missed-ball grace period.
            since_close += 1
            candidate, candidate_count = None, 0
            assignments.append(current if current is not None and since_close <= hold_n else None)
            continue

        x1, y1, x2, y2 = map(float, ball["bbox"])
        ball_center = ((x1 + x2) / 2, (y1 + y2) / 2)
        scored = []
        if players:
            for player in players.values():
                team = player.get("team")
                if team not in (0, 1):
                    continue
                score = _contact_score(ball_center, ball["bbox"], player)
                scored.append((score, int(team)))

        scored.sort(key=lambda item: item[0])
        closest_team = None
        if scored and scored[0][0] <= MAX_CONTACT_SCORE:
            best_score, best_team = scored[0]
            same_frame_opponents = [
                score for score, team in scored[1:]
                if team != best_team and score <= MAX_CONTACT_SCORE
            ]
            contested = any(
                score - best_score <= max(0.22, best_score * 0.18)
                for score in same_frame_opponents
            )
            current_scores = [score for score, team in scored if team == current]
            current_score = min(current_scores) if current_scores else None
            has_clear_advantage = (
                current is None or current_score is None
                or current_score - best_score >= max(0.22, current_score * 0.18)
            )
            if not contested and (best_team == current or has_clear_advantage):
                closest_team = best_team

        if closest_team is None:
            since_close += 1
            candidate, candidate_count = None, 0
        else:
            since_close = 0
            if closest_team == current:
                candidate, candidate_count = None, 0
            else:
                if closest_team == candidate:
                    candidate_count += 1
                else:
                    candidate, candidate_count = closest_team, 1
                needed = initial_n if current is None else switch_n
                if candidate_count >= needed:
                    current = closest_team
                    candidate, candidate_count = None, 0

        assignments.append(current if current is not None and since_close <= hold_n else None)
    return assignments


def count_passes_by_sample(player_frames, ball_frames, frame_stride=1, fps=25.0):
    """Count completed same-team passes from ball-to-player control transfers.

    A pass is counted when confirmed ball control transfers from one tracked
    player to a different teammate on the same team within a bounded time gap,
    with either enough ball displacement or both players visibly separated so
    tracker ID switches on a single dribbler are filtered out.
    """
    stride = max(1, int(frame_stride))
    fps = float(fps) if fps and fps > 0 else 25.0
    confirm_n = max(1, int(np.ceil(2 / stride)))
    max_gap_samples = max(2, int(np.ceil(4.0 * fps / stride)))
    cooldown_samples = max(2, int(np.ceil(0.35 * fps / stride)))

    passes = [0, 0]
    events = []
    last_pid = None
    last_team = None
    last_ball_pos = None
    last_control_sample = None
    cand_pid = None
    cand_count = 0
    cand_first_pos = None
    cand_first_sample = None
    last_pass_sample = -(10**6)
    has_ball_detections = False
    has_team_players = False

    for sample_idx, (players, balls) in enumerate(zip(player_frames, ball_frames)):
        if players and any(p.get("team") in (0, 1) for p in players.values()):
            has_team_players = True

        ball = balls.get(1)
        if ball is None:
            cand_pid, cand_count = None, 0
            cand_first_pos, cand_first_sample = None, None
            continue

        has_ball_detections = True
        bx1, by1, bx2, by2 = map(float, ball["bbox"])
        ball_center = ((bx1 + bx2) * 0.5, (by1 + by2) * 0.5)

        scored = []
        if players:
            for track_id, player in players.items():
                team = player.get("team")
                if team not in (0, 1):
                    continue
                score = _contact_score(ball_center, ball["bbox"], player)
                scored.append((score, int(team), track_id, player))

        scored.sort(key=lambda item: item[0])
        if not scored or scored[0][0] > MAX_CONTACT_SCORE:
            cand_pid, cand_count = None, 0
            cand_first_pos, cand_first_sample = None, None
            continue

        best_score, best_team, best_id, best_player = scored[0]
        opponent_contested = any(
            score - best_score <= max(0.22, best_score * 0.18)
            for score, team, _, _ in scored[1:]
            if team != best_team and score <= MAX_CONTACT_SCORE
        )
        teammate_ambiguous = any(
            score - best_score <= 0.12
            for score, team, pid, _ in scored[1:]
            if team == best_team and pid != best_id and score <= MAX_CONTACT_SCORE
        )
        if opponent_contested or teammate_ambiguous:
            cand_pid, cand_count = None, 0
            cand_first_pos, cand_first_sample = None, None
            continue

        if best_id == last_pid:
            last_team = best_team
            last_ball_pos = ball_center
            last_control_sample = sample_idx
            cand_pid, cand_count = None, 0
            cand_first_pos, cand_first_sample = None, None
            continue

        if best_id == cand_pid:
            cand_count += 1
        else:
            cand_pid = best_id
            cand_count = 1
            cand_first_pos = ball_center
            cand_first_sample = sample_idx

        if cand_count >= confirm_n:
            if (
                last_pid is not None
                and last_team == best_team
                and last_control_sample is not None
                and cand_first_sample is not None
                and (cand_first_sample - last_control_sample) <= max_gap_samples
                and (cand_first_sample - last_pass_sample) >= cooldown_samples
            ):
                bx_w = max(1.0, float(best_player["bbox"][2]) - float(best_player["bbox"][0]))
                min_sep = max(24.0, 0.8 * bx_w)
                ball_moved = (
                    float(np.hypot(
                        cand_first_pos[0] - last_ball_pos[0],
                        cand_first_pos[1] - last_ball_pos[1],
                    ))
                    if last_ball_pos is not None and cand_first_pos is not None else 0.0
                )
                prev_player = players.get(last_pid) if players else None
                distinct_players = False
                if prev_player is not None:
                    px1, py1, px2, py2 = map(float, prev_player["bbox"])
                    prev_foot = prev_player.get("position", ((px1 + px2) * 0.5, py1 + 0.92 * (py2 - py1)))
                    rx1, ry1, rx2, ry2 = map(float, best_player["bbox"])
                    curr_foot = best_player.get("position", ((rx1 + rx2) * 0.5, ry1 + 0.92 * (ry2 - ry1)))
                    distinct_players = float(np.hypot(
                        float(prev_foot[0]) - float(curr_foot[0]),
                        float(prev_foot[1]) - float(curr_foot[1]),
                    )) >= min_sep

                if ball_moved >= min_sep or distinct_players:
                    passes[best_team] += 1
                    last_pass_sample = cand_first_sample
                    events.append({
                        "team": best_team + 1,
                        "from_player": int(last_pid),
                        "to_player": int(best_id),
                        "time_seconds": round(cand_first_sample * stride / fps, 2),
                    })

            last_pid = best_id
            last_team = best_team
            last_ball_pos = ball_center
            last_control_sample = sample_idx
            cand_pid, cand_count = None, 0
            cand_first_pos, cand_first_sample = None, None

    return {
        "available": bool(has_ball_detections and has_team_players),
        "team1_passes": int(passes[0]),
        "team2_passes": int(passes[1]),
        "total_passes": int(passes[0] + passes[1]),
        "events": events,
        "method": "ball-to-player control transfers between distinct teammates on the same team",
    }


def add_tactical_zones(sampled_detections, track_teams, frame_width,
                       team_directions=None, defense_end=0.35, midfield_end=0.70):
    """Attach smoothed DEF/MID/FWD labels to tracked player detections."""
    team_directions = team_directions or {1: "right", 2: "left"}
    histories = {}
    position_histories = {}
    counts = {0: Counter(), 1: Counter()}
    for detections in sampled_detections:
        for detection in detections:
            if detection.get("id") is None:
                continue
            cls_name = detection.get("name", "").lower()
            if cls_name not in {"player", "goalkeeper"}:
                continue
            team_idx = track_teams.get(detection["id"])
            if team_idx not in (0, 1):
                continue
            # Root tactical_lines.py numbers teams from 1; the web app maps 0/1.
            line_name = classify_player_line(
                detection["box"], team_idx + 1, frame_width, team_directions,
                defense_end=defense_end, midfield_end=midfield_end
            )
            line = {"Defense": "DEF", "Midfield": "MID", "Forward": "FWD"}.get(line_name, "Unknown")
            history = histories.setdefault(detection["id"], deque(maxlen=LINE_SMOOTH))
            history.append(line)
            stable_line = Counter(history).most_common(1)[0][0]
            detection["tactical_line"] = stable_line
            x1, y1, x2, y2 = map(float, detection["box"])
            feet = ((x1 + x2) * 0.5, y2)
            points = position_histories.setdefault(
                detection["id"], deque(maxlen=POINT_SMOOTH)
            )
            points.append(feet)
            detection["line_point"] = tuple(
                int(round(value)) for value in np.mean(np.asarray(points, dtype=float), axis=0)
            )
            counts[team_idx][stable_line] += 1
    return counts


def draw_tactical_lines(frame, detections, track_teams, team_colors=None):
    """Fit one team-shape segment through each positional line.

    The line is estimated from the tracked feet in each screen-space depth
    group. No edges are drawn between different groups or individual players.
    """
    groups = {}
    frame_h, frame_w = frame.shape[:2]
    for detection in detections:
        if detection.get("id") is None or detection.get("tactical_line") not in LINE_COLORS:
            continue
        team = track_teams.get(detection["id"])
        if team not in (0, 1):
            continue
        point = detection.get("line_point")
        if point is None:
            x1, y1, x2, y2 = map(float, detection["box"])
            point = (int(round((x1 + x2) * 0.5)), int(round(y2)))
        groups.setdefault((team, detection["tactical_line"]), []).append(
            (detection["id"], int(point[0]), int(point[1]))
        )

    colors = team_colors or TEAM_LINE_FALLBACKS
    overlay = frame.copy()
    thickness = max(1, int(round(min(frame_h, frame_w) / 480)))
    labels = {"DEF": "DEF", "MID": "MID", "FWD": "ATT"}
    lines_drawn = False

    for team in (0, 1):
        color = tuple(int(channel) for channel in colors[team])
        for line in ("DEF", "MID", "FWD"):
            players = groups.get((team, line), [])
            if len(players) < 2:
                continue
            points = np.asarray([(point[1], point[2]) for point in players], dtype=np.float64)
            xs, ys = points[:, 0], points[:, 1]
            y_low, y_high = float(ys.min()), float(ys.max())
            y_center = float(ys.mean())
            x_center = float(xs.mean())
            y_variance = float(np.sum((ys - y_center) ** 2))
            if y_high - y_low < max(12.0, frame_h * 0.015) or y_variance <= 1e-6:
                continue

            # A tactical line runs across the pitch width. In a broadcast
            # view, that mostly follows image y, with perspective expressed as
            # a fitted x(y) slope.
            slope = float(np.sum((ys - y_center) * (xs - x_center)) / y_variance)
            intercept = x_center - slope * y_center
            start = np.array((slope * y_low + intercept, y_low))
            end = np.array((slope * y_high + intercept, y_high))
            start_point = tuple(np.clip(np.rint(start), [0, 0], [frame_w - 1, frame_h - 1]).astype(int))
            end_point = tuple(np.clip(np.rint(end), [0, 0], [frame_w - 1, frame_h - 1]).astype(int))
            cv2.line(overlay, start_point, end_point, color, thickness + 1, cv2.LINE_AA)

            label = labels[line]
            label_point = tuple(np.rint((start + end) * 0.5).astype(int))
            label_x = min(max(4, label_point[0] + 6), max(4, frame_w - 34))
            label_y = min(max(14, label_point[1] - 5), max(14, frame_h - 4))
            cv2.putText(
                overlay, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (12, 14, 12), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, color, 1, cv2.LINE_AA,
            )
            lines_drawn = True

    if lines_drawn:
        cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    for index, (team, label) in enumerate(((0, "TEAM 1 LINES"), (1, "TEAM 2 LINES"))):
        color = tuple(int(channel) for channel in colors[team])
        y = 82 + index * 22
        cv2.line(frame, (18, y - 5), (48, y - 5), color, thickness + 1, cv2.LINE_AA)
        cv2.putText(
            frame, label, (56, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
            color, 1, cv2.LINE_AA,
        )
    return frame


def tactical_summary(counts):
    result = {}
    for team_idx, key in ((0, "team1"), (1, "team2")):
        row = counts.get(team_idx, Counter())
        total = sum(row.values())
        result[key] = {
            zone.lower(): round(100 * row.get(zone, 0) / total, 1) if total else None
            for zone in ("DEF", "MID", "FWD")
        }
        result[key]["observations"] = total
    return {"available": any(v["observations"] for v in result.values()),
            "method": "image-space thirds, smoothed per track", **result}


def build_dynamic_heatmap_series(sampled_detections, track_teams, frame_width,
                                 frame_height, fps, frame_stride, frame_count):
    """Pack one tracked position per player per second for playback-synced maps."""
    if not track_teams:
        return {"available": False, "reason": "Team assignment was unavailable."}

    fps = float(fps) if fps and fps > 0 else 25.0
    stride = max(1, int(frame_stride))
    seconds = max(1, int(np.ceil(frame_count / fps)))
    buckets = {}
    team_totals = [0, 0]
    encoded_totals = [0, 0]

    for sample_index, detections in enumerate(sampled_detections):
        second = min(seconds - 1, int(sample_index * stride / fps))
        frame_bucket = buckets.setdefault(second, ({}, {}))
        for detection in detections:
            track_id = detection.get("id")
            team = track_teams.get(track_id) if track_id is not None else None
            if team not in (0, 1) or detection.get("name", "").lower() not in {"player", "goalkeeper"}:
                continue
            x1, y1, x2, y2 = map(float, detection["box"])
            x = (x1 + x2) * 0.5
            y = y2
            if frame_width <= 0 or frame_height <= 0 or not (0 <= x <= frame_width and 0 <= y <= frame_height):
                continue
            team_bucket = frame_bucket[team]
            # Multiple inference samples in one second contribute one point
            # per stable track, keeping the response small on full matches.
            if track_id not in team_bucket:
                team_bucket[track_id] = (
                    int(round(np.clip(x / frame_width, 0.0, 1.0) * 254)),
                    int(round(np.clip(y / frame_height, 0.0, 1.0) * 254)),
                )
                team_totals[team] += 1

    encoded = []
    for team in (0, 1):
        if team_totals[team] == 0:
            encoded.append(None)
            continue
        packed = bytearray([255]) * (seconds * MAX_DYNAMIC_POINTS * 2)
        for second, frame_bucket in buckets.items():
            positions = sorted(frame_bucket[team].items())[:MAX_DYNAMIC_POINTS]
            encoded_totals[team] += len(positions)
            for slot, (_, (x, y)) in enumerate(positions):
                offset = (second * MAX_DYNAMIC_POINTS + slot) * 2
                packed[offset] = x
                packed[offset + 1] = y
        encoded.append(base64.b64encode(packed).decode("ascii"))

    return {
        "available": any(team_totals),
        "bin_seconds": 1,
        "duration_seconds": seconds,
        "max_players_per_team": MAX_DYNAMIC_POINTS,
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "team1": encoded[0],
        "team2": encoded[1],
        "team1_positions": encoded_totals[0],
        "team2_positions": encoded_totals[1],
        "source": "player_tracking_time",
        "coordinate_system": "screen",
        "pitch_calibrated": False,
        "method": "one tracked player position per second; not ball-touch/event data",
    }
