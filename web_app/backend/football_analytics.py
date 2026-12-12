"""Football analytics: FPS-independent possession, pass counting, and activity maps."""
import base64

import numpy as np

# Temporal thresholds expressed in seconds so 25/30/50/60 fps videos behave identically
INITIAL_CONTROL_SECONDS = 0.12
SWITCH_CONTROL_SECONDS = 0.32
LOOSE_HOLD_SECONDS = 0.45
PASS_CONFIRM_SECONDS = 0.08
PASS_MAX_GAP_SECONDS = 4.0
PASS_COOLDOWN_SECONDS = 0.40

MAX_CONTACT_SCORE = 1.55
MAX_DYNAMIC_POINTS = 24


def _contact_score(ball_center, ball_box, player):
    """Scale ball-to-foot distance by player size and detected ball size."""
    x1, y1, x2, y2 = map(float, player["bbox"])
    width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    foot_x, foot_y = player.get("position", ((x1 + x2) * 0.5, y1 + 0.92 * height))
    bx1, by1, bx2, by2 = map(float, ball_box)
    ball_w, ball_h = max(0.0, bx2 - bx1), max(0.0, by2 - by1)

    radius_x = max(12.0, width * 0.65, height * 0.10) + ball_w * 0.5
    radius_y = max(10.0, height * 0.18) + ball_h * 0.5
    dx = (ball_center[0] - float(foot_x)) / radius_x
    dy = (ball_center[1] - float(foot_y)) / radius_y
    return float(np.hypot(dx, dy))


def possession_by_sample(
    player_frames,
    ball_frames,
    frame_stride=1,
    fps=25.0,
    scene_cuts=None,
):
    """Estimate ball control per sampled frame using FPS-scaled hysteresis.

    - Converts all timing thresholds from seconds using effective_fps = fps / frame_stride.
    - Resets cleanly on hard scene cuts so highlight/replay transitions never bleed control.
    - Ignores contested touches when switching teams.
    """
    stride = max(1, int(frame_stride))
    eff_fps = max(1.0, (float(fps) if fps and fps > 0 else 25.0) / stride)
    initial_n = max(1, int(round(INITIAL_CONTROL_SECONDS * eff_fps)))
    switch_n = max(1, int(round(SWITCH_CONTROL_SECONDS * eff_fps)))
    hold_n = max(1, int(round(LOOSE_HOLD_SECONDS * eff_fps)))
    cuts = set(scene_cuts or ())

    assignments = []
    current = None
    candidate = None
    candidate_count = 0
    since_close = 10**6

    for sample_idx, (players, balls) in enumerate(zip(player_frames, ball_frames)):
        if sample_idx in cuts:
            current = None
            candidate = None
            candidate_count = 0
            since_close = 10**6

        ball = balls.get(1)
        if ball is None:
            since_close += 1
            candidate, candidate_count = None, 0
            assignments.append(current if current is not None and since_close <= hold_n else None)
            continue

        x1, y1, x2, y2 = map(float, ball["bbox"])
        ball_center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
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
                current is None
                or current_score is None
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


def count_passes_by_sample(
    player_frames,
    ball_frames,
    frame_stride=1,
    fps=25.0,
    scene_cuts=None,
):
    """Count completed same-team passes from ball-to-player control transfers.

    - Timing thresholds scale with fps / frame_stride.
    - Resets cleanly at scene cuts so separate clips never trigger fake passes.
    - Tolerates 1 missed sample during reception confirmation.
    - Filters ByteTrack ID swaps and stationary co-located players via ball movement
      and player separation checks.
    """
    stride = max(1, int(frame_stride))
    fps = float(fps) if fps and fps > 0 else 25.0
    eff_fps = max(1.0, fps / stride)
    confirm_n = max(1 if stride >= 2 else 2, int(round(PASS_CONFIRM_SECONDS * eff_fps)))
    max_gap_samples = max(2, int(np.ceil(PASS_MAX_GAP_SECONDS * eff_fps)))
    cooldown_samples = max(2, int(np.ceil(PASS_COOLDOWN_SECONDS * eff_fps)))
    cuts = set(scene_cuts or ())

    passes = [0, 0]
    events = []
    last_pid = None
    last_team = None
    last_ball_pos = None
    last_control_sample = None
    cand_pid = None
    cand_count = 0
    cand_misses = 0
    cand_first_pos = None
    cand_first_sample = None
    last_pass_sample = -(10**6)
    has_ball_detections = False
    has_team_players = False

    def reset_candidate():
        nonlocal cand_pid, cand_count, cand_misses, cand_first_pos, cand_first_sample
        cand_pid = None
        cand_count = 0
        cand_misses = 0
        cand_first_pos = None
        cand_first_sample = None

    for sample_idx, (players, balls) in enumerate(zip(player_frames, ball_frames)):
        if sample_idx in cuts:
            last_pid = None
            last_team = None
            last_ball_pos = None
            last_control_sample = None
            reset_candidate()

        if players and any(p.get("team") in (0, 1) for p in players.values()):
            has_team_players = True

        ball = balls.get(1)
        if ball is None:
            if cand_pid is not None:
                cand_misses += 1
                if cand_misses > 1:
                    reset_candidate()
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
            if cand_pid is not None:
                cand_misses += 1
                if cand_misses > 1:
                    reset_candidate()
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
            reset_candidate()
            continue

        if best_id == last_pid:
            last_team = best_team
            last_ball_pos = ball_center
            last_control_sample = sample_idx
            reset_candidate()
            continue

        if best_id == cand_pid:
            cand_count += 1
            cand_misses = 0
        else:
            cand_pid = best_id
            cand_count = 1
            cand_misses = 0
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
                min_ball_move = max(24.0, 0.85 * bx_w)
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
                    player_sep = float(np.hypot(
                        float(prev_foot[0]) - float(curr_foot[0]),
                        float(prev_foot[1]) - float(curr_foot[1]),
                    ))
                    distinct_players = (
                        player_sep >= max(28.0, 1.0 * bx_w)
                        and ball_moved >= max(14.0, 0.45 * bx_w)
                    )

                if ball_moved >= min_ball_move or distinct_players:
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
            reset_candidate()

    total_passes = int(passes[0] + passes[1])
    if total_passes > 0:
        t1_share = round(100.0 * passes[0] / total_passes, 1)
        t2_share = round(100.0 - t1_share, 1)
    else:
        t1_share = None
        t2_share = None

    return {
        "available": bool(has_ball_detections and has_team_players),
        "team1_passes": int(passes[0]),
        "team2_passes": int(passes[1]),
        "total_passes": total_passes,
        "team1_percent": t1_share,
        "team2_percent": t2_share,
        "events": events,
        "method": "FPS-scaled ball-to-player control transfers between distinct teammates, reset on scene cuts",
    }


def build_dynamic_heatmap_series(
    sampled_detections,
    track_teams,
    frame_width,
    frame_height,
    fps,
    frame_stride,
    frame_count,
    wide_frame_mask=None,
):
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
        if wide_frame_mask is not None and not wide_frame_mask[sample_index]:
            continue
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
        "method": "one tracked player position per second on wide pitch shots",
    }
