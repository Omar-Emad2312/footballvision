import numpy as np

DEFENSE_END = 0.35
MIDFIELD_END = 0.70


def classify_player_line(
    bbox,
    team_id,
    frame_width,
    team_directions,
    defense_end=DEFENSE_END,
    midfield_end=MIDFIELD_END
):
    """
    Classify a player by horizontal image position.

    bbox: [x1, y1, x2, y2]
    team_id: assigned team ID
    frame_width: width of the video frame in pixels
    team_directions: e.g. {1: "right", 2: "left"}
    """

    if team_id not in team_directions:
        return "Unknown"

    if frame_width <= 0:
        raise ValueError("frame_width must be greater than zero.")

    if not (0 < defense_end < midfield_end < 1):
        raise ValueError("Thresholds must satisfy 0 < defense_end < midfield_end < 1.")

    x1, y1, x2, y2 = map(float, bbox)
    player_center_x = (x1 + x2) / 2.0
    normalized_x = np.clip(player_center_x / frame_width, 0, 1)

    direction = team_directions[team_id].lower()

    if direction == "right":
        attacking_progress = normalized_x
    elif direction == "left":
        attacking_progress = 1 - normalized_x
    else:
        raise ValueError(
            f"Direction for team {team_id} must be 'right' or 'left'."
        )

    if attacking_progress < defense_end:
        return "Defense"
    elif attacking_progress < midfield_end:
        return "Midfield"
    else:
        return "Forward"
