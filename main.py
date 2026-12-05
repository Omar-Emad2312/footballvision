import os
import sys
import subprocess
from datetime import datetime
import cv2
from tracker import Tracker
from team_assigner import TeamAssigner

YOUTUBE_URL = "https://www.youtube.com/watch?v=TSIV7SW8nq8"
CLIP_START = "55:40"
CLIP_END = "56:10"

MODEL_PATH = "runs/detect/football_detector_v2-3/weights/best.pt"


def download_clip(video_path):
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    subprocess.run([
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=1080][ext=mp4]",
        "--download-sections", f"*{CLIP_START}-{CLIP_END}",
        "-o", video_path,
        YOUTUBE_URL,
    ], check=True)


def read_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def save_video(frames, path, fps):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def main():
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    video_path = f"input_videos/video_{stamp}.mp4"
    output_path = f"output_videos/output_{stamp}.avi"
    stub_path = f"stubs/track_stubs_{stamp}.pkl"
    os.makedirs("stubs", exist_ok=True)
    print("run:", stamp)

    download_clip(video_path)
    frames, fps = read_video(video_path)
    print("frames:", len(frames), "fps:", fps)

    tracker = Tracker(MODEL_PATH)
    tracks = tracker.get_object_tracks(frames, read_from_stub=False, stub_path=stub_path)
    tracker.add_position_to_tracks(tracks)
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    assigner = TeamAssigner()
    assigner.assign_team_color(frames, tracks["players"])

    for frame_num, players in enumerate(tracks["players"]):
        for player_id, track in players.items():
            team = assigner.get_player_team(frames[frame_num], track["bbox"], player_id)
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = assigner.team_colors[team]

    output_frames = tracker.draw_annotations(frames, tracks)
    save_video(output_frames, output_path, fps)
    print("saved:", output_path)


if __name__ == "__main__":
    main()