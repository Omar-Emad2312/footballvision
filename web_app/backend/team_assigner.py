from collections import Counter, defaultdict

from sklearn.cluster import KMeans
import numpy as np


class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self.kmeans = None

    def get_clustering_model(self, image):
        image_2d = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=1, random_state=0)
        kmeans.fit(image_2d)
        return kmeans

    def get_player_color(self, frame, bbox):
        x1, y1, x2, y2 = map(int, bbox)

        h, w, _ = frame.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return np.array([0, 0, 0])

        image = frame[y1:y2, x1:x2]
        if image.size == 0:
            return np.array([0, 0, 0])

        top_half_image = image[0:int(image.shape[0] / 2), :]
        if top_half_image.size == 0 or top_half_image.shape[0] * top_half_image.shape[1] < 2:
            return np.array([0, 0, 0])

        pixels_2d = top_half_image.reshape(-1, 3)
        if len(np.unique(pixels_2d, axis=0)) < 2:
            return pixels_2d.mean(axis=0)

        kmeans = self.get_clustering_model(top_half_image)
        labels = kmeans.labels_.reshape(top_half_image.shape[0], top_half_image.shape[1])

        corner_clusters = [
            labels[0, 0], labels[0, -1],
            labels[-1, 0], labels[-1, -1]
        ]
        non_player_cluster = max(set(corner_clusters), key=corner_clusters.count)
        player_cluster = 1 - non_player_cluster

        return kmeans.cluster_centers_[player_cluster]

    def assign_team_color(self, video_frames, player_tracks, num_frames=10):
        """Train KMeans on outfield player colors only (GKs must already be removed)."""
        all_player_colors = []

        for frame_idx in range(min(num_frames, len(video_frames))):
            frame = video_frames[frame_idx]
            player_detections = player_tracks[frame_idx]

            for _, player_detection in player_detections.items():
                color = self.get_player_color(frame, player_detection["bbox"])
                if np.allclose(color, 0):
                    continue
                all_player_colors.append(color)

        if len(all_player_colors) >= 2:
            kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=0)
            kmeans.fit(all_player_colors)

            self.kmeans = kmeans
            self.team_colors[1] = kmeans.cluster_centers_[0]
            self.team_colors[2] = kmeans.cluster_centers_[1]
        else:
            raise ValueError("Need at least two player color samples for team assignment!")

    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame, player_bbox)
        team_id = self.kmeans.predict(player_color.reshape(1, -1))[0] + 1
        self.player_team_dict[player_id] = team_id
        return team_id

    def assign_teams_majority_vote(self, video_frames, player_tracks, vote_appearances=15):
        """
        Predict a team for each track_id on its first vote_appearances frames,
        then freeze the majority team for the rest of the clip.
        """
        votes = defaultdict(Counter)

        for frame_num, players in enumerate(player_tracks):
            frame = video_frames[frame_num]
            for player_id, player in players.items():
                if sum(votes[player_id].values()) >= vote_appearances:
                    continue
                color = self.get_player_color(frame, player["bbox"])
                if np.allclose(color, 0):
                    continue
                team_id = int(self.kmeans.predict(color.reshape(1, -1))[0] + 1)
                votes[player_id][team_id] += 1

        self.player_team_dict = {}
        for player_id, counter in votes.items():
            if counter:
                self.player_team_dict[player_id] = counter.most_common(1)[0][0]

        for frame_num, players in enumerate(player_tracks):
            for player_id, player in players.items():
                team = self.player_team_dict.get(player_id)
                if team is None:
                    team = self.get_player_team(
                        video_frames[frame_num], player["bbox"], player_id
                    )
                player_tracks[frame_num][player_id]["team"] = team
                player_tracks[frame_num][player_id]["team_color"] = tuple(
                    int(c) for c in self.team_colors[team]
                )

    def assign_team_color_from_samples(self, color_samples):
        """Fit the shared two-team KMeans model from per-track kit-color samples."""
        colors = [color for samples in color_samples.values() for color in samples]
        if len(colors) < 2:
            raise ValueError("At least two player color samples are needed to separate teams.")
        self.kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=0)
        self.kmeans.fit(np.asarray(colors))
        self.team_colors[1] = self.kmeans.cluster_centers_[0]
        self.team_colors[2] = self.kmeans.cluster_centers_[1]

    def assign_teams_from_color_samples(self, color_samples):
        """Return a majority-vote team assignment for each track with usable samples."""
        if self.kmeans is None:
            raise ValueError("Call assign_team_color_from_samples before assigning tracks.")
        assignments = {}
        for player_id, samples in color_samples.items():
            if samples:
                votes = self.kmeans.predict(np.asarray(samples)) + 1
                assignments[player_id] = Counter(votes.tolist()).most_common(1)[0][0] - 1
        self.player_team_dict = {player_id: team + 1 for player_id, team in assignments.items()}
        return assignments
