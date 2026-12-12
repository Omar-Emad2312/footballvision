from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture

# Downweight lightness (L) relative to chromaticity (a, b) in CIE LAB so
# shadows/lighting variations don't swap kits while white vs black still separate.
LAB_WEIGHTS = np.array([0.55, 1.0, 1.0], dtype=np.float64)


class TeamAssigner:
    def __init__(self):
        # Learned representative BGR colors for team 1 and team 2.
        self.team_colors = {}
        # Cache track assignments to keep team labels stable between frames.
        self.player_team_dict = {}
        self.gmm = None

    @staticmethod
    def _new_gmm(n_init=10):
        return GaussianMixture(
            n_components=2,
            covariance_type="diag",
            reg_covar=8.0,
            n_init=n_init,
            init_params="kmeans",
            random_state=0,
        )

    @staticmethod
    def _feature_from_lab(lab_values: np.ndarray) -> np.ndarray:
        return lab_values * LAB_WEIGHTS

    @staticmethod
    def _bgr_from_feature(feature: np.ndarray) -> np.ndarray:
        lab = np.clip(feature / LAB_WEIGHTS, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(3).astype(np.float64)

    def get_player_color(self, frame, bbox):
        """Extract a shadow-resistant weighted CIE LAB jersey color from the torso."""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return np.zeros(3, dtype=np.float64)

        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 8:
            return np.zeros(3, dtype=np.float64)

        # Focus strictly on the jersey torso (skip head/hair at top, shorts at bottom, background at sides).
        ty1 = y1 + int(bh * 0.20)
        ty2 = y1 + int(bh * 0.56)
        tx1 = x1 + int(bw * 0.24)
        tx2 = x1 + int(bw * 0.76)
        if tx2 <= tx1 or ty2 <= ty1:
            ty1, ty2 = y1, y1 + max(1, bh // 2)
            tx1, tx2 = x1, x2

        torso = frame[ty1:ty2, tx1:tx2]
        if torso.size == 0:
            return np.zeros(3, dtype=np.float64)

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float64)

        # Mask out pitch-green background pixels unless the jersey itself is green (>80% green).
        grass_mask = (
            (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 92) &
            (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35)
        )
        non_grass = ~grass_mask
        if float(non_grass.mean()) >= 0.20:
            jersey_lab = lab[non_grass]
        else:
            jersey_lab = lab.reshape(-1, 3)

        if len(jersey_lab) == 0:
            return np.zeros(3, dtype=np.float64)

        # Median LAB is immune to edge bleed, jersey numbers, and stray specular pixels.
        median_lab = np.median(jersey_lab, axis=0)
        return self._feature_from_lab(median_lab)

    def assign_team_color(self, video_frames, player_tracks, num_frames=20):
        """Learn two kit-color groups from player crops across sample frames."""
        per_track = defaultdict(list)
        step = max(1, len(video_frames) // max(1, num_frames))
        frame_indices = list(range(0, len(video_frames), step))[:num_frames]

        for frame_idx in frame_indices:
            frame = video_frames[frame_idx]
            player_detections = player_tracks[frame_idx]
            for track_id, player_detection in player_detections.items():
                color = self.get_player_color(frame, player_detection["bbox"])
                if np.allclose(color, 0):
                    continue
                per_track[track_id].append(color)

        self.assign_team_color_from_samples(per_track)

    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        if self.gmm is None:
            raise ValueError("Call assign_team_color before assigning player teams.")

        player_color = self.get_player_color(frame, player_bbox)
        label_map = getattr(self, "_label_map", {0: 0, 1: 1})
        raw_cluster = int(self.gmm.predict(player_color.reshape(1, -1))[0])
        team_id = label_map[raw_cluster] + 1
        self.player_team_dict[player_id] = team_id
        return team_id

    def assign_teams_majority_vote(self, video_frames, player_tracks, vote_appearances=15):
        """Predict each track's team across multiple clean frames and lock it."""
        if self.gmm is None:
            raise ValueError("Call assign_team_color before assigning player teams.")
        label_map = getattr(self, "_label_map", {0: 0, 1: 1})
        votes = defaultdict(Counter)

        for frame_num, players in enumerate(player_tracks):
            frame = video_frames[frame_num]
            for player_id, player in players.items():
                if sum(votes[player_id].values()) >= vote_appearances:
                    continue
                color = self.get_player_color(frame, player["bbox"])
                if np.allclose(color, 0):
                    continue
                probabilities = self.gmm.predict_proba(color.reshape(1, -1))[0]
                for component, probability in enumerate(probabilities):
                    votes[player_id][label_map[component] + 1] += float(probability)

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
        """Fit a balanced two-team GMM on per-track median weighted LAB colors."""
        track_medians = []
        for samples in color_samples.values():
            valid = [np.asarray(c, dtype=np.float64) for c in samples if not np.allclose(c, 0)]
            if valid:
                track_medians.append(np.median(np.vstack(valid), axis=0))

        if len(track_medians) < 2:
            # Fallback to raw samples if fewer than 2 distinct tracks exist
            raw = [
                np.asarray(c, dtype=np.float64)
                for samples in color_samples.values()
                for c in samples
                if not np.allclose(c, 0)
            ]
            if len(raw) < 2:
                raise ValueError("At least two player color samples are needed to separate teams.")
            fit_array = np.asarray(raw, dtype=np.float64)
        else:
            fit_array = np.asarray(track_medians, dtype=np.float64)

        if len(np.unique(np.round(fit_array, 2), axis=0)) < 2:
            raise ValueError("Need visibly different kit-color samples to separate teams.")

        self.gmm = self._new_gmm(n_init=10).fit(fit_array)
        # Canonical ordering so Team 1 / Team 2 ordering is deterministic across runs
        # (sort by chromaticity a-channel then lightness L).
        order = np.lexsort((self.gmm.means_[:, 0], self.gmm.means_[:, 1]))
        self._label_map = {int(old): int(new) for new, old in enumerate(order)}
        self.team_colors[1] = self._bgr_from_feature(self.gmm.means_[order[0]])
        self.team_colors[2] = self._bgr_from_feature(self.gmm.means_[order[1]])

    def assign_teams_from_color_samples(self, color_samples):
        """Return a posterior-weighted team assignment (0 or 1) for each track."""
        if self.gmm is None:
            raise ValueError("Call assign_team_color_from_samples before assigning tracks.")
        label_map = getattr(self, "_label_map", {0: 0, 1: 1})
        assignments = {}
        for player_id, samples in color_samples.items():
            valid = [np.asarray(c, dtype=np.float64) for c in samples if not np.allclose(c, 0)]
            if not valid:
                continue
            arr = np.asarray(valid, dtype=np.float64)
            # Combine per-sample posteriors with the track's median color posterior
            # to suppress single-frame lighting or occlusion glitches.
            sample_probs = self.gmm.predict_proba(arr).mean(axis=0)
            median_prob = self.gmm.predict_proba(np.median(arr, axis=0, keepdims=True))[0]
            combined = 0.6 * sample_probs + 0.4 * median_prob
            raw_cluster = int(np.argmax(combined))
            assignments[player_id] = label_map[raw_cluster]
        self.player_team_dict = {player_id: team + 1 for player_id, team in assignments.items()}
        return assignments
