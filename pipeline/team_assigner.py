from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture

# downweight lightness (L) so shadows don't flip team colors while white vs black still separate
LAB_WEIGHTS = np.array([0.55, 1.0, 1.0], dtype=np.float64)


class TeamAssigner:
    def __init__(self):
        # stores the BGR color center for team 1 and team 2
        self.team_colors = {}
        # caches each player's assigned team_id so we don't recompute it
        self.player_team_dict = {}
        # GMM model trained in LAB space to separate the two teams
        self.gmm = None
        self._label_map = {0: 0, 1: 1}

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
    def _bgr_from_feature(feature):
        lab = np.clip(feature / LAB_WEIGHTS, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(3).astype(np.float64)

    def get_player_color(self, frame, bbox):
        # convert bounding box coordinates to ints and clamp them inside the frame
        x1, y1, x2, y2 = map(int, bbox)

        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # if the box is invalid or too tiny, return black
        if x2 <= x1 or y2 <= y1:
            return np.zeros(3, dtype=np.float64)

        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 8:
            return np.zeros(3, dtype=np.float64)

        # crop the tight torso area (skipping head, shorts, and side background)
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

        # convert torso to HSV (for grass removal) and LAB (for shadow-safe color)
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float64)

        # remove pitch-green pixels unless the jersey itself is green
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

        # median LAB avoids edge bleed and jersey number noise
        return np.median(jersey_lab, axis=0) * LAB_WEIGHTS

    def assign_team_color(self, video_frames, player_tracks, num_frames=20):
        """Train GMM on outfield player jersey colors"""
        per_track = defaultdict(list)
        step = max(1, len(video_frames) // max(1, num_frames))
        frame_indices = list(range(0, len(video_frames), step))[:num_frames]

        for frame_idx in frame_indices:
            frame = video_frames[frame_idx]
            # this retrieves all player records for the current frame.
            player_detections = player_tracks[frame_idx]

            for track_id, player_detection in player_detections.items():
                ##gets player color
                color = self.get_player_color(frame, player_detection["bbox"])
                # skip empty/black fallback colors
                if np.allclose(color, 0):
                    continue
                per_track[track_id].append(color)

        # compute one median color per track so every player counts equally
        track_medians = [
            np.median(np.vstack(samples), axis=0)
            for samples in per_track.values()
            if samples
        ]
        if len(track_medians) < 2:
            raw = [c for samples in per_track.values() for c in samples]
            if len(raw) < 2:
                raise ValueError("Need at least two player color samples for team assignment!")
            fit_array = np.asarray(raw, dtype=np.float64)
        else:
            fit_array = np.asarray(track_medians, dtype=np.float64)

        if len(np.unique(np.round(fit_array, 2), axis=0)) < 2:
            raise ValueError("Need visibly different kit-color samples for team assignment!")

        # fit GMM on all collected jersey colors to find the 2 main team colors
        self.gmm = self._new_gmm(n_init=10).fit(fit_array)
        order = np.lexsort((self.gmm.means_[:, 0], self.gmm.means_[:, 1]))
        self._label_map = {int(old): int(new) for new, old in enumerate(order)}
        self.team_colors[1] = self._bgr_from_feature(self.gmm.means_[order[0]])
        self.team_colors[2] = self._bgr_from_feature(self.gmm.means_[order[1]])

    def get_player_team(self, frame, player_bbox, player_id):
        # return cached team if we already assigned this player_id
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        if self.gmm is None:
            raise ValueError("Call assign_team_color before assigning player teams.")

        # extract jersey color and predict which team (1 or 2) it belongs to
        player_color = self.get_player_color(frame, player_bbox)
        raw_cluster = int(self.gmm.predict(player_color.reshape(1, -1))[0])
        team_id = self._label_map[raw_cluster] + 1
        self.player_team_dict[player_id] = team_id
        return team_id

    def assign_teams_majority_vote(self, video_frames, player_tracks, vote_appearances=15):
        """
        Predict a team for each track_id on its first vote_appearances frames,
        then freeze the majority team for the rest of the clip.
        """
        if self.gmm is None:
            raise ValueError("Call assign_team_color before assigning player teams.")
        per_track_samples = defaultdict(list)

        # collect clean jersey color samples for each player up to vote_appearances frames
        for frame_num, players in enumerate(player_tracks):
            frame = video_frames[frame_num]
            for player_id, player in players.items():
                if len(per_track_samples[player_id]) >= vote_appearances:
                    continue
                color = self.get_player_color(frame, player["bbox"])
                if np.allclose(color, 0):
                    continue
                per_track_samples[player_id].append(color)

        # combine average per-frame posterior with median-color posterior
        self.player_team_dict = {}
        for player_id, samples in per_track_samples.items():
            if not samples:
                continue
            arr = np.asarray(samples, dtype=np.float64)
            sample_probs = self.gmm.predict_proba(arr).mean(axis=0)
            median_prob = self.gmm.predict_proba(np.median(arr, axis=0, keepdims=True))[0]
            raw_cluster = int(np.argmax(0.6 * sample_probs + 0.4 * median_prob))
            self.player_team_dict[player_id] = self._label_map[raw_cluster] + 1

        # write the final team and team_color back into every frame's player track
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
