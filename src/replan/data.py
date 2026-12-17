"""Turn the validated dataset into (observation history -> action chunk) training samples."""
import json

import numpy as np

from replan import ROOT
from replan.validate import ACTION, KEYPOINTS, STATE, load_frames, stack


def load_episodes(data_cfg):
    """List of episodes, each {'index', 'obs': (T, 18), 'action': (T, 2)} in pixels.
    obs = pusher x, y followed by the 16 keypoint coordinates, the same order the simulator gives."""
    df = load_frames(data_cfg["dir"]).sort_values(["episode_index", "frame_index"])
    episodes = []
    for e, g in df.groupby("episode_index"):
        obs = np.concatenate([stack(g, STATE), stack(g, KEYPOINTS)], axis=1)
        episodes.append({"index": int(e), "obs": obs, "action": stack(g, ACTION),
                         "reward": g["next.reward"].to_numpy(np.float64)})
    return episodes


def get_split(data_cfg, episode_ids):
    """Split by episode, never by frame. Created once with a fixed seed and saved to a file."""
    path = ROOT / data_cfg["split_file"]
    if path.exists():
        return json.loads(path.read_text())
    ids = np.random.default_rng(data_cfg["split_seed"]).permutation(sorted(episode_ids)).tolist()
    n_train, n_val = data_cfg["n_train"], data_cfg["n_val"]
    assert n_train + n_val == len(ids)
    split = {"train": sorted(ids[:n_train]), "val": sorted(ids[n_train:])}
    path.write_text(json.dumps(split, indent=1))
    return split


def select(episodes, ids):
    ids = set(ids)
    return [e for e in episodes if e["index"] in ids]


def make_samples(episodes, n_obs=2, horizon=16):
    """For every frame t of every episode:
        input  = observations t-1, t   (at t = 0 the first observation is repeated)
        target = actions t .. t+15     (past the end of the episode the last action is repeated)
        mask   = 1 for real actions, 0 for the repeated padding, so padding is not learned.
    Action t is the target commanded right after observation t, so plan[0] is executed first."""
    X, Y, M = [], [], []
    for ep in episodes:
        obs, act = ep["obs"], ep["action"]
        T = len(obs)
        for t in range(T):
            hist = [obs[max(t - i, 0)] for i in reversed(range(n_obs))]
            idx = np.arange(t, t + horizon)
            X.append(np.concatenate(hist))
            Y.append(act[np.minimum(idx, T - 1)])
            M.append((idx < T).astype(np.float64))
    return np.array(X), np.array(Y), np.array(M)


class Normalizer:
    """Scale each observation dimension and each action dimension to [-1, 1] with min/max taken
    from training episodes only (fitting on validation data would leak it into training)."""

    def __init__(self, obs_min, obs_max, act_min, act_max):
        self.obs_min, self.obs_max = np.asarray(obs_min), np.asarray(obs_max)
        self.act_min, self.act_max = np.asarray(act_min), np.asarray(act_max)

    @classmethod
    def fit(cls, train_episodes):
        obs = np.concatenate([e["obs"] for e in train_episodes])
        act = np.concatenate([e["action"] for e in train_episodes])
        return cls(obs.min(0), obs.max(0), act.min(0), act.max(0))

    def obs(self, x):
        """x: (..., 18 * n_obs). The same per-dimension scale is used for each observation in the history."""
        n = x.shape[-1] // len(self.obs_min)
        lo, hi = np.tile(self.obs_min, n), np.tile(self.obs_max, n)
        return 2 * (x - lo) / (hi - lo) - 1

    def action(self, a):
        return 2 * (a - self.act_min) / (self.act_max - self.act_min) - 1

    def unaction(self, a):
        return (a + 1) / 2 * (self.act_max - self.act_min) + self.act_min

    def state_dict(self):
        return {k: getattr(self, k).tolist() for k in ["obs_min", "obs_max", "act_min", "act_max"]}
