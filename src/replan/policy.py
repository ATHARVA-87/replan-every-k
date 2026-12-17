"""The behaviour-cloning policy (an MLP that outputs a chunk of 16 actions) and the nearest-neighbour baseline."""
import numpy as np
import torch
from torch import nn

from replan.data import Normalizer, get_split, load_episodes, make_samples, select


class MLP(nn.Module):
    """36 inputs -> 3 hidden layers of 512 with GELU -> 16 x 2 actions (about 0.56M parameters)."""

    def __init__(self, n_in=36, hidden=512, layers=3, horizon=16):
        super().__init__()
        dims = [n_in] + [hidden] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.GELU()]
        self.net = nn.Sequential(*blocks, nn.Linear(hidden, horizon * 2))
        self.horizon = horizon

    def forward(self, x):
        return self.net(x).view(-1, self.horizon, 2)


class Policy:
    """Callable used by the rollout: policy(prev_obs, obs) -> (16, 2) pusher targets in pixels."""

    def __init__(self, model, normalizer):
        self.model, self.norm = model.eval(), normalizer

    @torch.no_grad()
    def __call__(self, prev_obs, obs):
        x = self.norm.obs(np.concatenate([prev_obs, obs]))
        y = self.model(torch.as_tensor(x, dtype=torch.float32)[None])[0].numpy()
        return np.clip(self.norm.unaction(y), 0, 512)    # actions are absolute targets inside the workspace


def save_checkpoint(path, model, normalizer, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "normalizer": normalizer.state_dict(), "policy_cfg": cfg}, path)


def load_policy(path):
    from replan import ROOT
    ck = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    pc = ck["policy_cfg"]
    model = MLP(18 * pc["n_obs"], pc["hidden"], pc["layers"], pc["horizon"])
    model.load_state_dict(ck["model"])
    return Policy(model, Normalizer(**ck["normalizer"]))


def nearest_neighbour_policy(cfg):
    """Baseline: find the training input (scaled, 36 numbers) closest to the current one and copy
    the 16 actions that followed it in the dataset."""
    episodes = load_episodes(cfg["data"])
    train = select(episodes, get_split(cfg["data"], [e["index"] for e in episodes])["train"])
    norm = Normalizer.fit(train)
    X, Y, _ = make_samples(train, cfg["policy"]["n_obs"], cfg["policy"]["horizon"])
    Xn = norm.obs(X)

    def policy(prev_obs, obs):
        q = norm.obs(np.concatenate([prev_obs, obs]))
        return Y[np.argmin(((Xn - q) ** 2).sum(axis=1))]
    return policy
