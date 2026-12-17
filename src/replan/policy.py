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
    """Callable used by the rollout: policy(prev_obs, obs, step) -> (16, 2) pusher targets in pixels."""
    passes_per_plan = 1

    def __init__(self, model, normalizer):
        self.model, self.norm = model.eval(), normalizer

    @torch.no_grad()
    def __call__(self, prev_obs, obs, step=0):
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

    def policy(prev_obs, obs, step=0):
        q = norm.obs(np.concatenate([prev_obs, obs]))
        return Y[np.argmin(((Xn - q) ** 2).sum(axis=1))]
    return policy


# ---------- v2: flow matching ----------

class FlowMLP(nn.Module):
    """Velocity network for flow matching. Same 3 hidden layers of 512 with GELU as the MLP; the input
    is the 36 observation numbers plus the current noisy chunk x (16 x 2) and the time t (1): 69 numbers.
    Output: a velocity for every entry of the chunk (16 x 2)."""

    def __init__(self, n_obs_in=36, hidden=512, layers=3, horizon=16):
        super().__init__()
        self.mlp = MLP(n_obs_in + horizon * 2 + 1, hidden, layers, horizon)
        self.horizon = horizon

    def forward(self, obs, x, t):
        """obs (B, 36), x (B, 16, 2), t (B, 1) -> velocity (B, 16, 2)."""
        return self.mlp(torch.cat([obs, x.flatten(1), t], dim=1))


@torch.no_grad()
def euler_sample(model, obs, z, n_steps):
    """Integrate dx/dt = v(obs, x, t) from t = 0 (noise z) to t = 1 (an action chunk) in n_steps equal steps."""
    x, dt = z, 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((x.shape[0], 1), i * dt)
        x = x + dt * model(obs, x, t)
    return x


class FlowPolicy:
    """policy(prev_obs, obs, step) -> (16, 2) pusher targets in pixels. The starting noise z is drawn from a
    generator seeded by (training seed, environment seed, step), so every rerun samples the same chunks."""

    def __init__(self, model, normalizer, train_seed, env_seed, n_steps):
        self.model, self.norm = model.eval(), normalizer
        self.train_seed, self.env_seed, self.n_steps = train_seed, env_seed, n_steps
        self.passes_per_plan = n_steps

    def __call__(self, prev_obs, obs, step=0):
        o = torch.as_tensor(self.norm.obs(np.concatenate([prev_obs, obs])), dtype=torch.float32)[None]
        rng = np.random.default_rng([self.train_seed, self.env_seed, step])
        z = torch.as_tensor(rng.standard_normal((1, self.model.horizon, 2)), dtype=torch.float32)
        y = euler_sample(self.model, o, z, self.n_steps)[0].numpy()
        return np.clip(self.norm.unaction(y), 0, 512)


def load_flow(path):
    """-> (model, normalizer, policy config); a FlowPolicy is built per episode with its seeds."""
    from replan import ROOT
    ck = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    pc = ck["policy_cfg"]
    model = FlowMLP(18 * pc["n_obs"], pc["hidden"], pc["layers"], pc["horizon"])
    model.load_state_dict(ck["model"])
    return model, Normalizer(**ck["normalizer"]), pc
