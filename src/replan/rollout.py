"""One episode in the simulator: execute k actions of each predicted chunk, then re-plan.

A "policy" here is any function  policy(prev_obs, obs, step) -> (H, 2) array of absolute pusher targets,
where obs = 18 numbers: pusher x, y, then the 16 keypoint coordinates (same order as the dataset), and
step is the environment step (used only to seed the flow policy's sampling noise).
A policy may set `passes_per_plan`: network forward passes per plan (MLP 1, flow 10; default 0 for
policies without a network: hold still, random, nearest neighbour).
"""
import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import gymnasium as gym
    import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)

GOAL_XY = np.array([256.0, 256.0])
# Because gym-pusht sets the block's angle after its position, passing (256, 256, pi/4) to
# reset_to_state does not land on the goal. These x, y do (checked with info["block_pose"]).
GOAL_RESET_XY = (224.18019515, 242.81980515)


def make_env():
    return gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos")


def flat_obs(obs):
    """Simulator dict -> 18 numbers, in the dataset's order: observation.state then environment_state."""
    return np.concatenate([obs["agent_pos"], obs["environment_state"]]).astype(np.float64)


def add_noise(obs18, env_seed, step, std):
    """Shift all 8 keypoints by one shared (dx, dy), so the T keeps its shape. The pusher stays clean.
    Seeded by (env_seed, step): every k sees the same noise at the same step, and the draw is
    the same standard-normal pair for every std, only scaled."""
    if std == 0:
        return obs18
    shift = np.random.default_rng([env_seed, step]).standard_normal(2) * std
    noisy = obs18.copy()
    noisy[2:] += np.tile(shift, 8)
    return noisy


def run_episode(env, policy, env_seed, k, noise_std=0.0, max_steps=300, record_frames=False, start_obs=None):
    """Run one episode and return its row (plus rendered frames if asked).

    start_obs: optional recorded observation (18 numbers) to start from instead of the seed's random
    start (v2 bug check). Noise is still seeded by env_seed.

    Timing: at step t the policy is called if no plan is active or k actions of the current plan
    have been used. Action plan[i] is the target for step (t_call + i), matching how chunks are
    built from the dataset (action t is the one taken after observation t)."""
    if start_obs is None:
        obs, info = env.reset(seed=env_seed)
        block_xy = np.asarray(info["block_pose"][:2])
    else:
        from replan.validate import set_recorded_state
        obs = set_recorded_state(env, start_obs)
        block_xy = np.asarray(env.unwrapped.block.position)
    prev_seen = None                     # previous observation as the policy saw it (noisy)
    plan, used = None, 0
    calls, max_cov, success, steps = 0, 0.0, False, 0
    frames = [env.render()] if record_frames else None
    pusher = [np.asarray(obs["agent_pos"], dtype=np.float64)]   # true pusher positions, for the v2.1 "stuck" measure

    for t in range(max_steps):
        seen = add_noise(flat_obs(obs), env_seed, t, noise_std)
        if prev_seen is None:
            prev_seen = seen             # first step: repeat the first observation
        if plan is None or used >= k:
            plan, used = np.asarray(policy(prev_seen, seen, t)), 0
            calls += 1
        action = plan[used]
        used += 1
        prev_seen = seen

        obs, _, terminated, truncated, info = env.step(action)
        steps = t + 1
        pusher = (pusher + [np.asarray(obs["agent_pos"], dtype=np.float64)])[-51:]
        max_cov = max(max_cov, float(info["coverage"]))   # reward is NOT coverage; log coverage itself
        if record_frames:
            frames.append(env.render())
        if terminated:                   # gym-pusht terminates when coverage > 0.95
            success = True
            break
        if truncated:
            break

    # Rounded: gym-pusht's coverage (shapely/GEOS polygon intersection) can differ by 1 ULP between
    # identical runs although the physics is bit-identical. Decision by the user, see docs/DECISIONS.md.
    row = {"env_seed": env_seed, "k": k, "noise": noise_std, "success": success,
           "max_coverage": round(max_cov, 10), "steps": steps, "model_calls": calls,
           "network_passes": calls * getattr(policy, "passes_per_plan", 0),
           "init_block_dist": float(np.linalg.norm(block_xy - GOAL_XY)),
           # v2.1: total pusher movement over the last 50 steps (fewer if the episode was shorter)
           "last50_motion_px": round(float(np.linalg.norm(np.diff(np.array(pusher), axis=0), axis=1).sum()), 6)}
    return (row, frames) if record_frames else row


def hold_still_policy(horizon=16):
    """Baseline: command the pusher's current position."""
    return lambda prev, obs, step=0: np.tile(obs[:2], (horizon, 1))


def coverage_after_hold(env, agent_xy, block_pose):
    """Place the block at block_pose = (x, y, angle) via reset_to_state, hold the pusher still for one
    step and return (coverage, terminated). Used by the tests."""
    env.reset(options={"reset_to_state": [*agent_xy, *block_pose]})
    _, _, terminated, _, info = env.step(np.asarray(agent_xy, dtype=np.float64))
    return info["coverage"], terminated, info["block_pose"]
