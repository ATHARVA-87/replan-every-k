import numpy as np
import pytest

from replan import load_config
from replan.evaluate import evaluate
from replan.rollout import GOAL_RESET_XY, coverage_after_hold, hold_still_policy, make_env, run_episode

CFG = load_config()


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def test_block_on_goal_is_success(env):
    cov, terminated, pose = coverage_after_hold(env, (50.0, 450.0), (*GOAL_RESET_XY, np.pi / 4))
    assert cov == pytest.approx(1.0, abs=1e-3)
    assert terminated
    assert pose[:2] == pytest.approx([256.0, 256.0], abs=1e-3)


def test_block_far_from_goal_has_zero_coverage(env):
    # T at (440, 60), angle 0 spans x 380..500, y 60..180; the goal T lies within x, y 135..377.
    cov, terminated, _ = coverage_after_hold(env, (60.0, 450.0), (440.0, 60.0, 0.0))
    assert cov == 0.0
    assert not terminated


@pytest.mark.parametrize("k, calls", [(1, 300), (16, 19)])
def test_model_calls(env, k, calls):
    row = run_episode(env, hold_still_policy(), env_seed=0, k=k)
    assert not row["success"] and row["steps"] == 300
    assert row["model_calls"] == calls


def chase_block(prev, obs, step=0):
    """A deterministic policy that reads the (noisy) keypoints: move towards the T's centre."""
    centre = obs[2:].reshape(8, 2).mean(axis=0)
    return np.tile(centre, (16, 1))


def test_evaluation_is_repeatable():
    kwargs = dict(policy_for_seed=lambda s: chase_block, env_seeds=[0, 1, 2], k=4, noise_std=5,
                  train_seed=0, cfg=CFG)
    assert evaluate(**kwargs) == evaluate(**kwargs)


def test_final_seeds_are_refused_without_flag():
    with pytest.raises(ValueError):
        evaluate(lambda s: chase_block, [10000], k=1, noise_std=0, train_seed=0, cfg=CFG)


class Recorder:
    """Wraps the environment and records every action it receives."""

    def __init__(self, env):
        self.env, self.actions = env, []

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, a):
        self.actions.append(np.array(a))
        return self.env.step(a)


@pytest.mark.parametrize("k", [1, 4, 16])
def test_chunk_timing(env, k):
    """Each call returns a plan whose entry i encodes (call number, i). Step t must execute entry
    t mod k of call t // k: plan[0] right after the call, never an entry beyond k - 1."""
    calls = []

    def policy(prev, obs, step=0):
        calls.append(1)
        return np.array([[len(calls) * 100 + i, 256.0] for i in range(16)])

    rec = Recorder(env)
    run_episode(rec, policy, env_seed=0, k=k, max_steps=40)
    executed = [int(a[0]) for a in rec.actions]
    assert executed == [(t // k + 1) * 100 + t % k for t in range(40)]


def test_noise_moves_keypoints_only_and_is_shared():
    from replan.rollout import add_noise
    obs = np.arange(18, dtype=float)
    a, b = add_noise(obs, 3, 7, 5), add_noise(obs, 3, 7, 10)
    assert np.array_equal(a[:2], obs[:2])                         # pusher stays clean
    shift = (a[2:] - obs[2:]).reshape(8, 2)
    assert np.allclose(shift, shift[0])                           # one (dx, dy) for all 8 corners
    assert np.allclose((b[2:] - obs[2:]), 2 * (a[2:] - obs[2:]))  # same draw, scaled by the std
    assert not np.array_equal(add_noise(obs, 3, 8, 5), a)         # a different step gets new noise


def test_last50_motion_measures_pusher_movement(env):
    still = run_episode(env, hold_still_policy(), env_seed=0, k=1)
    assert still["last50_motion_px"] < 1e-6                       # holding still: no movement
    rng = np.random.default_rng(0)
    moving = run_episode(env, lambda p, o, s=0: rng.uniform(0, 512, (16, 2)), env_seed=0, k=1)
    assert moving["last50_motion_px"] > 100                       # random targets: lots of movement
