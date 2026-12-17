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


def chase_block(prev, obs):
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
