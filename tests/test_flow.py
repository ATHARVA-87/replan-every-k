"""v2: flow-matching loss and sampling, and the v2 final-seed rules."""
import numpy as np
import pytest
import torch

from replan import load_config
from replan.data import Normalizer
from replan.evaluate import check_seeds
from replan.policy import FlowMLP, FlowPolicy, euler_sample
from replan.train import flow_loss

CFG = load_config()


def test_v2_final_seeds_need_flag_and_v1_final_seeds_are_retired():
    with pytest.raises(ValueError):
        check_seeds([20000], CFG, final=False)
    check_seeds([20000, 20499], CFG, final=True)
    with pytest.raises(ValueError):
        check_seeds([10000], CFG, final=True)      # never again, even with --final


def test_flow_loss_ignores_padding():
    torch.manual_seed(0)
    model = FlowMLP()
    obs, a = torch.randn(4, 36), torch.randn(4, 16, 2)
    mask = torch.ones(4, 16)
    mask[:, 10:] = 0
    a2 = a.clone()
    a2[:, 10:] += 100.0                                  # change only masked targets
    l1 = flow_loss(model, obs, a, mask, torch.Generator().manual_seed(1))
    # with the same noise draws, changing masked targets changes x there, which can change the
    # network's output on unmasked steps; so compare against a model that ignores x:
    class Const(torch.nn.Module):
        def forward(self, obs, x, t):
            return torch.zeros_like(x)
    c1 = flow_loss(Const(), obs, a, mask, torch.Generator().manual_seed(1))
    c2 = flow_loss(Const(), obs, a2, mask, torch.Generator().manual_seed(1))
    assert torch.isclose(c1, c2) and l1.item() > 0


def test_euler_follows_constant_velocity():
    class Const(torch.nn.Module):
        def forward(self, obs, x, t):
            return torch.ones_like(x) * 2.0
    z = torch.zeros(1, 16, 2)
    x = euler_sample(Const(), torch.zeros(1, 36), z, 10)
    assert torch.allclose(x, torch.full_like(x, 2.0))   # z + 1.0 * velocity


def test_flow_sampling_is_seeded_by_train_env_and_step():
    torch.manual_seed(0)
    model = FlowMLP()
    norm = Normalizer(np.zeros(18), np.full(18, 512.0), np.zeros(2), np.full(2, 512.0))
    obs = np.full(18, 200.0)
    p = lambda tr, env: FlowPolicy(model, norm, tr, env, 10)
    assert np.array_equal(p(0, 5)(obs, obs, 3), p(0, 5)(obs, obs, 3))
    assert not np.array_equal(p(0, 5)(obs, obs, 3), p(0, 5)(obs, obs, 4))
    assert not np.array_equal(p(0, 5)(obs, obs, 3), p(1, 5)(obs, obs, 3))
    assert not np.array_equal(p(0, 5)(obs, obs, 3), p(0, 6)(obs, obs, 3))
    assert p(0, 5).passes_per_plan == 10
