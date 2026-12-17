"""Chunk timing and the masked loss: the places where an off-by-one error would hide."""
import numpy as np
import torch

from replan.data import make_samples
from replan.train import masked_mse


def toy_episode(T=5):
    obs = np.arange(T)[:, None] * np.ones((1, 18))        # observation t is all t
    act = np.stack([np.arange(T), -np.arange(T)], axis=1) * 1.0
    return {"index": 0, "obs": obs, "action": act}


def test_history_repeats_first_observation():
    X, _, _ = make_samples([toy_episode()], n_obs=2, horizon=16)
    assert np.all(X[0, :18] == 0) and np.all(X[0, 18:] == 0)    # t = 0: (o0, o0)
    assert np.all(X[3, :18] == 2) and np.all(X[3, 18:] == 3)    # t = 3: (o2, o3)


def test_chunk_starts_at_current_action_and_pads_with_last():
    _, Y, M = make_samples([toy_episode(5)], n_obs=2, horizon=16)
    assert np.array_equal(Y[2, :3, 0], [2, 3, 4])                # chunk at t = 2 begins with action 2
    assert np.all(Y[2, 3:, 0] == 4)                              # then repeats the last action
    assert np.array_equal(M[2], [1, 1, 1] + [0] * 13)            # and masks the repeats out


def test_masked_loss_ignores_padding():
    target = torch.zeros(1, 16, 2)
    mask = torch.tensor([[1.0] * 4 + [0.0] * 12])
    pred = target.clone()
    pred[0, 4:] = 100.0                                          # wrong only where masked
    assert masked_mse(pred, target, mask).item() == 0.0
    pred[0, 0] = 1.0                                             # 1 error of 1 in x and y over 4 steps
    assert masked_mse(pred, target, mask).item() == 2 / 8
