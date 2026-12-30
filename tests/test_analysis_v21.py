"""The v2.1 report needs every scheduled development start exactly once."""
import pandas as pd
import pytest

from replan import analysis_v21


CFG = {"train": {"seeds": [0, 1]}, "experiment": {"ks": [1]}, "eval": {"dev_seeds": [7, 9]}}


def grid():
    return pd.DataFrame([
        {"policy": p, "train_seed": t, "env_seed": s, "k": 1, "noise": n}
        for p in ("flow", "nn", "mlp150k") for t in ([0] if p == "nn" else [0, 1])
        for n in (0, 5) for s in (7, 8)
    ])


def test_missing_noise_level_stops_analysis(monkeypatch):
    rows = grid()
    partial = rows[~((rows.policy == "flow") & (rows.noise == 5))]
    monkeypatch.setattr(analysis_v21, "load_config", lambda: CFG)
    monkeypatch.setattr(analysis_v21, "load_rows", lambda path: partial)
    with pytest.raises(ValueError, match="4 missing, 0 extra"):
        analysis_v21.main()


def test_grid_allows_reordering_but_not_replacing_a_start_with_a_duplicate():
    rows = grid().iloc[::-1].copy()
    analysis_v21.check_v21_grid(rows, CFG)
    rows.iloc[0] = rows.iloc[1]
    with pytest.raises(ValueError, match="1 missing, 1 extra"):
        analysis_v21.check_v21_grid(rows, CFG)
