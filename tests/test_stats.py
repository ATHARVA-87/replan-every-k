"""The decision rule on a made-up table where the answer is known."""
import numpy as np
import pandas as pd

from replan.stats import decide, resample_index, summarise


def fake_rows(success_by_k, n_starts=40, seeds=(0, 1, 2)):
    """success_by_k: {k: fraction of starts that succeed}; the same starts succeed for every seed."""
    rows = []
    for k, frac in success_by_k.items():
        for t in seeds:
            for s in range(n_starts):
                rows.append({"train_seed": t, "env_seed": s, "k": k, "noise": 0,
                             "success": s < frac * n_starts, "max_coverage": 0.5, "steps": 100,
                             "model_calls": int(np.ceil(100 / k)), "init_block_dist": float(s)})
    return pd.DataFrame(rows)


def test_largest_k_within_margin_is_chosen():
    rows = fake_rows({1: 0.50, 2: 0.60, 4: 0.575, 8: 0.50, 16: 0.25})
    idx = resample_index(40, 2000, 0)
    summary = summarise(rows, idx)
    d = decide(rows, summary, "success", 0.05, idx)["0"]
    assert d["best_k"] == 2
    assert d["chosen_k"] == 4                       # 0.575 is within 5 points of 0.60; 8 and 16 are not
    assert d["difference"] == 0.025
    assert d["calls_per_100_steps_chosen"] == 25    # ceil(100 / 4) calls per 100 steps
    assert d["fewer_calls_than_k1"] == 0.75


def test_interval_resamples_starts_not_episodes():
    # Every start either succeeds for all seeds or for none, so the interval must be as wide as for
    # 40 independent samples, not for 120.
    rows = fake_rows({1: 0.5, 16: 0.5})
    idx = resample_index(40, 4000, 0)
    s = summarise(rows, idx).iloc[0]
    width = s.success_ci_high - s.success_ci_low
    assert 0.25 < width < 0.37                      # about 2 * 1.96 * sqrt(0.25 / 40) = 0.31


def test_v2_gate_gives_no_decision_below_30_percent_but_secondary_still_runs():
    from replan.stats import decide_v2, summarise_v2
    rows = fake_rows({1: 0.10, 2: 0.20, 4: 0.25, 8: 0.20, 16: 0.10})
    rows["policy"], rows["network_passes"] = "flow", rows.model_calls * 10
    rows.loc[rows.k == 4, "max_coverage"] = 0.60
    rows.loc[rows.k == 8, "max_coverage"] = 0.57          # within 0.05 of the best coverage
    idx = resample_index(40, 1000, 0)
    summary = summarise_v2(rows, idx)
    ex = {"margin": 0.05, "min_best_success": 0.30, "coverage_margin": 0.05}
    d = decide_v2(rows, summary, idx, ex)["flow"]["0"]
    assert d["primary"]["decision"] == "no decision"
    assert d["secondary"]["best_k"] == 4 and d["secondary"]["chosen_k"] == 8
    assert summary[summary.k == 1].network_passes_per_100_steps.iloc[0] == 1000   # 100 plans x 10 passes
