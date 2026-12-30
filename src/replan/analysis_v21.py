"""v2.1 analysis: fairness control, stuck episodes, and corrections from saved rows (no new final-test runs).

  python -m replan.analysis_v21      # writes results/v21/analysis.json and results/v21/step1_table.csv
"""
from collections import Counter

import numpy as np
import pandas as pd

from replan import ROOT, load_config, run_metadata, write_json
from replan.evaluate import V21_NOISES, load_rows, seed_list, v21_settings
from replan.stats import bootstrap_ci, resample_index

STUCK_MOTION_PX = 5.0     # stuck = failed and the pusher moved < 5 px in total over its last 50 steps
NAMES = {"model": "MLP, 20,000 steps", "mlp150k": "MLP, 150,000 steps", "flow": "flow, 150,000 steps",
         "nn": "nearest neighbour"}


def per_start(rows, policy, k, metric="success"):
    """Mean over training seeds for every start, sorted by start."""
    g = rows[(rows.policy == policy) & (rows.k == k)]
    return g.groupby("env_seed")[metric].mean().sort_index()


def paired(rows, a, ka, b, kb, idx, metric="success"):
    pa, pb = per_start(rows, a, ka, metric), per_start(rows, b, kb, metric)
    assert (pa.index == pb.index).all()
    d = (pa - pb).to_numpy()
    return {"a": a, "k_a": int(ka), "b": b, "k_b": int(kb), "metric": metric,
            "difference": float(d.mean()), "ci": bootstrap_ci(d, idx)}


def best_k(rows, policy):
    m = rows[rows.policy == policy].groupby("k").success.mean()
    return int(max(m.index, key=lambda k: (m[k], -k)))


def check_v21_grid(rows, cfg):
    """Check the scheduled starts before comparing or averaging the saved rows."""
    seeds = seed_list(cfg, "dev")
    expected = Counter((s["policy"], s["train_seed"], seed, s["k"], s["noise"])
                       for s in v21_settings(cfg) for seed in seeds)
    keys = ["policy", "train_seed", "env_seed", "k", "noise"]
    actual = Counter(rows[keys].itertuples(index=False, name=None))
    if actual != expected:
        missing, extra = expected - actual, actual - expected
        example = next(iter(missing or extra))
        raise ValueError(f"Incomplete v2.1 grid: {sum(missing.values())} missing, "
                         f"{sum(extra.values())} extra. Example {dict(zip(keys, example))}")


def check_same_as_v2(v21, v2):
    """Flow and nearest-neighbour rows rerun in v2.1 must equal v2's in every shared column."""
    cols = ["policy", "train_seed", "env_seed", "k", "noise", "success", "max_coverage", "steps", "model_calls",
            "network_passes"]
    out = {}
    for p in ["flow", "nn"]:
        a = v21[v21.policy == p][cols].sort_values(cols[:5]).reset_index(drop=True)
        b = v2[(v2.policy == p) & (v2.noise.isin(V21_NOISES))][cols].sort_values(cols[:5]).reset_index(drop=True)
        out[p] = bool(a.equals(b))
    return out


def step1(clean, idx):
    """Table of the four policies (clean) and flow - 150k MLP paired differences."""
    table = []
    for policy in ["model", "mlp150k", "flow", "nn"]:
        for k, g in clean[clean.policy == policy].groupby("k"):
            s = per_start(clean, policy, k)
            row = {"policy": policy, "k": int(k), "success": float(g.success.mean()),
                   "success_ci": bootstrap_ci(s.to_numpy(), idx), "max_coverage": float(g.max_coverage.mean())}
            for t, gs in g.groupby("train_seed"):
                row[f"success_seed{t}"] = float(gs.success.mean())
            table.append(row)
    bk = {p: best_k(clean, p) for p in ["model", "mlp150k", "flow", "nn"]}
    at_best = paired(clean, "flow", bk["flow"], "mlp150k", bk["mlp150k"], idx)
    original = paired(clean, "flow", bk["flow"], "model", bk["model"], idx)
    matching = [paired(clean, "flow", k, "mlp150k", k, idx) for k in sorted(clean.k.unique())]
    lo, hi = at_best["ci"]
    conclusion = ("a) flow wins with equal training steps" if lo > 0 else
                  "c) the MLP wins with equal training steps" if hi < 0 else
                  "b) no clear difference with equal training steps")
    closed = (original["difference"] - at_best["difference"]) / original["difference"]
    return {"table": table, "best_k": bk, "flow_minus_mlp150k_at_best_k": at_best,
            "flow_minus_mlp20k_at_best_k": original, "flow_minus_mlp150k_matching_k": matching,
            "conclusion": conclusion, "share_of_original_gap_closed": float(closed)}


def step2(rows):
    rows = rows.assign(stuck=(~rows.success) & (rows.last50_motion_px < STUCK_MOTION_PX))
    out = []
    for (policy, noise, k), g in rows.groupby(["policy", "noise", "k"]):
        out.append({"policy": policy, "noise": int(noise), "k": int(k), "stuck_share": float(g.stuck.mean()),
                    "success": float(g.success.mean()), "episodes": len(g)})
    df = pd.DataFrame(out)
    k1 = df[df.k == 1]
    return {"definition": f"failed and pusher moved < {STUCK_MOTION_PX} px in total over its last 50 steps",
            "by_setting": out,
            "k1_correlation_stuck_vs_success": float(np.corrcoef(k1.stuck_share, k1.success)[0, 1]),
            "all_correlation_stuck_vs_success": float(np.corrcoef(df.stuck_share, df.success)[0, 1])}


def step3(cfg):
    """Paired held-out differences from the saved v2 final rows (no new runs)."""
    final = load_rows("results/v2/final")
    ex = cfg["experiment"]
    idx = resample_index(final.env_seed.nunique(), ex["bootstrap"], ex["bootstrap_seed"])
    best = {"flow": 2, "model": 8, "nn": 16}         # the k values tested in the v2 final run
    pairs = [("flow", best["flow"], "model", best["model"]), ("flow", best["flow"], "nn", best["nn"]),
             ("nn", best["nn"], "model", best["model"]), ("flow", 1, "model", 1), ("flow", 1, "nn", 1)]
    heldout = [paired(final, *p, idx) for p in pairs]
    v2s = pd.read_csv(ROOT / "results/v2/summary.csv")
    f8 = v2s[(v2s.policy == "flow") & (v2s.noise == 0) & (v2s.k == 8)].iloc[0]
    d = __import__("json").loads((ROOT / "results/v2/decision.json").read_text())
    nn5 = d["by_policy"]["nn"]["5"]["primary"]
    return {"heldout_paired_differences": heldout,
            "flow_k8_dev": {"success": float(f8.success), "max_coverage": float(f8.max_coverage),
                            "note": "k = 8 was chosen on development starts by the secondary rule; "
                                    "it was not run on held-out starts"},
            "nn_5px_primary_rule": nn5}


def main():
    cfg = load_config()
    ex = cfg["experiment"]
    v21 = load_rows("results/v21/experiment")
    check_v21_grid(v21, cfg)
    v2 = load_rows("results/v2/experiment")
    orig = v2[(v2.policy == "model") & (v2.noise == 0)]
    clean = pd.concat([orig, v21[v21.noise == 0]], ignore_index=True)
    idx = resample_index(clean.env_seed.nunique(), ex["bootstrap"], ex["bootstrap_seed"])
    result = {"same_as_v2": check_same_as_v2(v21, v2), "step1": step1(clean, idx), "step2": step2(v21),
              "step3": step3(cfg), "meta": run_metadata(cfg)}
    write_json("results/v21/analysis.json", result)
    pd.DataFrame(result["step1"]["table"]).to_csv(ROOT / "results/v21/step1_table.csv", index=False)
    s1 = result["step1"]
    print("same as v2:", result["same_as_v2"])
    print("best k:", s1["best_k"])
    print("flow - mlp150k at best k:", s1["flow_minus_mlp150k_at_best_k"])
    print("flow - mlp20k at best k:", s1["flow_minus_mlp20k_at_best_k"])
    print("conclusion:", s1["conclusion"], " gap closed:", round(s1["share_of_original_gap_closed"], 3))


if __name__ == "__main__":
    main()
