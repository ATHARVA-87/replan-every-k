"""Statistics and the decision rule.

  python -m replan.stats      # reads results/experiment/*.csv, writes results/summary.csv,
                              # results/decision.json and results/exploratory_thirds.json

Intervals are bootstrap intervals over environment starts: a resample draws 300 starts with
replacement and keeps all 3 training seeds of each drawn start together. The 3 x 300 episodes
are not treated as 900 independent samples, because episodes from the same start are correlated.
"""
import numpy as np
import pandas as pd

from replan import load_config, run_metadata, write_json
from replan.evaluate import load_rows


def matrix(rows, metric):
    """(n_starts, n_train_seeds) array for one setting; rows sorted so starts line up across settings."""
    m = rows.pivot(index="env_seed", columns="train_seed", values=metric).sort_index()
    return m.to_numpy(dtype=float), m.index.to_numpy()


def resample_index(n_starts, B, seed):
    return np.random.default_rng(seed).integers(0, n_starts, size=(B, n_starts))


def bootstrap_ci(per_start, idx):
    """per_start: (n_starts,) values; idx: (B, n_starts) resampled start indices. 95% percentile interval."""
    means = per_start[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarise(rows, idx):
    """One line per (noise, k): per-seed and mean success, mean max coverage, model calls per 100 steps."""
    out = []
    for (noise, k), g in rows.groupby(["noise", "k"]):
        succ, _ = matrix(g, "success")
        cov, _ = matrix(g, "max_coverage")
        line = {"noise": noise, "k": k, "success": succ.mean(),
                "success_ci_low": bootstrap_ci(succ.mean(1), idx)[0],
                "success_ci_high": bootstrap_ci(succ.mean(1), idx)[1],
                "max_coverage": cov.mean(),
                "max_coverage_ci_low": bootstrap_ci(cov.mean(1), idx)[0],
                "max_coverage_ci_high": bootstrap_ci(cov.mean(1), idx)[1],
                "calls_per_100_steps": 100 * g.model_calls.sum() / g.steps.sum(),
                "mean_steps": g.steps.mean()}
        for t, s in zip(sorted(g.train_seed.unique()), succ.mean(0)):
            line[f"success_seed{t}"] = s
        out.append(line)
    return pd.DataFrame(out)


def choose_metric(summary, margin):
    """Main metric is success. If every setting's success is below 10%, switch to mean max coverage
    with a margin of 0.05 (rule fixed before results, section 5 of the brief)."""
    if (summary.success < 0.10).all():
        return "max_coverage", 0.05, "every success rate is below 10%"
    return "success", margin, None


def decide(rows, summary, metric, margin, idx):
    """For each noise level: best k = highest mean; chosen k = the largest k within `margin` of the best.
    Report a paired bootstrap interval of (best - chosen); the choice is statistically established
    only if the whole interval stays within the margin."""
    out = {}
    for noise, s in summary.groupby("noise"):
        means = dict(zip(s.k, s[metric]))
        best = max(means, key=lambda k: (means[k], -k))          # ties go to the smaller k
        chosen = max(k for k in means if means[best] - means[k] <= margin + 1e-12)
        a, _ = matrix(rows[(rows.noise == noise) & (rows.k == best)], metric)
        b, _ = matrix(rows[(rows.noise == noise) & (rows.k == chosen)], metric)
        diff = (a - b).mean(axis=1)                               # paired by start, seeds averaged
        ci = bootstrap_ci(diff, idx)
        calls = dict(zip(s.k, s.calls_per_100_steps))
        out[str(noise)] = {
            "best_k": int(best), "chosen_k": int(chosen),
            "best_value": float(means[best]), "chosen_value": float(means[chosen]),
            "difference": float(diff.mean()), "difference_ci": ci,
            "established": bool(ci[1] <= margin),
            "calls_per_100_steps_chosen": float(calls[chosen]), "calls_per_100_steps_k1": float(calls[1]),
            "fewer_calls_than_k1": float(1 - calls[chosen] / calls[1]),
            "values_by_k": {str(k): float(v) for k, v in means.items()}}
    return out


def thirds(rows, metric):
    """Exploratory: split starts into thirds by the block's initial distance from the goal and find the
    best k within each third. One look, not used for the decision."""
    dist = rows.groupby("env_seed").init_block_dist.first()
    edges = np.quantile(dist, [1 / 3, 2 / 3])
    group = pd.cut(dist, [-np.inf, *edges, np.inf], labels=["near", "middle", "far"])
    rows = rows.assign(third=rows.env_seed.map(group))
    out = {"edges_px": edges.tolist(), "metric": metric, "groups": {}}
    for (third, noise), g in rows.groupby(["third", "noise"], observed=True):
        means = g.groupby("k")[metric].mean()
        out["groups"].setdefault(str(third), {})[str(noise)] = {
            "best_k": int(means.idxmax()), "by_k": {str(k): float(v) for k, v in means.items()},
            "n_starts": int(g.env_seed.nunique())}
    return out


def main():
    cfg = load_config()
    ex = cfg["experiment"]
    rows = load_rows("results/experiment")
    n_starts = rows.env_seed.nunique()
    idx = resample_index(n_starts, ex["bootstrap"], ex["bootstrap_seed"])

    summary = summarise(rows, idx)
    summary.to_csv("results/summary.csv", index=False)
    metric, margin, reason = choose_metric(summary, ex["margin"])
    decision = decide(rows, summary, metric, margin, idx)
    meta = run_metadata(cfg)
    write_json("results/decision.json", {"metric": metric, "margin": margin, "metric_switch_reason": reason,
                                         "n_starts": n_starts, "n_train_seeds": int(rows.train_seed.nunique()),
                                         "by_noise": decision, "meta": meta})
    write_json("results/exploratory_thirds.json", {**thirds(rows, metric), "meta": meta})
    print(summary[["noise", "k", "success", "max_coverage", "calls_per_100_steps"]].round(3).to_string(index=False))
    for noise, d in decision.items():
        print(f"noise {noise}: best k {d['best_k']}, chosen k {d['chosen_k']}, "
              f"diff {d['difference']:.3f} CI {np.round(d['difference_ci'], 3)}, established {d['established']}")


if __name__ == "__main__":
    main()
