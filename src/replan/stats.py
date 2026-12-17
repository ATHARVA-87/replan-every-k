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


# ---------- v2 ----------

def summarise_v2(rows, idx):
    out = []
    for policy, g in rows.groupby("policy"):
        s = summarise(g, idx)
        sums = g.groupby(["noise", "k"])[["model_calls", "network_passes", "steps"]].sum().reset_index()
        s = s.merge(sums, on=["noise", "k"])
        s["plans_per_100_steps"] = 100 * s.model_calls / s.steps
        s["network_passes_per_100_steps"] = 100 * s.network_passes / s.steps
        s.insert(0, "policy", policy)
        out.append(s.drop(columns=["model_calls", "network_passes", "steps", "calls_per_100_steps"]))
    return pd.concat(out, ignore_index=True)


def margin_rule(rows, s, metric, margin, idx):
    """Largest k whose mean `metric` is within `margin` of the best k; paired interval of best - chosen."""
    means = dict(zip(s.k, s[metric]))
    best = max(means, key=lambda k: (means[k], -k))
    chosen = max(k for k in means if means[best] - means[k] <= margin + 1e-12)
    a, _ = matrix(rows[rows.k == best], metric)
    b, _ = matrix(rows[rows.k == chosen], metric)
    diff = (a - b).mean(axis=1)
    ci = bootstrap_ci(diff, idx)
    return {"metric": metric, "margin": margin, "best_k": int(best), "chosen_k": int(chosen),
            "best_value": float(means[best]), "chosen_value": float(means[chosen]),
            "difference": float(diff.mean()), "difference_ci": ci, "established": bool(ci[1] <= margin),
            "values_by_k": {str(k): float(v) for k, v in means.items()}}


def decide_v2(rows, summary, idx, ex):
    """Primary: the 5-point success rule, applied only if the best success is at least 30%, else
    'no decision' (max coverage shown). Secondary: largest k within 0.05 of the best mean max coverage."""
    out = {}
    for (policy, noise), s in summary.groupby(["policy", "noise"]):
        r = rows[(rows.policy == policy) & (rows.noise == noise)]
        best_success = float(s.success.max())
        primary = (margin_rule(r, s, "success", ex["margin"], idx) if best_success >= ex["min_best_success"]
                   else {"decision": "no decision", "reason": f"best success {best_success:.3f} is below "
                         f"{ex['min_best_success']}", "max_coverage_by_k": {str(k): float(v) for k, v in zip(s.k, s.max_coverage)}})
        secondary = {"label": "secondary", **margin_rule(r, s, "max_coverage", ex["coverage_margin"], idx)}
        out.setdefault(policy, {})[str(noise)] = {"primary": primary, "secondary": secondary}
    return out


def paired_policy_difference(rows, a, b, idx, metric="success"):
    """Mean over all settings of (policy a - policy b), per start (training seeds averaged), bootstrapped."""
    def per_start(p):
        g = rows[rows.policy == p].groupby("env_seed")[metric].mean()
        return g.sort_index()
    pa, pb = per_start(a), per_start(b)
    assert (pa.index == pb.index).all()
    diff = (pa - pb).to_numpy()
    return {"a": a, "b": b, "metric": metric, "difference": float(diff.mean()), "ci": bootstrap_ci(diff, idx),
            "settings": "all k and noise levels, dev starts"}


def best_dev_k_clean(summary):
    out = {}
    for policy, s in summary[summary.noise == 0].groupby("policy"):
        means = dict(zip(s.k, s.success))
        out[policy] = int(max(means, key=lambda k: (means[k], -k)))
    return out


def main_v2(cfg):
    ex = cfg["experiment"]
    rows = load_rows("results/v2/experiment")
    idx = resample_index(rows.env_seed.nunique(), ex["bootstrap"], ex["bootstrap_seed"])
    summary = summarise_v2(rows, idx)
    summary.to_csv("results/v2/summary.csv", index=False)
    flow_vs_mlp = paired_policy_difference(rows, "flow", "model", idx)
    flow_vs_mlp["flow_replaces_mlp"] = bool(flow_vs_mlp["ci"][0] > 0)
    write_json("results/v2/decision.json", {
        "rules": {"primary": f"5-point success rule only if best success >= {ex['min_best_success']}",
                  "secondary": f"largest k within {ex['coverage_margin']} of the best mean max coverage"},
        "by_policy": decide_v2(rows, summary, idx, ex),
        "flow_vs_mlp_success": flow_vs_mlp,
        "flow_vs_mlp_max_coverage": paired_policy_difference(rows, "flow", "model", idx, "max_coverage"),
        "flow_vs_nn_success": paired_policy_difference(rows, "flow", "nn", idx),
        "mlp_vs_nn_success": paired_policy_difference(rows, "model", "nn", idx),
        "best_dev_k_clean": best_dev_k_clean(summary),
        "n_starts": int(rows.env_seed.nunique()), "meta": run_metadata(cfg)})
    print(summary[["policy", "noise", "k", "success", "max_coverage", "plans_per_100_steps",
                   "network_passes_per_100_steps"]].round(3).to_string(index=False))


def main():
    import sys
    cfg = load_config()
    if "--v2" in sys.argv:
        return main_v2(cfg)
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
