"""Write-up assets, generated only from files in results/.

  python -m replan.report          # figure + tables into README.md (between <!-- name --> markers)
  python -m replan.report --gif    # also render the k = 1 vs k = 16 example GIF
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from replan import ROOT, load_config

NOISE_COLORS = {0: "#6aabf1", 5: "#257de0", 10: "#0f4a96"}   # one blue ramp, light -> dark = more noise
NOISE_MARKERS = {0: "o", 5: "s", 10: "^"}


def read(path):
    return json.loads((ROOT / path).read_text())


def pct(x):
    return f"{100 * x:.1f}%"


# ---------- figure ----------

def figure(summary, path="results/figures/success_vs_k.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ks = sorted(summary.k.unique())
    for noise, s in summary.groupby("noise"):
        s = s.sort_values("k")
        y = 100 * s.success.to_numpy()
        err = 100 * np.vstack([s.success - s.success_ci_low, s.success_ci_high - s.success])
        ax.errorbar(s.k, y, yerr=err, color=NOISE_COLORS[noise], marker=NOISE_MARKERS[noise], markersize=7,
                    linewidth=2, capsize=3, elinewidth=1.2, label=f"noise {noise} px")
        ax.annotate(f"{noise} px", (s.k.iloc[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#191919")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlim(0.8, 24)
    ax.set_xlabel("k: actions executed before re-planning (of 16 predicted)")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, title="keypoint noise (std)", title_fontsize=9)
    ax.set_title("PushT dev starts: 300 starts x 3 training seeds, 95% bootstrap intervals over starts",
                 fontsize=8.5, color="#666666", loc="left")
    fig.tight_layout()
    out = ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ---------- tables (markdown) ----------

def results_table(summary):
    seeds = sorted(c for c in summary.columns if c.startswith("success_seed"))
    head = ("| noise (px) | k | success [95% CI] | per seed | max coverage [95% CI] | model calls / 100 steps |\n"
            "|---|---|---|---|---|---|\n")
    lines = []
    for _, r in summary.sort_values(["noise", "k"]).iterrows():
        per_seed = " / ".join(pct(r[c]) for c in seeds)
        lines.append(f"| {r.noise} | {r.k} | {pct(r.success)} [{pct(r.success_ci_low)}, {pct(r.success_ci_high)}] "
                     f"| {per_seed} | {r.max_coverage:.3f} [{r.max_coverage_ci_low:.3f}, {r.max_coverage_ci_high:.3f}] "
                     f"| {r.calls_per_100_steps:.1f} |")
    return head + "\n".join(lines)


def decision_table(decision):
    fmt = pct if decision["metric"] == "success" else (lambda x: f"{x:.3f}")
    head = ("| noise (px) | best k | chosen k | best | chosen | difference [95% CI] | established | fewer calls than k = 1 |\n"
            "|---|---|---|---|---|---|---|---|\n")
    lines = []
    for noise, d in decision["by_noise"].items():
        lo, hi = d["difference_ci"]
        lines.append(f"| {noise} | {d['best_k']} | {d['chosen_k']} | {fmt(d['best_value'])} | {fmt(d['chosen_value'])} "
                     f"| {fmt(d['difference'])} [{fmt(lo)}, {fmt(hi)}] | {'yes' if d['established'] else 'no'} "
                     f"| {pct(d['fewer_calls_than_k1'])} |")
    return head + "\n".join(lines)


def baselines_table():
    from replan.evaluate import load_rows
    rows = load_rows("results/baselines")
    names = {"hold": "hold still", "random": "random actions", "nn": "nearest neighbour"}
    head = "| baseline | k | success | mean max coverage |\n|---|---|---|---|\n"
    g = rows.groupby(["policy", "k"]).agg(success=("success", "mean"), mean_cov=("max_coverage", "mean")).reset_index()
    lines = [f"| {names[r.policy]} | {r.k} | {pct(r.success)} | {r.mean_cov:.3f} |" for _, r in g.iterrows()]
    return head + "\n".join(lines)


def final_table(summary):
    """Final-test starts next to development numbers, same settings, whatever they show."""
    from replan.evaluate import load_rows
    if not (ROOT / "results/final").exists():
        return "_Final test not run yet._"
    rows = load_rows("results/final")
    from replan.stats import bootstrap_ci, matrix, resample_index
    cfg = load_config()["experiment"]
    idx = resample_index(rows.env_seed.nunique(), cfg["bootstrap"], cfg["bootstrap_seed"])
    head = ("| k | dev success (300 starts) | final success (500 starts) [95% CI] | dev max coverage | final max coverage |\n"
            "|---|---|---|---|---|\n")
    lines = []
    for k, g in rows.groupby("k"):
        m, _ = matrix(g, "success")
        lo, hi = bootstrap_ci(m.mean(1), idx)
        dev = summary[(summary.noise == 0) & (summary.k == k)].iloc[0]
        lines.append(f"| {k} | {pct(dev.success)} | {pct(m.mean())} [{pct(lo)}, {pct(hi)}] "
                     f"| {dev.max_coverage:.3f} | {g.max_coverage.mean():.3f} |")
    return head + "\n".join(lines)


def thirds_table():
    t = read("results/exploratory_thirds.json")
    edges = t["edges_px"]
    ranges = {"near": f"< {edges[0]:.0f} px", "middle": f"{edges[0]:.0f}-{edges[1]:.0f} px", "far": f"> {edges[1]:.0f} px"}
    head = "| start distance | noise (px) | best k | " + " | ".join(f"k={k}" for k in [1, 2, 4, 8, 16]) + " |\n"
    head += "|---|---|---|" + "---|" * 5 + "\n"
    lines = []
    for third in ["near", "middle", "far"]:
        for noise, d in t["groups"][third].items():
            vals = " | ".join(pct(d["by_k"][str(k)]) if t["metric"] == "success" else f"{d['by_k'][str(k)]:.3f}"
                              for k in [1, 2, 4, 8, 16])
            lines.append(f"| {third} ({ranges[third]}) | {noise} | {d['best_k']} | {vals} |")
    return head + "\n".join(lines)


def data_table():
    r = read("results/data_report.json")
    s = r["summary"]
    lines = [f"- {s['episodes']} episodes, {s['frames']} frames, episode length {s['episode_length']['min']}"
             f"-{s['episode_length']['max']} (median {s['episode_length']['median']:.0f}); "
             f"validator {'passed' if r['passed'] else 'FAILED'}."]
    lines += [f"- {i['severity']}: {i['check']}: {i['detail']}" for i in r["issues"]]
    lines.append(f"- T shape matches the simulator's within {s['max_rigid_deviation_px']:.1e} px in every frame; "
                 f"replaying the recorded actions reproduces the recording with median gap "
                 f"{s['replay_max_error_px']['median']:.1e} px.")
    return "\n".join(lines)


DOC_FILES = ["README.md", "docs/v1.md", "docs/v2.md", "docs/v21.md"]


def fill_all(pairs):
    """Replace every <!-- name --> ... <!-- /name --> block in the README and the docs/ result pages."""
    for f in DOC_FILES:
        path = ROOT / f
        if not path.exists():
            continue
        text = path.read_text()
        for name, content in pairs:
            text = fill(text, name, content)
        path.write_text(text)


def fill(text, name, content):
    pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.S)
    return pattern.sub(lambda m: m.group(1) + content + "\n" + m.group(2), text)


# ---------- GIF ----------

def pick_example(rows):
    """One chosen start for the GIF: training seed 0, clean, a start where k = 16 succeeds and k = 1 does not."""
    r = rows[(rows.train_seed == 0) & (rows.noise == 0)]
    by = r.pivot(index="env_seed", columns="k", values="success")
    candidates = by.index[(by[16]) & (~by[1])]
    return int(candidates[0]) if len(candidates) else int(by.index[0])


def gif(rows, path="results/figures/k1_vs_k16.gif"):
    from PIL import Image, ImageDraw
    from replan.policy import load_policy
    from replan.rollout import make_env, run_episode
    seed = pick_example(rows)
    policy = load_policy(ROOT / "results/checkpoints/seed0.pt")
    panels = {}
    for k in [1, 16]:
        env = make_env()
        row, frames = run_episode(env, policy, seed, k, 0.0, record_frames=True)
        env.close()
        panels[k] = (row, frames)
    n = max(len(f) for _, f in panels.values())
    images = []
    for t in range(0, n, 2):                                  # every 2nd frame keeps the file small
        canvas = Image.new("RGB", (2 * 340, 340 + 30), "white")
        for i, k in enumerate([1, 16]):
            row, frames = panels[k]
            img = Image.fromarray(frames[min(t, len(frames) - 1)]).resize((340, 340))
            canvas.paste(img, (i * 340, 30))
            label = f"k={k}  step {min(t, len(frames) - 1)}" + ("  success" if row["success"] and t >= len(frames) - 1 else "")
            ImageDraw.Draw(canvas).text((i * 340 + 8, 8), label, fill="black")
        images.append(canvas)
    out = ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=100, loop=0, optimize=True)
    return {"env_seed": seed, "train_seed": 0, "noise": 0,
            "k1": panels[1][0], "k16": panels[16][0]}


# ---------- v2 ----------

POLICY_COLORS = {"model": "#257de0", "flow": "#f47230", "nn": "#00b894"}   # first three categorical slots
POLICY_MARKERS = {"model": "o", "flow": "s", "nn": "^"}
POLICY_NAMES = {"model": "MLP", "flow": "flow", "nn": "nearest neighbour"}


def figure_v2(summary, path="results/v2/figures/policies_vs_k.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noises = sorted(summary.noise.unique())
    fig, axes = plt.subplots(2, len(noises), figsize=(10, 6), dpi=150, sharex=True, sharey="row")
    for col, noise in enumerate(noises):
        for row, (metric, scale, label) in enumerate([("success", 100, "success rate (%)"),
                                                      ("max_coverage", 1, "mean max coverage")]):
            ax = axes[row, col]
            for policy in ["model", "flow", "nn"]:
                s = summary[(summary.policy == policy) & (summary.noise == noise)].sort_values("k")
                y = scale * s[metric].to_numpy()
                err = scale * np.vstack([s[metric] - s[f"{metric}_ci_low"], s[f"{metric}_ci_high"] - s[metric]])
                ax.errorbar(s.k, y, yerr=err, color=POLICY_COLORS[policy], marker=POLICY_MARKERS[policy],
                            markersize=6, linewidth=2, capsize=3, elinewidth=1.1, label=POLICY_NAMES[policy])
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
            if row == 0:
                ax.set_title(f"noise {noise} px", fontsize=10)
                ax.set_ylim(0, 105 * summary.success_ci_high.max())     # room for every interval in every panel
            else:
                ax.set_xlabel("k (actions executed before re-planning)")
            if col == 0:
                ax.set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("v2, dev starts: 300 starts x 3 training seeds (nearest neighbour: 1), 95% bootstrap intervals over starts",
                 fontsize=9, color="#666666", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def results_table_v2(summary):
    head = ("| policy | noise (px) | k | success [95% CI] | per seed | max coverage [95% CI] | plans / 100 steps | network passes / 100 steps |\n"
            "|---|---|---|---|---|---|---|---|\n")
    lines = []
    for _, r in summary.sort_values(["policy", "noise", "k"]).iterrows():
        seeds = [c for c in summary.columns if c.startswith("success_seed") and not pd.isna(r[c])]
        lines.append(f"| {POLICY_NAMES[r.policy]} | {r.noise} | {r.k} | {pct(r.success)} [{pct(r.success_ci_low)}, {pct(r.success_ci_high)}] "
                     f"| {' / '.join(pct(r[c]) for c in seeds)} | {r.max_coverage:.3f} [{r.max_coverage_ci_low:.3f}, {r.max_coverage_ci_high:.3f}] "
                     f"| {r.plans_per_100_steps:.1f} | {r.network_passes_per_100_steps:.0f} |")
    return head + "\n".join(lines)


def decision_table_v2(decision):
    head = ("| policy | noise (px) | primary (success, 5 points, only if best >= 30%) | secondary (max coverage, within 0.05) | secondary: best - chosen [95% CI] |\n"
            "|---|---|---|---|---|\n")
    lines = []
    for policy in ["model", "flow", "nn"]:
        for noise, d in decision["by_policy"][policy].items():
            p, s = d["primary"], d["secondary"]
            if p.get("decision") == "no decision":
                prim = f"no decision ({p['reason']})"
            else:
                prim = (f"k = {p['chosen_k']} (best k = {p['best_k']}, {pct(p['best_value'])}; gap {pct(p['difference'])} "
                        f"[{pct(p['difference_ci'][0])}, {pct(p['difference_ci'][1])}], "
                        f"{'established' if p['established'] else 'not established'})")
            lo, hi = s["difference_ci"]
            lines.append(f"| {POLICY_NAMES[policy]} | {noise} | {prim} | k = {s['chosen_k']} (best k = {s['best_k']}, {s['best_value']:.3f}) "
                         f"| {s['difference']:.3f} [{lo:.3f}, {hi:.3f}]{'' if s['established'] else ', not established'} |")
    return head + "\n".join(lines)


def comparison_table_v2(decision):
    head = "| comparison (dev, all 15 settings, paired by start) | difference [95% CI] |\n|---|---|\n"
    lines = []
    for key, label, fmt in [("flow_vs_mlp_success", "flow - MLP, success", pct),
                            ("flow_vs_mlp_max_coverage", "flow - MLP, max coverage", lambda x: f"{x:.3f}"),
                            ("flow_vs_nn_success", "flow - nearest neighbour, success", pct),
                            ("mlp_vs_nn_success", "MLP - nearest neighbour, success", pct)]:
        d = decision[key]
        lines.append(f"| {label} | {fmt(d['difference'])} [{fmt(d['ci'][0])}, {fmt(d['ci'][1])}] |")
    verdict = "yes" if decision["flow_vs_mlp_success"]["flow_replaces_mlp"] else "no"
    return head + "\n".join(lines) + f"\n\nFlow replaces the MLP as main policy (interval above 0): **{verdict}**."


def final_table_v2(summary):
    from replan.evaluate import load_rows
    from replan.stats import bootstrap_ci, matrix, resample_index
    if not (ROOT / "results/v2/final").exists():
        return "_v2 final test not run yet._"
    rows = load_rows("results/v2/final")
    cfg = load_config()["experiment"]
    idx = resample_index(rows.env_seed.nunique(), cfg["bootstrap"], cfg["bootstrap_seed"])
    head = ("| policy | k | dev success | final success (500 starts) [95% CI] | dev max coverage | final max coverage |\n"
            "|---|---|---|---|---|---|\n")
    lines = []
    for (policy, k), g in rows.groupby(["policy", "k"]):
        m, _ = matrix(g, "success")
        lo, hi = bootstrap_ci(m.mean(1), idx)
        dev = summary[(summary.policy == policy) & (summary.noise == 0) & (summary.k == k)].iloc[0]
        lines.append(f"| {POLICY_NAMES[policy]} | {k} | {pct(dev.success)} | {pct(m.mean())} [{pct(lo)}, {pct(hi)}] "
                     f"| {dev.max_coverage:.3f} | {g.max_coverage.mean():.3f} |")
    return head + "\n".join(lines)


def side_by_side(summary_v2, decision_v2):
    """v1 and v2 main policies next to each other, all values read from results/."""
    from replan.evaluate import load_rows
    v1s = pd.read_csv(ROOT / "results/summary.csv")
    v1d = read("results/decision.json")["by_noise"]["0"]
    v1_best = v1s[v1s.noise == 0].sort_values(["success", "k"], ascending=[False, True]).iloc[0]
    v1_cov = v1s[v1s.noise == 0].sort_values("max_coverage", ascending=False).iloc[0]
    fl = summary_v2[(summary_v2.policy == "flow") & (summary_v2.noise == 0)]
    fl_best = fl.sort_values(["success", "k"], ascending=[False, True]).iloc[0]
    fl_cov = fl.sort_values("max_coverage", ascending=False).iloc[0]
    sec = decision_v2["by_policy"]["flow"]["0"]["secondary"]
    fl_chosen = fl[fl.k == sec["chosen_k"]].iloc[0]
    v1_final = load_rows("results/final")
    v1_final_best = v1_final[v1_final.k == v1d["chosen_k"]].success.mean()
    v2_final = load_rows("results/v2/final") if (ROOT / "results/v2/final").exists() else None
    fl_final = (pct(v2_final[(v2_final.policy == "flow") & (v2_final.k == int(fl_best.k))].success.mean())
                if v2_final is not None else "not run")
    rows = [
        ("main policy", "MLP regression, 20,000 steps", "flow matching, 150,000 steps, 10 Euler steps"),
        ("decision rule (clean)", f"5-point success rule: k = {v1d['chosen_k']}",
         f"primary: no decision (best success below 30%); secondary (max coverage): k = {sec['chosen_k']}"),
        ("best clean dev success", f"{pct(v1_best.success)} (k = {int(v1_best.k)})", f"{pct(fl_best.success)} (k = {int(fl_best.k)})"),
        ("held-out success at that k", f"{pct(v1_final_best)} (k = {v1d['chosen_k']})", f"{fl_final} (k = {int(fl_best.k)})"),
        ("best clean dev max coverage", f"{v1_cov.max_coverage:.3f} (k = {int(v1_cov.k)})", f"{fl_cov.max_coverage:.3f} (k = {int(fl_cov.k)})"),
        ("plans / 100 steps at the chosen k", f"{v1s[(v1s.noise == 0) & (v1s.k == v1d['chosen_k'])].calls_per_100_steps.iloc[0]:.1f}",
         f"{fl_chosen.plans_per_100_steps:.1f}"),
        ("network passes / 100 steps at the chosen k", f"{v1s[(v1s.noise == 0) & (v1s.k == v1d['chosen_k'])].calls_per_100_steps.iloc[0]:.1f}",
         f"{fl_chosen.network_passes_per_100_steps:.1f}"),
    ]
    return "| | v1 | v2 |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)


def main_v2():
    summary = pd.read_csv(ROOT / "results/v2/summary.csv")
    decision = read("results/v2/decision.json")
    figure_v2(summary)
    fill_all([("v2results", results_table_v2(summary)), ("v2decision", decision_table_v2(decision)),
              ("v2compare", comparison_table_v2(decision)), ("v2final", final_table_v2(summary)),
              ("sidebyside", side_by_side(summary, decision))])
    print("v2 README tables and figure updated")


# ---------- v2.1 ----------

V21_STYLE = {"model": ("#84b9f3", "--", "o", "MLP 20k"), "mlp150k": ("#1757ac", "-", "o", "MLP 150k"),
             "flow": ("#f47230", "-", "s", "flow 150k"), "nn": ("#00b894", "-", "^", "nearest neighbour")}
V21_NAMES = {"model": "MLP, 20,000 steps", "mlp150k": "MLP, 150,000 steps", "flow": "flow, 150,000 steps",
             "nn": "nearest neighbour"}


def figure_v21(table, path="results/v21/figures/clean_policies_vs_k.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150)
    for ax, (metric, scale, label) in zip(axes, [("success", 100, "success rate (%)"),
                                                 ("max_coverage", 1, "mean max coverage")]):
        for policy in ["model", "mlp150k", "flow", "nn"]:
            color, ls, marker, name = V21_STYLE[policy]
            g = df[df.policy == policy].sort_values("k")
            y = scale * g[metric].to_numpy()
            if metric == "success":
                lo = np.array([c[0] for c in g.success_ci]); hi = np.array([c[1] for c in g.success_ci])
                ax.errorbar(g.k, y, yerr=100 * np.vstack([g.success - lo, hi - g.success]), color=color, ls=ls,
                            marker=marker, markersize=6, linewidth=2, capsize=3, elinewidth=1.1, label=name)
            else:
                ax.plot(g.k, y, color=color, ls=ls, marker=marker, markersize=6, linewidth=2, label=name)
            ax.annotate(name, (16, y[-1]), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=8, color="#191919")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlim(0.8, 60)
        ax.set_xlabel("k (actions executed before re-planning)")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(bottom=0)
    fig.suptitle("Clean sensing, 300 development starts x 3 training seeds (nearest neighbour: 1); "
                 "success with 95% bootstrap intervals over starts", fontsize=9, color="#666666", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def step1_table(a):
    t = pd.DataFrame(a["step1"]["table"])
    head = "| policy | k | success [95% CI] | seed 0 / 1 / 2 | mean max coverage |\n|---|---|---|---|---|\n"
    lines = []
    for policy in ["model", "mlp150k", "flow", "nn"]:
        for _, r in t[t.policy == policy].sort_values("k").iterrows():
            seeds = " / ".join(pct(r[c]) for c in ["success_seed0", "success_seed1", "success_seed2"]
                               if c in r and not pd.isna(r[c]))
            best = " **(best k)**" if r.k == a["step1"]["best_k"][policy] else ""
            lines.append(f"| {V21_NAMES[policy]} | {r.k}{best} | {pct(r.success)} [{pct(r.success_ci[0])}, {pct(r.success_ci[1])}] "
                         f"| {seeds} | {r.max_coverage:.3f} |")
    return head + "\n".join(lines)


def step1_compact(a):
    """One row per policy at its best k (README), with the v2 held-out success where that setting was run."""
    from replan.evaluate import load_rows
    t = pd.DataFrame(a["step1"]["table"])
    final = load_rows("results/v2/final")
    head = ("| policy | best dev k | dev success [95% CI] | dev success by seed (0 / 1 / 2) | dev mean max coverage "
            "| held-out success, same k |\n|---|---|---|---|---|---|\n")
    lines = []
    for policy in ["model", "mlp150k", "flow", "nn"]:
        r = t[(t.policy == policy) & (t.k == a["step1"]["best_k"][policy])].iloc[0]
        seeds = " / ".join(pct(r[c]) for c in ["success_seed0", "success_seed1", "success_seed2"]
                           if c in r and not pd.isna(r[c]))
        f = final[(final.policy == policy) & (final.k == r.k)]
        held = pct(f.success.mean()) if len(f) else "not run"
        lines.append(f"| {V21_NAMES[policy]} | {r.k} | {pct(r.success)} [{pct(r.success_ci[0])}, {pct(r.success_ci[1])}] "
                     f"| {seeds or 'one run'} | {r.max_coverage:.3f} | {held} |")
    return head + "\n".join(lines)


def paired_table(a):
    s1 = a["step1"]
    def row(d, label):
        return f"| {label} | {pct(d['difference'])} [{pct(d['ci'][0])}, {pct(d['ci'][1])}] |"
    b = s1["flow_minus_mlp150k_at_best_k"]; o = s1["flow_minus_mlp20k_at_best_k"]
    lines = [row(b, f"flow (k = {b['k_a']}) - MLP 150k (k = {b['k_b']}), each at its best k"),
             row(o, f"flow (k = {o['k_a']}) - MLP 20k (k = {o['k_b']}), each at its best k (original gap)")]
    lines += [row(d, f"flow - MLP 150k, both at k = {d['k_a']}") for d in s1["flow_minus_mlp150k_matching_k"]]
    return ("| paired difference in success (dev, clean, by start) | difference [95% CI] |\n|---|---|\n" + "\n".join(lines)
            + f"\n\n**Conclusion: {s1['conclusion']}.** " + gap_sentence(s1))


def gap_sentence(s1):
    closed, o, b = s1["share_of_original_gap_closed"], s1["flow_minus_mlp20k_at_best_k"], s1["flow_minus_mlp150k_at_best_k"]
    if closed >= 0:
        return (f"Training the MLP for 150,000 steps closed {pct(closed)} of the original best-k gap "
                f"({pct(o['difference'])} -> {pct(b['difference'])}).")
    return (f"Training the MLP for 150,000 steps closed none of the original best-k gap: it grew by {pct(-closed)} "
            f"({pct(o['difference'])} -> {pct(b['difference'])}).")


def stuck_table(a):
    df = pd.DataFrame(a["step2"]["by_setting"])
    head = "| policy | noise (px) | " + " | ".join(f"k = {k}" for k in [1, 2, 4, 8, 16]) + " |\n|---|---|" + "---|" * 5 + "\n"
    lines = []
    for policy in ["mlp150k", "flow", "nn"]:
        for noise in [0, 5]:
            g = df[(df.policy == policy) & (df.noise == noise)].set_index("k")
            cells = " | ".join(f"{pct(g.loc[k, 'stuck_share'])} (success {pct(g.loc[k, 'success'])})" for k in [1, 2, 4, 8, 16])
            lines.append(f"| {V21_NAMES[policy]} | {noise} | {cells} |")
    return head + "\n".join(lines)


def heldout_table(a):
    names = {"flow": "flow", "model": "MLP 20k", "nn": "nearest neighbour"}
    lines = [f"| {names[d['a']]} (k = {d['k_a']}) - {names[d['b']]} (k = {d['k_b']}) | {pct(d['difference'])} "
             f"[{pct(d['ci'][0])}, {pct(d['ci'][1])}] |" for d in a["step3"]["heldout_paired_differences"]]
    return ("| v2 held-out paired difference in success (500 starts, from saved rows) | difference [95% CI] |\n|---|---|\n"
            + "\n".join(lines))


def main_v21():
    a = read("results/v21/analysis.json")
    figure_v21(a["step1"]["table"])
    fill_all([("v21step1", step1_table(a)), ("v21compact", step1_compact(a)), ("v21paired", paired_table(a)),
              ("v21stuck", stuck_table(a)), ("v21heldout", heldout_table(a))])
    print("v2.1 tables and figure updated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v21", action="store_true")
    args = ap.parse_args()
    if args.v21:
        return main_v21()
    if args.v2:
        return main_v2()
    summary = pd.read_csv(ROOT / "results/summary.csv")
    decision = read("results/decision.json")
    figure(summary)
    if args.gif:
        from replan.evaluate import load_rows
        info = gif(load_rows("results/experiment"))
        (ROOT / "results/figures/gif_example.json").write_text(json.dumps(info, indent=2, default=float))
    fill_all([("results", results_table(summary)), ("decision", decision_table(decision)),
              ("baselines", baselines_table()), ("final", final_table(summary)),
              ("thirds", thirds_table()), ("data", data_table())])
    print("README tables and figure updated")


if __name__ == "__main__":
    main()
