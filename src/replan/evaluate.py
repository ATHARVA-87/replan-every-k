"""Evaluator: run policies on fixed environment starts and save one row per episode.

  python -m replan.evaluate baselines            # hold still, random, nearest neighbour (dev starts, clean)
  python -m replan.evaluate experiment           # 3 training seeds x 5 k x 3 noise levels (dev starts)
  python -m replan.evaluate final --final        # the one-time final test (final starts, clean)

Each setting is saved to its own CSV as soon as it finishes, so a crash loses nothing; settings
whose CSV already exists are skipped. The first line of each CSV is '# ' + JSON run metadata.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from replan import ROOT, load_config, run_metadata
from replan.rollout import hold_still_policy, make_env, run_episode


# ---------- core ----------

def seed_list(cfg, which):
    lo, hi = cfg["eval"][f"{which}_seeds"]
    return list(range(lo, hi))


def check_seeds(env_seeds, cfg, final):
    """The final-test starts may only be used with an explicit final flag."""
    lo, hi = cfg["eval"]["final_seeds"]
    if not final and any(lo <= s < hi for s in env_seeds):
        raise ValueError(f"seeds {lo}..{hi - 1} are the final test; pass --final to use them")
    rlo, rhi = cfg["eval"].get("retired_final_seeds", [0, 0])
    if any(rlo <= s < rhi for s in env_seeds):
        raise ValueError(f"seeds {rlo}..{rhi - 1} were v1's final test and are not used again")


def evaluate(policy_for_seed, env_seeds, k, noise_std, train_seed, cfg, final=False):
    """policy_for_seed(env_seed) -> policy. Returns one row (dict) per episode."""
    check_seeds(env_seeds, cfg, final)
    env = make_env()
    rows = []
    for s in env_seeds:
        row = run_episode(env, policy_for_seed(s), s, k, noise_std, cfg["eval"]["max_steps"])
        rows.append({"train_seed": train_seed, **row})
    env.close()
    return rows


# ---------- policies by name ----------

def random_policy(env_seed, horizon=16):
    rng = np.random.default_rng(env_seed)
    return lambda prev, obs, step=0: rng.uniform(0, 512, size=(horizon, 2))


def policy_factory(name, train_seed, cfg):
    """Return policy_for_seed for a policy name: 'model', 'hold', 'random' or 'nn'."""
    if name == "hold":
        return lambda s: hold_still_policy(cfg["policy"]["horizon"])
    if name == "random":
        return lambda s: random_policy(s, cfg["policy"]["horizon"])
    from replan import policy as pol
    if name == "nn":
        p = pol.nearest_neighbour_policy(cfg)
        return lambda s: p
    if name == "model":
        p = pol.load_policy(Path(cfg["train"]["out_dir"]) / f"seed{train_seed}.pt")
        return lambda s: p
    if name == "mlp150k":
        p = pol.load_policy(Path(cfg["mlp150k"]["out_dir"]) / f"mlp150k_seed{train_seed}.pt")
        return lambda s: p
    if name == "flow":
        model, norm, _ = pol.load_flow(Path(cfg["flow"]["out_dir"]) / f"flow_seed{train_seed}.pt")
        return lambda s: pol.FlowPolicy(model, norm, train_seed, s, cfg["flow"]["euler_steps"])
    raise ValueError(name)


# ---------- running a grid of settings in parallel ----------

def csv_path(out_dir, s):
    return ROOT / out_dir / f"{s['policy']}_seed{s['train_seed']}_k{s['k']}_noise{s['noise']}.csv"


def run_setting(job):
    """One setting = one CSV. Runs in a worker process."""
    import torch
    torch.set_num_threads(1)     # many processes in parallel; one thread each is fastest for batch-1 inference
    s, seeds, final, out_dir, cfg = job
    policy_for_seed = policy_factory(s["policy"], s["train_seed"], cfg)
    rows = evaluate(policy_for_seed, seeds, s["k"], s["noise"], s["train_seed"], cfg, final)
    df = pd.DataFrame(rows)
    df.insert(0, "policy", s["policy"])
    path = csv_path(out_dir, s)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("# " + json.dumps(run_metadata(cfg)) + "\n")
        df.to_csv(f, index=False)
    tmp.rename(path)             # only a complete file counts as done
    return f"{path.name}: success {df.success.mean():.3f}, max cov {df.max_coverage.mean():.3f}"


def run_grid(settings, seeds, out_dir, cfg, final=False, workers=None):
    todo = [s for s in settings if not csv_path(out_dir, s).exists()]
    print(f"{len(settings) - len(todo)} settings done already, {len(todo)} to run")
    jobs = [(s, seeds, final, out_dir, cfg) for s in todo]
    workers = workers or max(1, min(len(jobs), os.cpu_count() - 2))
    with mp.get_context("spawn").Pool(workers) as pool:
        for msg in pool.imap_unordered(run_setting, jobs):
            print(msg, flush=True)
    return load_rows(out_dir)


def load_rows(out_dir):
    files = sorted((ROOT / out_dir).glob("*.csv"))
    return pd.concat([pd.read_csv(f, comment="#") for f in files], ignore_index=True)


# ---------- the three runs ----------

def baselines(cfg):
    settings = [{"policy": p, "train_seed": 0, "k": k, "noise": 0}
                for p, ks in [("hold", [1]), ("random", [1]), ("nn", [1, 16])] for k in ks]
    return run_grid(settings, seed_list(cfg, "dev"), "results/baselines", cfg)


def experiment(cfg):
    ex = cfg["experiment"]
    settings = [{"policy": "model", "train_seed": t, "k": k, "noise": n}
                for t in cfg["train"]["seeds"] for k in ex["ks"] for n in ex["noise_stds"]]
    return run_grid(settings, seed_list(cfg, "dev"), "results/experiment", cfg)


def tuning(cfg, tag):
    """Judge a training change on dev starts: all 5 k, clean sensing, averaged over k and seeds,
    so tuning does not favour any particular k."""
    settings = [{"policy": "model", "train_seed": t, "k": k, "noise": 0}
                for t in cfg["train"]["seeds"] for k in cfg["experiment"]["ks"]]
    rows = run_grid(settings, seed_list(cfg, "dev"), f"results/tuning/{tag}", cfg)
    print(f"{tag}: mean success {rows.success.mean():.4f}, mean max coverage {rows.max_coverage.mean():.4f}")
    print(rows.groupby("k")[["success", "max_coverage"]].mean())
    return rows


# ---------- v2 runs (results under results/v2/) ----------

def v2_settings(policy, cfg, ks=None, noises=None, seeds=None):
    """Nearest neighbour has no training seed, so it runs once (train_seed 0)."""
    ks = ks or cfg["experiment"]["ks"]
    noises = cfg["experiment"]["noise_stds"] if noises is None else noises
    seeds = [0] if policy == "nn" else (seeds or cfg["train"]["seeds"])
    return [{"policy": policy, "train_seed": t, "k": k, "noise": n} for t in seeds for k in ks for n in noises]


def v2_tuning(cfg, tag):
    """Same rule as v1 tuning: dev starts, clean, all 5 k, success averaged over k and seeds."""
    rows = run_grid(v2_settings("flow", cfg, noises=[0]), seed_list(cfg, "dev"), f"results/v2/tuning/{tag}", cfg)
    print(f"{tag}: mean success {rows.success.mean():.4f}, mean max coverage {rows.max_coverage.mean():.4f}")
    print(rows.groupby("k")[["success", "max_coverage"]].mean())


def v2_experiment(cfg):
    settings = sum((v2_settings(p, cfg) for p in ["model", "flow", "nn"]), [])
    return run_grid(settings, seed_list(cfg, "dev"), "results/v2/experiment", cfg)


V21_NOISES = (0, 5)


def v21_settings(cfg):
    return sum((v2_settings(p, cfg, noises=V21_NOISES) for p in ["mlp150k", "flow", "nn"]), [])


def v21_experiment(cfg):
    """v2.1: 150,000-step MLP, flow and nearest neighbour, all k, noise 0 and 5 px, dev starts only.
    Flow and nearest neighbour repeat v2 settings to record pusher motion; all other columns must match v2."""
    return run_grid(v21_settings(cfg), seed_list(cfg, "dev"), "results/v21/experiment", cfg)


def v2_final(cfg):
    """Run once after tagging v2.0: clean sensing, each policy at k = 1 and at its best development k."""
    best = json.loads((ROOT / "results/v2/decision.json").read_text())["best_dev_k_clean"]
    settings = sum((v2_settings(p, cfg, ks=sorted({1, best[p]}), noises=[0]) for p in ["model", "flow", "nn"]), [])
    return run_grid(settings, seed_list(cfg, "final"), "results/v2/final", cfg, final=True)


def final_test(cfg):
    """Run once, after the code is frozen: clean sensing, k = 1, the best k and the chosen k."""
    decision = json.loads((ROOT / "results/decision.json").read_text())["by_noise"]["0"]
    ks = sorted({1, decision["best_k"], decision["chosen_k"]})
    settings = [{"policy": "model", "train_seed": t, "k": k, "noise": 0}
                for t in cfg["train"]["seeds"] for k in ks]
    return run_grid(settings, seed_list(cfg, "final"), "results/final", cfg, final=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=["baselines", "tuning", "experiment", "final",
                                    "v2tuning", "v2experiment", "v2final", "v21experiment"])
    ap.add_argument("--final", action="store_true", help="allow the final-test starts")
    ap.add_argument("--tag", default="attempt0", help="name of the tuning attempt")
    args = ap.parse_args()
    cfg = load_config()
    if args.run == "tuning":
        tuning(cfg, args.tag)
    elif args.run == "v2tuning":
        v2_tuning(cfg, args.tag)
    elif args.run == "v21experiment":
        v21_experiment(cfg)
    elif args.run == "v2experiment":
        v2_experiment(cfg)
    elif args.run == "v2final":
        if not args.final:
            raise SystemExit("the final test needs --final")
        v2_final(cfg)
    elif args.run == "final":
        if not args.final:
            raise SystemExit("the final test needs --final")
        final_test(cfg)
    else:
        {"baselines": baselines, "experiment": experiment}[args.run](cfg)


if __name__ == "__main__":
    main()
