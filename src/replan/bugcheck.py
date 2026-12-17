"""v2 step 1, bug check: can an MLP that has memorised 5 demos reproduce them in closed loop?

  python -m replan.bugcheck        # writes results/v2/bugcheck.json

For each of 5 training episodes, start the simulator in the episode's exact recorded first state
(v1 replay code) and compare:
  replay    - the recorded actions, applied open loop (what the human achieved)
  mlp k=1   - the overfit MLP, re-planning every step
  mlp k=16  - the overfit MLP, re-planning every 16 steps
Also measures the overfit MLP's offline error on the recorded observations, which isolates
normalisation and observation-history mistakes from closed-loop effects.
"""
import numpy as np
import torch

from replan import ROOT, load_config, run_metadata, write_json
from replan.data import get_split, load_episodes, make_samples, select
from replan.policy import load_policy, save_checkpoint
from replan.rollout import make_env, run_episode
from replan.train import train
from replan.validate import set_recorded_state

CKPT = "results/v2/checkpoints/overfit5.pt"
STEPS = 15000      # same length as v1's overfit check


def replay(env, ep):
    """Apply the recorded actions from the recorded start; coverage and success as in an evaluation."""
    set_recorded_state(env, ep["obs"][0])
    max_cov, success, steps = 0.0, False, 0
    for t, a in enumerate(ep["action"]):
        _, _, terminated, _, info = env.step(a)
        max_cov, steps = max(max_cov, float(info["coverage"])), t + 1
        if terminated:
            success = True
            break
    return {"success": success, "max_coverage": round(max_cov, 10), "steps": steps,
            "recorded_length": len(ep["action"])}


def offline_error(policy, ep, horizon):
    """Pixel error of the policy's predictions on the recorded observations (no simulator)."""
    X, Y, M = make_samples([ep], 2, horizon)
    n = X.shape[1] // 2
    pred = np.stack([policy(x[:n], x[n:]) for x in X])
    dist = np.linalg.norm(pred - Y, axis=-1)                      # (T, 16) px
    return {"first_action_px_mean": float(dist[:, 0].mean()),
            "chunk_px_mean_masked": float((dist * M).sum() / M.sum()),
            "chunk_px_max_masked": float((dist * M).max())}


def replay_all(env, episodes):
    """Max coverage reached by replaying every demo: how often do the humans themselves reach success?"""
    mx = np.array([replay(env, ep)["max_coverage"] for ep in episodes])
    return {"n": len(mx), "n_above_0.95": int((mx > 0.95).sum()),
            "max_coverage_quantiles": dict(zip(["min", "p10", "median", "p90", "max"],
                                               np.quantile(mx, [0, .1, .5, .9, 1]).round(4).tolist()))}


def k1_tracking(env, policy, ep, steps=40):
    """Closed loop at k = 1 from the recorded start: how far does the state drift from the demo at the
    same time index? A normalisation, history or timing bug would show up in the first few steps."""
    from replan.rollout import flat_obs
    obs = flat_obs(set_recorded_state(env, ep["obs"][0]))
    prev, dev = obs, []
    for t in range(min(steps, len(ep["obs"]) - 1)):
        a = policy(prev, obs)[0]
        prev = obs
        o, *_ = env.step(a)
        obs = flat_obs(o)
        dev.append(float(np.abs(obs - ep["obs"][t + 1]).max()))
    return {f"t{t}": round(dev[t - 1], 2) for t in [1, 5, 10, 20, 40] if t <= len(dev)}


def main():
    cfg = load_config()
    episodes = load_episodes(cfg["data"])
    split = get_split(cfg["data"], [e["index"] for e in episodes])
    eps = select(episodes, split["train"])[:5]                    # the same 5 episodes as v1's overfit check

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = None
    if not (ROOT / CKPT).exists():                                # train once; later runs reuse the model
        model, norm, log = train(cfg, 0, eps, [], STEPS, device)
        save_checkpoint(ROOT / CKPT, model, norm, cfg["policy"])
    policy = load_policy(CKPT)

    env = make_env()
    per_episode = []
    for ep in eps:
        row = {"episode": ep["index"], "replay": replay(env, ep),
               "offline": offline_error(policy, ep, cfg["policy"]["horizon"]),
               "k1_state_drift_px": k1_tracking(env, policy, ep)}
        for k in [1, 16]:
            r = run_episode(env, policy, env_seed=0, k=k, max_steps=cfg["eval"]["max_steps"], start_obs=ep["obs"][0])
            row[f"mlp_k{k}"] = {key: r[key] for key in ["success", "max_coverage", "steps", "model_calls"]}
        per_episode.append(row)
        print(row, flush=True)
    demos = replay_all(env, episodes)
    env.close()

    summary = {name: {"successes": sum(r[name]["success"] for r in per_episode),
                      "mean_max_coverage": float(np.mean([r[name]["max_coverage"] for r in per_episode]))}
               for name in ["replay", "mlp_k1", "mlp_k16"]}
    old = (ROOT / "results/v2/bugcheck.json")
    import json
    final_loss = log[-1]["train_loss"] if log else json.loads(old.read_text())["final_train_loss"]
    write_json("results/v2/bugcheck.json", {"episodes": [e["index"] for e in eps], "train_steps": STEPS,
                                            "final_train_loss": final_loss, "summary": summary,
                                            "all_demos_replayed": demos,
                                            "per_episode": per_episode, "meta": run_metadata(cfg)})
    print(summary)


if __name__ == "__main__":
    main()
