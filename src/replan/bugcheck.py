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


def k1_pusher_trace(env, policy, ep, steps=21):
    """Check A: per-step pusher error (px) of the k = 1 closed loop against the demo at the same step, and,
    at the first step above 5 px, the closed-loop input and action next to the recorded ones."""
    from replan.rollout import flat_obs
    obs = flat_obs(set_recorded_state(env, ep["obs"][0]))
    prev, trace, first = obs, [], None
    for t in range(min(steps, len(ep["obs"]))):
        a = policy(prev, obs)[0]
        err = float(np.linalg.norm(obs[:2] - ep["obs"][t][:2]))
        trace.append({"t": t, "pusher_err_px": round(err, 2),
                      "keypoint_err_px": round(float(np.abs(obs[2:] - ep["obs"][t][2:]).max()), 2),
                      "action_err_px": round(float(np.linalg.norm(a - ep["action"][t])), 2)})
        if first is None and err > 5:
            rec_prev, rec_now = ep["obs"][max(t - 1, 0)], ep["obs"][t]
            first = {"t": t, "closed_loop_prev_pusher": prev[:2].round(2).tolist(),
                     "recorded_prev_pusher": rec_prev[:2].round(2).tolist(),
                     "closed_loop_pusher": obs[:2].round(2).tolist(), "recorded_pusher": rec_now[:2].round(2).tolist(),
                     "closed_loop_action": a.round(2).tolist(), "recorded_action": ep["action"][t].round(2).tolist(),
                     "model_action_on_recorded_input": policy(rec_prev, rec_now)[0].round(2).tolist()}
        prev = obs
        o, *_ = env.step(a)
        obs = flat_obs(o)
    return {"first_step_above_5px": first, "steps": trace}


def reward_check(env, episodes):
    """Check B: replayed coverage against the recorded next.reward, frame by frame."""
    cov, rew, from_end, ep_ids = [], [], [], []
    for ep in episodes:
        set_recorded_state(env, ep["obs"][0])
        T = len(ep["action"])
        for t, a in enumerate(ep["action"]):
            _, _, terminated, _, info = env.step(a)
            cov.append(info["coverage"]); rew.append(ep["reward"][t]); from_end.append(T - 1 - t); ep_ids.append(ep["index"])
            if terminated:
                break
    cov, rew, from_end, ep_ids = map(np.array, (cov, rew, from_end, ep_ids))
    pred = np.clip(cov / 0.95, 0, 1)
    last, mid = from_end == 0, from_end > 0
    bad_mid = mid & (np.abs(rew - pred) > 0.01)
    prev_pred = np.r_[np.nan, pred[:-1]]
    return {"frames": len(cov),
            "mean_abs_diff_vs_coverage": float(np.abs(rew - cov).mean()),
            "mean_abs_diff_vs_clip_coverage_over_0.95": float(np.abs(rew - pred).mean()),
            "median_ratio_reward_over_coverage": float(np.median(rew[cov > 0.01] / cov[cov > 0.01])),
            "last_frames_off_by_more_than_0.01": int((last & (np.abs(rew - pred) > 0.01)).sum()),
            "last_frame_reward_vs_previous_frame_prediction_mean_abs_diff": float(np.abs(rew[last] - prev_pred[last]).mean()),
            "non_last_frames_off_by_more_than_0.01_by_episode":
                {str(e): int((ep_ids[bad_mid] == e).sum()) for e in np.unique(ep_ids[bad_mid])}}


def replay_hold(env, episodes, max_steps=300):
    """Check C: replay each demo, then keep commanding its last action until step 300."""
    out = []
    for ep in episodes:
        set_recorded_state(env, ep["obs"][0])
        max_cov, success = 0.0, False
        for t in range(max_steps):
            a = ep["action"][min(t, len(ep["action"]) - 1)]
            _, _, terminated, _, info = env.step(a)
            max_cov = max(max_cov, float(info["coverage"]))
            if terminated:
                success = True
                break
        out.append((success, max_cov))
    succ = np.array([s for s, _ in out]); mx = np.array([m for _, m in out])
    return {"n": len(out), "n_success": int(succ.sum()), "median_max_coverage": float(np.median(mx))}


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
               "k1_state_drift_px": k1_tracking(env, policy, ep),
               "k1_pusher_trace": k1_pusher_trace(env, policy, ep)}
        for k in [1, 16]:
            r = run_episode(env, policy, env_seed=0, k=k, max_steps=cfg["eval"]["max_steps"], start_obs=ep["obs"][0])
            row[f"mlp_k{k}"] = {key: r[key] for key in ["success", "max_coverage", "steps", "model_calls"]}
        per_episode.append(row)
        print(row, flush=True)
    demos = replay_all(env, episodes)
    rewards = reward_check(env, episodes)
    held = replay_hold(env, episodes, cfg["eval"]["max_steps"])
    env.close()

    summary = {name: {"successes": sum(r[name]["success"] for r in per_episode),
                      "mean_max_coverage": float(np.mean([r[name]["max_coverage"] for r in per_episode]))}
               for name in ["replay", "mlp_k1", "mlp_k16"]}
    old = (ROOT / "results/v2/bugcheck.json")
    import json
    final_loss = log[-1]["train_loss"] if log else json.loads(old.read_text())["final_train_loss"]
    write_json("results/v2/bugcheck.json", {"episodes": [e["index"] for e in eps], "train_steps": STEPS,
                                            "final_train_loss": final_loss, "summary": summary,
                                            "all_demos_replayed": demos, "reward_check": rewards,
                                            "replay_holding_last_action": held,
                                            "per_episode": per_episode, "meta": run_metadata(cfg)})
    print(summary)


if __name__ == "__main__":
    main()
