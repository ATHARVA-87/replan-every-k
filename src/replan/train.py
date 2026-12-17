"""Train the chunk policy: the MLP with a masked regression loss (v1) or the flow-matching policy (v2).

  python -m replan.train                 # MLP, training seeds from the config -> results/checkpoints/seed{s}.pt
  python -m replan.train --overfit 5     # sanity check: fit 5 episodes, the loss should approach zero
  python -m replan.train --kind flow     # v2 flow policy -> results/v2/checkpoints/flow_seed{s}.pt
"""
import argparse
import math
import time

import numpy as np
import torch

from replan import ROOT, load_config, run_metadata, write_json
from replan.data import Normalizer, get_split, load_episodes, make_samples, select
from replan.policy import MLP, FlowMLP, save_checkpoint


def masked_mse(pred, target, mask):
    """Mean squared error over real actions only. mask is (B, 16): 0 marks the repeated last action
    added past the end of an episode, which the policy should not be trained to predict."""
    err = ((pred - target) ** 2).sum(dim=-1)            # (B, 16), summed over x and y
    return (err * mask).sum() / (2 * mask.sum())


def to_tensors(episodes, norm, pcfg, device):
    X, Y, M = make_samples(episodes, pcfg["n_obs"], pcfg["horizon"])
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    return f(norm.obs(X)), f(norm.action(Y)), f(M)


def flow_loss(model, obs, a, mask, gen):
    """Flow matching. Noise z and expert chunk a (both scaled), t uniform in [0, 1],
    x = (1 - t) z + t a lies on the straight line from z to a; the network predicts the velocity a - z.
    The same end-of-episode mask as the MLP keeps padded steps out of the loss."""
    z = torch.randn(a.shape, device=a.device, generator=gen)
    t = torch.rand((a.shape[0], 1), device=a.device, generator=gen)
    x = (1 - t[:, :, None]) * z + t[:, :, None] * a
    return masked_mse(model(obs, x, t), a - z, mask)


def make_model(kind, pcfg):
    cls = MLP if kind == "mlp" else FlowMLP
    return cls(18 * pcfg["n_obs"], pcfg["hidden"], pcfg["layers"], pcfg["horizon"])


def batch_loss(kind, model, X, Y, M, gen):
    if kind == "mlp":
        return masked_mse(model(X), Y, M)
    return flow_loss(model, X, Y, M, gen)


def train(cfg, seed, train_eps, val_eps, steps, device, log_every=500, kind="mlp", tcfg=None):
    pcfg, tcfg = cfg["policy"], tcfg or cfg["train"]
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    norm = Normalizer.fit(train_eps)
    X, Y, M = to_tensors(train_eps, norm, pcfg, device)
    model = make_model(kind, pcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))

    log = []
    for step in range(steps):
        idx = torch.randint(len(X), (tcfg["batch_size"],), device=device, generator=gen)
        loss = batch_loss(kind, model, X[idx], Y[idx], M[idx], gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            entry = {"step": step, "train_loss": loss.item()}
            if val_eps:
                entry["val_loss"] = evaluate_loss(model, val_eps, norm, pcfg, device, kind)
            log.append(entry)
            print(entry, flush=True)
    return model.cpu(), norm, log


@torch.no_grad()
def evaluate_loss(model, episodes, norm, pcfg, device, kind="mlp"):
    model.eval()
    X, Y, M = to_tensors(episodes, norm, pcfg, device)
    gen = torch.Generator(device=device).manual_seed(0)       # same noise every time for the flow loss
    loss = batch_loss(kind, model, X, Y, M, gen).item()
    model.train()
    return loss


def flow_sample_error(model, norm, cfg, episodes):
    """Offline check for the flow policy: pixel error of sampled chunks against the recorded actions."""
    from replan.policy import FlowPolicy
    model = model.cpu()
    errs = []
    for ep in episodes:
        X, Y, M = make_samples([ep], cfg["policy"]["n_obs"], cfg["policy"]["horizon"])
        pol = FlowPolicy(model, norm, 0, ep["index"], cfg["flow"]["euler_steps"])
        n = X.shape[1] // 2
        pred = np.stack([pol(x[:n], x[n:], t) for t, x in enumerate(X)])
        d = np.linalg.norm(pred - Y, axis=-1)
        errs.append(float((d * M).sum() / M.sum()))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many episodes only (sanity check)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--kind", choices=["mlp", "flow"], default="mlp")
    ap.add_argument("--variant", choices=["mlp150k"], help="v2.1: MLP trained with flow's v2 schedule")
    args = ap.parse_args()
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    episodes = load_episodes(cfg["data"])
    split = get_split(cfg["data"], [e["index"] for e in episodes])
    train_eps, val_eps = select(episodes, split["train"]), select(episodes, split["val"])
    flow = args.kind == "flow"
    tcfg = cfg["flow"]["train"] if flow else cfg["train"]
    if args.variant:
        tcfg = cfg[args.variant]["train"]
    steps = args.steps or tcfg["steps"]

    if args.overfit:
        eps = train_eps[:args.overfit]
        model, norm, log = train(cfg, 0, eps, [], steps, device, kind=args.kind, tcfg=tcfg)
        out = {"episodes": [e["index"] for e in eps], "steps": steps, "device": device, "log": log}
        if flow:
            out["sampled_chunk_error_px_per_episode"] = flow_sample_error(model, norm, cfg, eps)
        write_json("results/v2/flow_overfit.json" if flow else "results/overfit.json", {**out, "meta": run_metadata(cfg)})
        return

    out_dir = cfg["flow"]["out_dir"] if flow else cfg["train"]["out_dir"]
    if args.variant:
        out_dir = cfg[args.variant]["out_dir"]
    for seed in args.seeds if args.seeds is not None else cfg["train"]["seeds"]:
        t0 = time.time()
        model, norm, log = train(cfg, seed, train_eps, val_eps, steps, device, kind=args.kind, tcfg=tcfg)
        name = f"flow_seed{seed}" if flow else (f"{args.variant}_seed{seed}" if args.variant else f"seed{seed}")
        save_checkpoint(ROOT / out_dir / f"{name}.pt", model, norm, cfg["policy"])
        log_path = (f"results/v2/train/{name}.json" if flow else
                    f"results/v21/train/{name}.json" if args.variant else f"results/train/{name}.json")
        write_json(log_path, {
            "seed": seed, "steps": steps, "device": device, "minutes": (time.time() - t0) / 60,
            "parameters": sum(p.numel() for p in model.parameters()),
            "n_train_episodes": len(train_eps), "n_val_episodes": len(val_eps), "train_cfg": tcfg,
            "log": log, "meta": run_metadata(cfg)})


if __name__ == "__main__":
    main()
