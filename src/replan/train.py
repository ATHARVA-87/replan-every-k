"""Train the chunk policy with a masked regression loss.

  python -m replan.train                 # training seeds from the config, saved to results/checkpoints/seed{s}.pt
  python -m replan.train --overfit 5     # sanity check: fit 5 episodes, the loss should approach zero
"""
import argparse
import math
import time

import torch

from replan import ROOT, load_config, run_metadata, write_json
from replan.data import Normalizer, get_split, load_episodes, make_samples, select
from replan.policy import MLP, save_checkpoint


def masked_mse(pred, target, mask):
    """Mean squared error over real actions only. mask is (B, 16): 0 marks the repeated last action
    added past the end of an episode, which the policy should not be trained to predict."""
    err = ((pred - target) ** 2).sum(dim=-1)            # (B, 16), summed over x and y
    return (err * mask).sum() / (2 * mask.sum())


def to_tensors(episodes, norm, pcfg, device):
    X, Y, M = make_samples(episodes, pcfg["n_obs"], pcfg["horizon"])
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    return f(norm.obs(X)), f(norm.action(Y)), f(M)


def train(cfg, seed, train_eps, val_eps, steps, device, log_every=500):
    pcfg, tcfg = cfg["policy"], cfg["train"]
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    norm = Normalizer.fit(train_eps)
    X, Y, M = to_tensors(train_eps, norm, pcfg, device)
    model = MLP(18 * pcfg["n_obs"], pcfg["hidden"], pcfg["layers"], pcfg["horizon"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))

    log = []
    for step in range(steps):
        idx = torch.randint(len(X), (tcfg["batch_size"],), device=device, generator=gen)
        loss = masked_mse(model(X[idx]), Y[idx], M[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            entry = {"step": step, "train_loss": loss.item()}
            if val_eps:
                entry["val_loss"] = evaluate_loss(model, val_eps, norm, pcfg, device)
            log.append(entry)
            print(entry, flush=True)
    return model.cpu(), norm, log


@torch.no_grad()
def evaluate_loss(model, episodes, norm, pcfg, device):
    model.eval()
    X, Y, M = to_tensors(episodes, norm, pcfg, device)
    loss = masked_mse(model(X), Y, M).item()
    model.train()
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many episodes only (sanity check)")
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    episodes = load_episodes(cfg["data"])
    split = get_split(cfg["data"], [e["index"] for e in episodes])
    train_eps, val_eps = select(episodes, split["train"]), select(episodes, split["val"])
    steps = args.steps or cfg["train"]["steps"]

    if args.overfit:
        eps = train_eps[:args.overfit]
        _, _, log = train(cfg, 0, eps, [], steps, device)
        write_json("results/overfit.json", {"episodes": [e["index"] for e in eps], "steps": steps,
                                            "device": device, "log": log, "meta": run_metadata(cfg)})
        return

    for seed in args.seeds if args.seeds is not None else cfg["train"]["seeds"]:
        t0 = time.time()
        model, norm, log = train(cfg, seed, train_eps, val_eps, steps, device)
        save_checkpoint(ROOT / cfg["train"]["out_dir"] / f"seed{seed}.pt", model, norm, cfg["policy"])
        write_json(f"results/train/seed{seed}.json", {
            "seed": seed, "steps": steps, "device": device, "minutes": (time.time() - t0) / 60,
            "parameters": sum(p.numel() for p in model.parameters()),
            "n_train_episodes": len(train_eps), "n_val_episodes": len(val_eps),
            "log": log, "meta": run_metadata(cfg)})


if __name__ == "__main__":
    main()
