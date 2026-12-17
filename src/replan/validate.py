"""Data validator: checks the PushT keypoint dataset and writes a checksummed manifest.

Run:  python -m replan.validate
Writes results/data_report.json and data/MANIFEST.json (or verifies the manifest if it exists).
"""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from replan import ROOT, load_config, run_metadata, write_json

STATE, KEYPOINTS, ACTION = "observation.state", "observation.environment_state", "action"

# Tolerances, fixed before the fault tests were written.
TIMESTAMP_TOL = 1e-3    # seconds; float32 timestamps are not exact multiples of 0.1
RIGID_TOL = 0.5         # pixels; max change of any distance between two corners of the rigid T
KEYPOINT_SLACK = 50     # pixels; corners may poke a little past the 0..512 workspace, a missing offset cannot hide in 50 px
OUTLIER_IQR = 3.0       # episode length outlier: outside [Q1 - 3 IQR, Q3 + 3 IQR]
REPLAY_TOL = 1.0        # pixels; replaying recorded actions in the simulator should reproduce the recording


# ---------- loading ----------

def load_frames(data_dir):
    files = sorted((ROOT / data_dir / "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_episode_meta(data_dir):
    files = sorted((ROOT / data_dir / "meta" / "episodes").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=["episode_index", "length"]) for f in files],
                     ignore_index=True)


def stack(df, col):
    return np.stack(df[col].to_numpy()).astype(np.float64)


# ---------- the T's shape, taken from the simulator itself ----------

def template_distances():
    """28 pairwise corner distances of the T, read from gym-pusht, in pixels."""
    import gymnasium as gym
    import gym_pusht  # noqa: F401  (registers the environment)
    env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos")
    obs, _ = env.reset(seed=0)
    env.close()
    return pairwise(obs["environment_state"][None])[0]


def pairwise(kp):
    """kp: (N, 16) -> (N, 28) distances between every pair of the 8 corners."""
    pts = kp.reshape(-1, 8, 2)
    i, j = np.triu_indices(8, k=1)
    return np.linalg.norm(pts[:, i] - pts[:, j], axis=-1)


# ---------- checks: each returns a list of issues ----------

def issue(check, severity, detail):
    return {"check": check, "severity": severity, "detail": detail}


def check_counts(df, meta, cfg):
    out = []
    n_ep, n_fr = df.episode_index.nunique(), len(df)
    if n_ep != cfg["expected_episodes"]:
        out.append(issue("counts", "error", f"{n_ep} episodes, expected {cfg['expected_episodes']}"))
    if n_fr != cfg["expected_frames"]:
        out.append(issue("counts", "error", f"{n_fr} frames, expected {cfg['expected_frames']}"))
    lengths = df.groupby("episode_index").size()
    meta_len = meta.set_index("episode_index")["length"]
    bad = [int(e) for e in lengths.index if e not in meta_len or meta_len[e] != lengths[e]]
    if bad:
        out.append(issue("counts", "error", f"episodes whose frame count differs from metadata: {bad[:10]}"))
    return out


def check_frame_indices(df):
    bad = [int(e) for e, g in df.groupby("episode_index")
           if not np.array_equal(g.frame_index.to_numpy(), np.arange(len(g)))]
    return [issue("frame_index", "error", f"non-consecutive frame_index in episodes {bad[:10]}")] if bad else []


def check_timestamps(df, fps):
    bad = []
    for e, g in df.groupby("episode_index"):
        steps = np.diff(g.timestamp.to_numpy(np.float64))
        if len(steps) and np.max(np.abs(steps - 1.0 / fps)) > TIMESTAMP_TOL:
            bad.append(int(e))
    return [issue("timestamps", "error", f"timestamp step is not {1/fps:.3f} s in episodes {bad[:10]}")] if bad else []


def check_finite(df):
    out = []
    for col in [STATE, KEYPOINTS, ACTION]:
        n = int((~np.isfinite(stack(df, col))).sum())
        if n:
            out.append(issue("finite", "error", f"{n} NaN or infinite values in {col}"))
    return out


def check_ranges(df):
    out = []
    for col in [STATE, ACTION]:
        a = stack(df, col)
        if a.min() < 0 or a.max() > 512:
            out.append(issue("range", "error", f"{col} outside 0..512: min {a.min():.2f}, max {a.max():.2f}"))
    kp = stack(df, KEYPOINTS)
    lo, hi = float(np.nanmin(kp)), float(np.nanmax(kp))
    if lo < -KEYPOINT_SLACK or hi > 512 + KEYPOINT_SLACK:
        out.append(issue("range", "error", f"keypoints far outside 0..512 (min {lo:.2f}, max {hi:.2f}): "
                         "possible coordinate-frame error"))
    elif lo < 0 or hi > 512:
        n = int(((kp < 0) | (kp > 512)).any(axis=1).sum())
        out.append(issue("range", "warning", f"keypoints slightly outside 0..512 in {n} frames "
                         f"(min {lo:.2f}, max {hi:.2f})"))
    return out


def check_rigid(df, template):
    """The T is rigid, so every corner-to-corner distance must match the simulator's T in every frame.
    This catches scale (unit) errors and corner-order mismatches."""
    dev = np.abs(pairwise(stack(df, KEYPOINTS)) - template).max(axis=1)
    dev = np.nan_to_num(dev, nan=0.0)  # NaNs are reported by check_finite
    bad = df.episode_index.to_numpy()[dev > RIGID_TOL]
    if len(bad):
        return [issue("rigid_shape", "error", f"{len(bad)} frames where the T's shape differs from the simulator's "
                      f"by up to {dev.max():.2f} px; episodes {sorted(set(bad.tolist()))[:10]}")]
    return []


def check_duplicates(df):
    hashes = {}
    for e, g in df.groupby("episode_index"):
        data = np.concatenate([stack(g, STATE), stack(g, KEYPOINTS), stack(g, ACTION)], axis=1)
        hashes.setdefault(hashlib.sha256(data.round(3).tobytes()).hexdigest(), []).append(int(e))
    dups = [v for v in hashes.values() if len(v) > 1]
    return [issue("duplicates", "error", f"identical episodes: {dups}")] if dups else []


def check_length_outliers(df):
    lengths = df.groupby("episode_index").size()
    q1, q3 = np.percentile(lengths, [25, 75])
    lo, hi = q1 - OUTLIER_IQR * (q3 - q1), q3 + OUTLIER_IQR * (q3 - q1)
    out = lengths[(lengths < lo) | (lengths > hi)]
    if len(out):
        return [issue("length_outliers", "warning",
                      f"episode lengths outside [{lo:.0f}, {hi:.0f}]: {dict(out.astype(int))}")]
    return []


def block_pose_from_keypoints(kp16):
    """In gym-pusht the block's origin is the midpoint of corners 0 and 1 (local (-60, 0) and (60, 0)),
    and corner 0 -> corner 1 points along the block's angle."""
    p = kp16.reshape(8, 2)
    d = p[1] - p[0]
    return (p[0] + p[1]) / 2, np.arctan2(d[1], d[0])


def set_recorded_state(env, obs18, seed=0):
    """Put the simulator exactly in a recorded state (pusher x, y + 16 keypoints). Returns the observation.
    This is v1's replay code, moved into a function so the v2 bug check can reuse it unchanged."""
    sim = env.unwrapped
    env.reset(seed=seed)
    pos, angle = block_pose_from_keypoints(np.asarray(obs18[2:], dtype=np.float64))
    sim.block.angle = angle          # angle before position, so the position is not shifted
    sim.block.position = pos.tolist()
    sim.agent.position = np.asarray(obs18[:2], dtype=np.float64).tolist()
    sim.space.step(sim.dt)
    return sim.get_obs()


def replay_errors(df):
    """Put the simulator in each episode's first recorded state, apply the recorded actions, and return
    the largest gap (px) between simulated and recorded observations per episode. A small gap shows the
    dataset's frame, units, keypoint order and action timing all match the simulator."""
    from replan.rollout import flat_obs, make_env
    env = make_env()
    sim = env.unwrapped
    errors = {}
    for e, g in df.groupby("episode_index"):
        obs = np.concatenate([stack(g, STATE), stack(g, KEYPOINTS)], axis=1)
        act = stack(g, ACTION)
        if not np.isfinite(obs[0]).all():
            continue                     # reported by check_finite
        set_recorded_state(env, obs[0])
        err = np.abs(flat_obs(sim.get_obs()) - obs[0]).max()
        for t in range(len(obs) - 1):
            if not np.isfinite(act[t]).all():
                break
            o, *_ = env.step(act[t])
            err = max(err, np.abs(flat_obs(o) - obs[t + 1]).max())
        errors[int(e)] = float(err)
    env.close()
    return errors


def check_replay(errors):
    bad = {e: round(v, 2) for e, v in errors.items() if v > REPLAY_TOL}
    if bad:
        return [issue("replay", "warning", f"{len(bad)} episodes where replaying the actions drifts more than "
                      f"{REPLAY_TOL} px from the recording: {dict(list(bad.items())[:10])}")]
    return []


def run_checks(df, meta, cfg, template):
    issues = (check_counts(df, meta, cfg) + check_frame_indices(df) + check_timestamps(df, cfg["fps"])
              + check_finite(df) + check_ranges(df) + check_rigid(df, template)
              + check_duplicates(df) + check_length_outliers(df))
    lengths = df.groupby("episode_index").size()
    summary = {
        "episodes": int(df.episode_index.nunique()), "frames": len(df),
        "episode_length": {"min": int(lengths.min()), "median": float(lengths.median()), "max": int(lengths.max())},
        "ranges": {col: [float(np.nanmin(stack(df, col))), float(np.nanmax(stack(df, col)))]
                   for col in [STATE, KEYPOINTS, ACTION]},
        "max_rigid_deviation_px": float(np.nanmax(np.abs(pairwise(stack(df, KEYPOINTS)) - template))),
    }
    return {"passed": not any(i["severity"] == "error" for i in issues), "issues": issues, "summary": summary}


# ---------- manifest ----------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(cfg):
    base = ROOT / cfg["dir"]
    files = sorted(p for p in base.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return {"repo_id": cfg["repo_id"], "revision": cfg["revision"],
            "files": {str(p.relative_to(base)): sha256(p) for p in files}}


def check_manifest(cfg):
    """Write data/MANIFEST.json the first time; afterwards verify the files still match it."""
    path = ROOT / "data" / "MANIFEST.json"
    current = build_manifest(cfg)
    if not path.exists():
        write_json("data/MANIFEST.json", current)
        return []
    import json
    saved = json.loads(path.read_text())
    if saved != current:
        return [issue("manifest", "error", "dataset files or revision differ from data/MANIFEST.json")]
    return []


def download(cfg):
    from huggingface_hub import snapshot_download
    snapshot_download(cfg["repo_id"], repo_type="dataset", revision=cfg["revision"], local_dir=ROOT / cfg["dir"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download the dataset at the pinned revision first")
    args = ap.parse_args()
    config = load_config()
    cfg = config["data"]
    if args.download:
        download(cfg)
    report = run_checks(load_frames(cfg["dir"]), load_episode_meta(cfg["dir"]), cfg, template_distances())
    errors = replay_errors(load_frames(cfg["dir"]))     # slower (about 10 s), so run here, not in the unit tests
    report["issues"] += check_replay(errors)
    report["summary"]["replay_max_error_px"] = {"max": max(errors.values()),
                                                "median": float(np.median(list(errors.values())))}
    manifest_issues = check_manifest(cfg)
    report["issues"] += manifest_issues
    report["passed"] = report["passed"] and not manifest_issues
    report["meta"] = run_metadata(config)
    write_json("results/data_report.json", report)
    for i in report["issues"]:
        print(f"[{i['severity']}] {i['check']}: {i['detail']}")
    print("PASSED" if report["passed"] else "FAILED")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
