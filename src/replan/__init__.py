"""Shared helpers: load the config and describe the run (git commit, package versions)."""
import importlib.metadata
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["torch", "numpy", "pandas", "pyarrow", "scipy", "matplotlib", "pyyaml",
            "gymnasium", "gym-pusht", "pymunk", "shapely", "huggingface_hub", "pytest"]


def load_config(path="configs/default.yaml"):
    with open(ROOT / path) as f:
        return yaml.safe_load(f)


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except FileNotFoundError:
        return "unknown"


def run_metadata(config):
    """Recorded in every results file so each number can be traced to code and settings."""
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {"git_commit": git_commit(), "packages": versions, "config": config}


def write_json(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
