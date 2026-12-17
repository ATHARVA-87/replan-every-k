# Decisions

One line per decision: chosen / rejected / why. **Who** = user (the project owner) or Claude.

## Prediction (recorded before any experiment)

no prediction recorded

## Setup

- **Repo name** (user): `replan-every-k`; rejected `replan-study`, `action-chunk-horizon`, `pusht-replanning`; states the question and the answer's form.
- **Repo visibility** (Claude): private until the user decides to publish; publishing needs the user's approval.
- **Environment** (user): reuse conda env `torch` (Python 3.11.13, torch 2.6.0+cu124, CUDA works); rejected a new `replan` env; the dry run showed only new packages would be added.
- **pyarrow version** (Claude): 21.0.0; rejected 26.0.1 (installed first, but needs NumPy >= 2) and upgrading NumPy (would change an existing package in a shared env); 21.0.0 is the newest that imports with NumPy 1.26.4.
- **Lock file** (Claude): `requirements.lock.txt` pins the project's packages only; rejected a full `pip freeze` of the shared env (251 packages, most unrelated).
- **Dataset revision** (Claude): `lerobot/pusht_keypoints` at commit `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b` (LeRobot format v3.0: one data parquet, episode metadata in `meta/episodes/`).
- **Coordinate-frame STOP check** (Claude): not triggered; keypoints span 14.9 to 519.3 px, not the -134.9 pattern.
- **Running code** (Claude): `PYTHONPATH=src` via the Makefile and `pytest.ini`; rejected `pip install -e .` to avoid adding anything else to the shared env.
