# Walkthrough

For interview preparation. It assumes no robotics background and no memory of writing the code.

---

## 1. The project in plain words

A simulated round "pusher" (think of a fingertip) has to push a T-shaped block onto a T-shaped target drawn on the floor. Humans did this 206 times; we have recordings of those attempts. We train a small neural network to copy what the humans did. Given what it sees now, the network outputs the next **16** places the pusher should move to.

The question is how many of those 16 moves to actually carry out before asking the network again. Asking after every move (k = 1) reacts quickly to surprises but costs 16 times as many network calls as k = 16, and can make the motion jittery. Asking rarely (k = 16) is cheap and smooth but "blind" between calls. We also ask whether the answer changes when the robot's view of the block is noisy.

```
 data (206 human demos)
   │
   ▼
 validate ── counts, timing, ranges, rigid shape, replay in simulator ──► results/data_report.json
   │                                                                     data/MANIFEST.json (SHA-256)
   ▼
 train ── MLP: last 2 observations → next 16 pusher targets, 3 seeds ──► results/checkpoints/seed{0,1,2}.pt
   │
   ▼
 evaluate ── 300 fixed starts × k ∈ {1,2,4,8,16} × noise ∈ {0,5,10} px ──► results/experiment/*.csv
   │
   ▼
 decide ── best k; largest k within 5 points; bootstrap interval ──► results/decision.json
   │
   ▼
 final test ── 500 untouched starts, once, after tagging v1.0 ──► results/final/*.csv
```

---

## 2. Terms

- **Behaviour cloning (BC):** supervised learning on demonstrations. The input is what the demonstrator saw and the label is what they did. There is no reward and no trial and error.
- **Action chunk:** instead of one action, the policy predicts a short sequence, here 16 future pusher targets (1.6 s at 10 Hz).
- **Re-planning:** calling the policy again to get a fresh chunk. "Re-plan every k steps" means executing the first k actions of each chunk, then calling again.
- **Compounding error:** a copied policy makes small mistakes. Each mistake puts it in a situation slightly unlike the demos, where it makes bigger mistakes, and so on. Re-planning often reacts to errors sooner, but a fresh prediction at every step can also switch between different "plans" and jitter.
- **Coverage:** the fraction of the target T's area covered by the block (0 to 1). Success means coverage above 0.95 at any step. Note that gym-pusht's `reward` is coverage / 0.95 clipped to 1, not coverage itself.
- **Confidence interval (95%):** a range that would contain the true value in about 95% of repeated experiments. Here it shows how much the success rate could move if we had drawn different starting positions.
- **Paired comparison:** every k is run from exactly the same 300 starting positions with the same noise draws. To compare k = 4 with k = 8 we look at the per-start difference, which cancels out "this start is just hard".
- **Bootstrap:** estimate uncertainty by resampling the data with replacement many times (10,000 here) and looking at the spread of the recomputed statistic. We resample **starting positions**, keeping all 3 training seeds of a start together, because the three episodes from one start are not independent.

---

## 3. Code tour

All code is in `src/replan/`, with settings in `configs/default.yaml`.

### `__init__.py`: config and run metadata
`run_metadata(config)` records the git commit (with `-dirty` if `src/` or `configs/` had uncommitted changes), the package versions and the full config. Every results file carries it, so any number can be traced to the exact code.

### `validate.py`: the data validator
- `run_checks` runs these checks: episode and frame counts against metadata, consecutive frame indices, 0.1 s timestamp steps, NaN and infinity, value ranges, duplicate episodes, and episode-length outliers.
- `check_rigid`: the T is rigid, so all 28 corner-to-corner distances must equal those of the simulator's own T in every frame (tolerance 0.5 px). This catches a unit error, for example metres instead of pixels: a whole dataset in metres would still be "constant across frames", which is why we compare to the simulator rather than frame to frame.
- `check_ranges`: corners stored without the block's position end up near 0 and negative. Anything more than 50 px outside the 0–512 workspace is an error.
- `replay_errors`: put the simulator in each episode's first recorded state and apply the recorded actions. If the simulated observations match the recording, then frame, units, corner order and action timing all agree. They do, within 1 px, for 205 of 206 episodes.
- `check_manifest`: writes SHA-256 hashes of every dataset file on the first run, then verifies them on later runs.

### `data.py`: from episodes to training samples
`make_samples` is where an off-by-one error would hide:
```python
hist = [obs[max(t - i, 0)] for i in reversed(range(n_obs))]   # (o_{t-1}, o_t); at t = 0, (o_0, o_0)
idx = np.arange(t, t + horizon)                                # actions t .. t+15
Y.append(act[np.minimum(idx, T - 1)])                          # past the end: repeat the last action
M.append((idx < T).astype(np.float64))                         # ...and mark those steps as padding
```
Action t is the command issued right after observation t. The replay check proves this: applying action t to state t reproduces observation t+1.

`Normalizer` scales every input and output dimension to [-1, 1] using min and max from **training episodes only**, so validation data does not leak into training. `get_split` splits by **episode** (186 train / 20 validation) and saves the split to `data/split.json`. Splitting by frame would put nearly identical neighbouring frames in both sets.

### `policy.py`: the network
`MLP`: 36 inputs → 512 → 512 → 512 (GELU) → 32 outputs, reshaped to 16 × 2. That is 560,672 parameters. `Policy.__call__` scales the input, runs the network, unscales the output and clips it to 0–512, because actions are absolute positions in the workspace. `nearest_neighbour_policy` is the baseline: find the most similar training input and copy the 16 actions that followed it.

### `train.py`: the masked loss (most important)
```python
def masked_mse(pred, target, mask):
    err = ((pred - target) ** 2).sum(dim=-1)            # (B, 16): squared error per future step
    return (err * mask).sum() / (2 * mask.sum())
```
Near the end of an episode there are fewer than 16 real future actions. We pad by repeating the last action, so every sample has the same shape, but the padding is not real behaviour. Multiplying by the mask zeroes the error on padded steps, and dividing by `mask.sum()` averages over real steps only. Without the mask, the network would learn "stop moving near the end", and short episodes would carry less weight. `tests/test_data.py::test_masked_loss_ignores_padding` checks this: a prediction that is wrong only on padded steps gets loss exactly 0.

The rest is standard: AdamW, learning rate 1e-3 with cosine decay to 0, batch 256, 20,000 steps, seeds 0/1/2, final checkpoint kept.

### `rollout.py`: execute k, then re-plan (most important)
```python
for t in range(max_steps):
    seen = add_noise(flat_obs(obs), env_seed, t, noise_std)   # what the policy sees (maybe noisy)
    if prev_seen is None:
        prev_seen = seen                                      # first step: repeat the first observation
    if plan is None or used >= k:                             # no plan, or k actions used up
        plan, used = np.asarray(policy(prev_seen, seen)), 0   # → re-plan
        calls += 1
    action = plan[used]                                       # plan[0] right after the call
    used += 1
    prev_seen = seen
    obs, _, terminated, truncated, info = env.step(action)    # the simulator never sees the noise
    max_cov = max(max_cov, float(info["coverage"]))
    if terminated: success = True; break                      # coverage > 0.95
```
- With k = 1 the policy is called on every step: 300 calls in a 300-step episode. With k = 16: ⌈300/16⌉ = 19. Both are tested.
- `tests/test_evaluator.py::test_chunk_timing` gives each plan entry a code number and checks that step t executes entry `t mod k` of plan `t // k`.
- **Noise** (`add_noise`): one random (dx, dy) shifts all 8 corners together, so the T keeps its shape. The pusher position stays clean. The random generator is seeded by (start, step), so every k sees exactly the same noise at the same step: this is the pairing. The same standard-normal draw is scaled by 5 or 10, so the noise levels are paired too.
- `GOAL_RESET_XY`: gym-pusht sets the block's angle after its position, so asking for the goal pose (256, 256, π/4) lands somewhere else, with coverage 0.30. The tests use the corrected position (224.18, 242.82).

### `evaluate.py`: running settings
`evaluate` runs one setting over a list of starts and refuses seeds 10000–10499 unless `final=True`. `run_grid` runs settings in parallel worker processes. Each setting is written to its own CSV (via a temporary file, then a rename), and finished settings are skipped on restart, so a crash loses nothing. The subcommands are `baselines`, `tuning`, `experiment` and `final`.

### `stats.py`: intervals and the decision
- `matrix` builds a (300 starts × 3 seeds) table per setting.
- `resample_index` draws the same 10,000 resamples of starts for every setting.
- `bootstrap_ci` gives the 2.5th and 97.5th percentiles.
- `decide`: best k = highest mean success; chosen k = the largest k within 5 points of it. The difference best − chosen is computed **per start** (paired) and bootstrapped. The choice counts as established only if the whole interval stays within 5 points.
- `choose_metric` switches to max coverage only if every success rate is below 10%. That did not happen.

### `report.py`: write-up assets
Builds the figure, the README tables (between `<!-- name -->` markers) and the example GIF, all from `results/`.

---

## 4. "The test showed X, so Y was changed" (real events)

1. **The repeatability test failed:** the same evaluation run twice gave a max coverage differing in the 17th digit. I traced it: physics, actions and steps were bit-identical; only the coverage from gym-pusht's polygon intersection (shapely/GEOS) varied by 1 ULP. Making the test pass needed a tolerance, so I stopped and asked the project owner. Their decision: round logged coverage to 10 decimals, while the test still demands identical rows.
2. **The trained MLP lost to nearest neighbour** (best 11.4% against 29.7%), so I suspected a timing or frame bug and added the replay check. Replay matched the recording within 1 px in 205 of 206 episodes, so there was no bug. Writing it showed that my assumption about the block's origin was wrong (it is the midpoint of corners 0 and 1, not 2 and 3), so I corrected the "missing offset" fault test.
3. **Validation loss was lowest near step 5,000** and rose afterwards, so tuning attempt 1 trained for 5,000 steps. Rollout success dropped from 6.3% to 0.9% (averaged over k). Reverted. Lesson: held-out demo loss did not predict closed-loop success here.
4. **Training 3× longer** (attempt 2, 60,000 steps) gave 5.6%: no gain. Tuning stopped at 2 of 3 allowed attempts and the original models were restored.
5. **The 5-episode overfit check** had not clearly reached zero after a first short run, so I ran it to 15,000 steps: 0.189 → 2.2e-4, about 0.1% of the starting loss and still falling, with no repeated inputs that could make the targets ambiguous. Accepted (`results/overfit.json`).
6. **pyarrow 26 refused to import** because it needs NumPy 2. Upgrading NumPy would have changed a shared environment, so I pinned pyarrow 21 instead.
7. **The README tables came out empty** on the first `make report` because the marker pattern needed content between the markers. Fixed, and running it twice now gives the same file.

---

## 5. A 3-minute script

> "Robot policies trained by imitation often predict a chunk of future actions, here 16. A practical question is how many of those to execute before asking the model again. I built a small, fully reproducible study to measure that on PushT, a 2D simulated pushing task.
>
> First, data. I pinned the dataset to an exact commit and wrote a validator. Besides counts, timing and ranges, it checks that the T's corner distances match the simulator in every frame, and it replays the recorded actions in the simulator: 205 of 206 episodes reproduce the recording within a pixel. I planted five kinds of fault in copies of the data, such as a deleted frame, a wrong timestamp rate and a unit error, and the validator catches each one.
>
> Second, the policy: a 0.56M-parameter MLP trained by behaviour cloning with a masked loss, so padding at episode ends isn't learned. Three training seeds.
>
> Third, evaluation rules fixed before seeing results: 300 development starts, a separate 500-start test set used exactly once, every k run from the same starts with the same noise, and bootstrap intervals over starts rather than episodes.
>
> Result: with clean sensing, executing 8 of 16 actions was best, at 11.4% success against 1.0% for re-planning every step, and with 87% fewer model calls. The untouched test set gave 10.9% against 0.9%. With noisy block positions the best k dropped to 4, but success fell to 6% or less.
>
> The honest caveat is that this policy is weak: a nearest-neighbour baseline beat it. So the contribution is the measurement setup and the direction of the effect, not a strong policy."

---

## 6. Numbers to quote

| Number | Meaning | File |
|---|---|---|
| 206 episodes, 25,650 frames | dataset size, as expected | `results/data_report.json` |
| 205 of 206 within 1 px | replay matches the recording (episode 50 drifts 15.27 px) | `results/data_report.json` |
| 4.1e-05 px | largest deviation of the T's shape from the simulator's | `results/data_report.json` |
| 560,672 | policy parameters | `results/train/seed0.json` |
| 0.189 → 2.2e-4 | overfit check loss on 5 episodes | `results/overfit.json` |
| 11.4% (k = 8), 1.0% (k = 1) | clean dev success | `results/summary.csv`, `results/decision.json` |
| 87.3% | fewer model calls, k = 8 against k = 1 | `results/decision.json` |
| 10.9% [9.3%, 12.6%] and 0.9% | final test, k = 8 and k = 1, 500 starts | `results/final/*.csv` (README table) |
| 6.4% (k = 4) | best success at 5 px noise | `results/summary.csv` |
| 1.6% (k = 4) | best success at 10 px noise | `results/summary.csv` |
| 0.607 (k = 8) | best mean max coverage at 5 px noise | `results/summary.csv` |
| 17.0% / 29.7% | nearest neighbour at k = 1 / k = 16 | `results/baselines/*.csv` |
| 0% / 0% | hold still / random success (max coverage 0.077 / 0.099) | `results/baselines/*.csv` |
| 6.3%, 0.9%, 5.6% | tuning attempts 0, 1, 2 (mean over k) | `results/tuning/*`, `docs/DECISIONS.md` |
| 263 s | wall time for the 45 evaluations | `results/timings.json` |

---

## 7. Weaknesses to raise yourself

1. **The policy is weak.** 11.4% at best, and nearest neighbour beats it. A plain regression MLP averages between different ways humans pushed (multimodal demos), which gives in-between, hesitant actions. The k effect is measured on a weak policy and may differ for a strong one.
2. **Floor effect with noise.** At 5 and 10 px noise, success is at most 6.4%, so the fixed 5-point margin admits almost every k. The 10 px "established" choice of k = 16 only means that every k is near zero.
3. **The policy never saw noise in training.** The noise experiment measures robustness to an unseen perturbation, not to noise the policy was trained for.
4. **Simple noise model:** one Gaussian shift per step, independent across steps. Real sensing errors are correlated in time, include rotation, and arrive with latency.
5. **Dev starts were used for both tuning and the decision.** The one-time final test mitigates this, and agreed (10.9% against 11.4%).
6. **3 training seeds** is enough to see seed variation, not to measure it well.
7. **Max coverage** is the maximum after each step; the start's own coverage is not counted, because gym-pusht reports none at reset.
8. **GPU training is not guaranteed bit-identical**, so the exact checkpoints are committed.
9. **One task, simulation only, object positions not images.**

---

## 8. Likely interview questions

1. **Why does k = 1 do so badly here?** With re-planning at every step, each new chunk can be a different average of demonstrations, so the commanded target jumps around and the pusher dithers. Executing several actions of one chunk commits to one plan. The data shows max coverage rising from 0.254 (k = 1) to 0.582 (k = 8).
2. **Why does k = 16 drop again?** It runs 1.6 s without looking. Errors build up with no correction, so it is too slow to react.
3. **Why does noise push the best k down?** A noisy reading corrupts a whole chunk. With smaller k, a bad chunk is replaced sooner. That's a plausible reading, but with success this low it is a direction, not a firm result.
4. **Why bootstrap over starts and not episodes?** The three seeds' episodes from one start share its difficulty, so they are correlated. Treating 900 episodes as independent would make the intervals too narrow.
5. **What makes the comparison paired?** The same 300 starts and the same noise at each step for every k, so differences between k aren't confounded with start difficulty.
6. **Why mask the loss?** Padding past the episode end is invented data. The mask stops the model learning to "freeze" near the end and weights all real steps equally.
7. **Why split by episode?** Neighbouring frames are nearly identical. A frame split leaks near-copies into validation and overstates generalisation.
8. **How do you know the data matches the simulator?** Replay: start the simulator from the recorded state and apply recorded actions. The observations match within 1 px in 205 of 206 episodes, which confirms frame, units, corner order and action timing.
9. **Why didn't you use validation loss to choose training length?** I tried: stopping at its minimum dropped success from 6.3% to 0.9%. Imitation loss on held-out demos doesn't measure closed-loop behaviour.
10. **What's the decision rule and why fix it in advance?** Best k by mean success, then the largest k within 5 points, with a bootstrap interval of the gap. Fixing it before seeing results prevents choosing a rule that favours a preferred answer.
11. **How did you protect the test set?** The evaluator refuses seeds 10000+ without `--final`, a test checks this, and the code was tagged `v1.0` before the single run.
12. **Why is nearest neighbour better than your network?** It copies one real demonstration's chunk, which is consistent and committed. The MLP averages several, which blurs decisions at multimodal points. This is the motivation for generative policies such as diffusion, which were outside this project's scope.
13. **Which result would you trust least?** Everything with noise, because of the floor effect, and the exploratory split by start distance.
14. **How is this reproducible?** Pinned dataset commit and SHA-256 manifest, pinned package versions, fixed seeds, committed checkpoints, run metadata (commit and versions) in every results file, and three `make` commands.
15. **What would you do next?** Train with noise augmentation; use a margin relative to the best success, or more starts; add a stronger policy class to test whether the best k holds; model temporally correlated noise and latency.
