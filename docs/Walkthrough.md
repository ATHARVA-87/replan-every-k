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

1. **The policy is weak.** 11.4% at best, and nearest neighbour beats it. A common explanation is that a regression MLP averages between different ways humans pushed. v2 did not test this directly, and found the MLP also fails at k = 1 on 5 memorised demos, through closed-loop feedback (see Part 2). The k effect is measured on a weak policy and may differ for a strong one.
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

1. **Why does k = 1 do so badly here?** v2's bug check gives the best evidence. Even an MLP that memorised 5 demos drifts at k = 1: a small error in the pusher's position produces a slightly wrong target, which moves the pusher further off, and so on. Executing several actions of one chunk follows the plan without reacting to its own small errors. Max coverage rises from 0.254 (k = 1) to 0.582 (k = 8).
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
12. **Why is nearest neighbour better than your network?** It copies one real demonstration's chunk, so its actions are always ones a human actually took. Why the MLP does worse is not established. Averaging between modes is the usual explanation, but it was not isolated here, and closed-loop feedback alone already hurts the MLP (Part 2). v2 also shows a weakness of nearest neighbour: being deterministic, it often gets stuck.
13. **Which result would you trust least?** Everything with noise, because of the floor effect, and the exploratory split by start distance.
14. **How is this reproducible?** Pinned dataset commit and SHA-256 manifest, pinned package versions, fixed seeds, committed checkpoints, run metadata (commit and versions) in every results file, and three `make` commands.
15. **What would you do next?** Train with noise augmentation; use a margin relative to the best success, or more starts; add a stronger policy class to test whether the best k holds; model temporally correlated noise and latency.

---
---

# Part 2: version 2 (branch `v2`, tag `v2.0`)

## 1. What changed, in plain words

v1 left two loose ends: the policy was weak, and its success numbers were hard to interpret. v2 did four things:

1. **Bug check.** Before trusting any number, train an MLP to memorise 5 demos, start the simulator in exactly those demos' first states, and see whether it can repeat them. It reproduces them on the recorded inputs, but drifts in closed loop. While checking this I found that the **human demos themselves rarely reach "success"**.
2. **A second policy type, flow matching**, which learns to turn random noise into an action chunk instead of predicting one chunk directly.
3. **Stricter decision rules**, written down before running: no success-based decision unless some k reaches 30% success, and a separate, labelled-secondary rule on coverage.
4. **A new held-out test** (starts 20000–20499), again used once.

```
 v1 data + validator ──► bug check (memorise 5 demos, replay) ──► data facts (demos rarely reach 0.95)
                                │
                                ▼
         MLP (v1 models) + flow matching (new, 3 seeds) + nearest neighbour
                                │
                                ▼
         300 dev starts × 5 k × 3 noise ──► primary rule (30% gate) + secondary rule (coverage)
                                │
                                ▼
         tag v2.0 ──► 500 new held-out starts, once
```

| | v1 | v2 |
|---|---|---|
| main policy | MLP, 20,000 training steps | flow matching, 150,000 training steps |
| best clean dev success | 11.4% (k = 8) | 28.2% (k = 2) |
| held-out success at that k | 10.9% | 24.5% |
| decision | k = 8 (5-point rule) | primary: no decision; secondary (coverage): k = 8 |

(From `results/decision.json`, `results/final/`, `results/v2/summary.csv`, `results/v2/decision.json`, `results/v2/final/`; the README table is generated from them.)

## 2. New terms

- **Flow matching:** a way to train a policy that *samples* an action chunk. Draw random noise z with the same shape as a chunk. Draw a time t between 0 and 1. Mix x = (1 − t)·z + t·a, a point on the straight line from the noise to the expert chunk a. Train the network to output the direction a − z from x. At run time, start from fresh noise and follow the predicted directions for 10 small steps; you end at a chunk.
- **Euler step:** one small step along the predicted direction: x ← x + 0.1 · v(x, t). Ten of them take x from t = 0 to t = 1.
- **Plan vs network pass:** a plan is one call to the policy (one new chunk). The MLP needs 1 network pass per plan; flow needs 10 (one per Euler step); nearest neighbour needs none (it is a lookup). v2 counts both.
- **Deterministic vs stochastic policy:** the MLP and nearest neighbour always give the same output for the same input; flow does not (different noise, different sample), but we seed the noise so reruns are identical.
- **Gate (30% rule):** a decision rule that refuses to choose when every option is poor, because "within 5 points of a 2% best" says nothing.

## 3. Code tour (v2 additions)

### `validate.py::set_recorded_state` and `bugcheck.py`
v1's replay code, moved into one function: put the block and the pusher exactly where a recording says. `bugcheck.py` uses it to start rollouts from 5 demos' recorded first states, and also holds checks A–C:
- per-step pusher error in closed loop;
- recorded reward against replayed coverage;
- replay holding the last action.

### `policy.py`: `FlowMLP`, `euler_sample`, `FlowPolicy`
```python
class FlowMLP(nn.Module):        # same 3 x 512 GELU body as the MLP
    def forward(self, obs, x, t):
        return self.mlp(torch.cat([obs, x.flatten(1), t], dim=1))   # 36 + 32 + 1 inputs -> 32 velocities

def euler_sample(model, obs, z, n_steps):
    x, dt = z, 1.0 / n_steps
    for i in range(n_steps):
        x = x + dt * model(obs, x, torch.full((x.shape[0], 1), i * dt))
    return x
```
`FlowPolicy.__call__` draws z from `np.random.default_rng([train_seed, env_seed, step])`, so the same episode always samples the same chunks. `passes_per_plan = 10` is how the rollout counts network passes.

### `train.py::flow_loss` (most important new lines)
```python
z = torch.randn(a.shape, generator=gen)                 # noise, same shape as the (scaled) chunk
t = torch.rand((a.shape[0], 1), generator=gen)          # one time per sample, uniform in [0, 1]
x = (1 - t[:, :, None]) * z + t[:, :, None] * a         # point on the line from z to a
return masked_mse(model(obs, x, t), a - z, mask)        # predict the direction; same padding mask as v1
```
The mask is v1's: padded steps past the episode end do not count. Everything else in training (data, split, scaling, optimiser, seeds) is shared with the MLP, in a separate `flow.train` config block so flow tuning could not change the MLP.

### `rollout.py`
The policy now receives the environment step (`policy(prev, obs, t)`), needed only to seed flow's noise, and each row records `network_passes`. The v2 MLP rows are identical to v1's 13,500 rows, which shows these changes altered nothing for the MLP.

### `evaluate.py`, `stats.py`
- `v2experiment` runs MLP, flow and nearest neighbour on the same starts. Nearest neighbour runs once, because it has no training seed.
- `stats.decide_v2` applies the gated primary rule and the secondary coverage rule.
- `paired_policy_difference` compares two policies per start, averaged over all 15 settings, so no best k is picked on the same data.

### `nn_noise_check.py`
Tests why nearest neighbour does better with noise; see below.

## 4. "The test showed X, so Y" (v2, real events)

1. **The bug check showed the humans' own recorded actions never reach success** from the 5 recorded starts, so I measured all 206 demos. Only 7 exceed 0.95 coverage when replayed to their end. Holding the last action until step 300 raises that to 54. The dataset's last-frame reward repeats the previous frame's value, so the effect of the final action is never stored (check B).
2. **I first reported that the memorised MLP stayed within 5 px for 10 steps in all 5 episodes.** The data I was quoting already contradicted that: episode 4 was 25 px off by step 5. A per-step trace showed the pusher error passes 5 px at steps 4, 6, 8 and 10 in four episodes. The claim was corrected in DECISIONS and the README. The trace also showed the cause: the model is accurate on recorded inputs, and errors grow through feedback.
3. **Flow's first tuning attempt failed** (0.8% success), and its validation loss was still falling, so I trained longer: 60,000 steps gave 9.7%, and 150,000 gave 21.5%.
4. **Nearest neighbour succeeded more with noise.** I tested a hypothesis rather than accepting it. Clean, 46 of 49 failures are stuck; with noise, only 4 are. The gain is consistent with noise breaking a deterministic policy's loops; v2.1 later found a counterexample (Part 3).
5. **My time estimate was too low:** 12–15 min estimated, 18.7 min actual.
6. **The first v2 figure cut off nearest neighbour's noisy results** because of the shared y-axis. Fixed by setting the axis from the largest interval.

## 5. A 3-minute script (v2)

> "In version 1 I measured how many of 16 predicted actions a PushT policy should execute before re-planning. The policy was weak, so in version 2 I first checked for bugs. I trained a model to memorise five demonstrations and started the simulator from their exact recorded states. That revealed something about the data: only 7 of 206 human demonstrations reach the task's 95% coverage threshold when replayed. Holding the last action until the time limit raises that to 54. So 'success' mostly measures pushing past where the human stopped.
>
> I then added a flow-matching policy, the same network body trained to turn noise into an action chunk, and fixed stricter rules in advance: no success-based decision unless some setting reaches 30%, plus a separate coverage rule labelled secondary.
>
> Flow beat the MLP by 7 points of success averaged over all settings, interval 6.4 to 7.7, so it became the main policy. On a new held-out set it reached 24.5% at k = 2, against 9.2% for the MLP at its best k. Neither reached 30%, so the primary answer is 'no decision'. On coverage, flow should re-plan every 8 steps, which needs 87% fewer plans than every step.
>
> Two honest findings: flow trained 7.5 times longer than the MLP (v2.1 later showed this does not explain the gap; see Part 3). And nearest neighbour did better with noise, which is consistent with noise breaking a deterministic policy's loops, not with robustness."

## 6. Numbers to quote (v2)

| Number | Meaning | File |
|---|---|---|
| 7 of 206 / 54 of 206 | demos above 0.95 coverage: replayed to their end / holding the last action to step 300 | `results/v2/bugcheck.json` |
| 0.897 / 0.927 | median max coverage of the demos in those two replays | `results/v2/bugcheck.json` |
| 1.0526 | median recorded reward ÷ replayed coverage (= 1/0.95) | `results/v2/bugcheck.json` |
| steps 4, 6, 8, 10 | first step the memorised MLP's pusher is more than 5 px off, k = 1 (4 of 5 episodes) | `results/v2/bugcheck.json` |
| 0.8% → 9.7% → 21.5% | flow mean success over k at 20k, 60k, 150k training steps | `results/v2/tuning/*`, `docs/DECISIONS.md` |
| 28.2% (k = 2) | flow best clean dev success | `results/v2/summary.csv` |
| 24.5% [22.3%, 26.7%] | flow held-out success at k = 2 | `results/v2/final/` (README table) |
| 9.2% | MLP held-out success at k = 8 | `results/v2/final/` |
| 29.8% | nearest neighbour held-out success at k = 16 | `results/v2/final/` |
| +7.0 points [6.4, 7.7] | flow − MLP success, all settings, paired | `results/v2/decision.json` |
| −20.4 points [−22.9, −18.1] | flow − nearest neighbour success, all settings | `results/v2/decision.json` |
| 0.807 (k = 4) | flow best clean dev mean max coverage | `results/v2/summary.csv` |
| 126.8 vs 12.7 | network passes per 100 steps at k = 8: flow vs MLP | `results/v2/summary.csv` |
| 46 of 49 / 4 | nearest neighbour stuck failures, clean / 5 px (60 starts, k = 1) | `results/v2/nn_noise_check.json` |
| 1,123 s | v2 experiment wall time (105 settings) | `results/v2/timings.json` |

## 7. Weaknesses to raise yourself (v2)

1. **The success threshold sits above where most demos end**, so success measures overshooting the demonstrations as much as imitating them.
2. **Flow had 150,000 training steps and the MLP 20,000.** Part of the gap may be training, not method. *(Corrected in Part 3: a 150,000-step MLP did worse.)*
3. **No experiment isolates why flow beats the MLP.** Do not say "averaging" without one.
4. **Nearest neighbour's noisy success is consistent with exploration by noise**, not shown to be robustness, and it was measured with a single run (no training seeds).
5. **Flow costs 10× the network passes per plan.** At k = 8 that is 126.8 passes per 100 steps against 12.7 for the MLP.
6. **The secondary rule uses coverage, and v1 coverage results had been seen** when that rule was written.
7. **Flow beats nearest neighbour on coverage** (clean, at every k) **but not on success**. The two metrics disagree.

## 8. Interview questions (v2)

1. **What is flow matching, in one sentence?** Learn the direction from noise to an expert action chunk along a straight line, then follow that direction from fresh noise for a few steps to produce a chunk.
2. **Why could flow beat regression?** It can represent several possible chunks for one observation instead of a single prediction. That is a plausible reason, but this project did not isolate it.
3. **Why 10 Euler steps?** Fixed by the plan before running. More steps cost more passes; fewer integrate the path less accurately. It was not tuned.
4. **Why seed sampling by (training seed, start, step)?** So reruns are identical, and so every k at the same step uses the same noise, keeping comparisons paired.
5. **Why is there no primary decision?** The rule needed a best success of at least 30%. Flow's best was 28.2%, so the rule declines to choose.
6. **What does the secondary rule say?** Flow, clean: re-plan every 8 steps. Its coverage is within 0.05 of the best k (4), and the gap's interval [−0.018, 0.020] lies well inside the margin.
7. **Why did the demos rarely "succeed"?** Their recordings stop while the pusher is still moving, and the effect of the last action is not stored. Holding the last action until step 300 brings 54 of 206 over the threshold.
8. **How did you check for a bug?** Memorise 5 demos, start from their exact recorded states, compare with replaying the recorded actions, and check scaling, history and timing per step.
9. **What was wrong in your own report, and how was it caught?** I said the k = 1 rollout stayed within 5 px for 10 steps in all 5 episodes. The quoted data showed 25 px at step 5 in one episode. A per-step trace corrected it.
10. **Why does noise help nearest neighbour?** The gain is consistent with noise un-sticking a deterministic policy: its stuck failures fell from 46 to 4 on 60 starts. It is not proven. In v2.1 the same kind of drop in stuck episodes did not help the 150,000-step MLP (Part 3).
11. **Is flow better than nearest neighbour?** On success, no: 20.4 points worse averaged over all settings. On clean coverage, yes, at every k.
12. **How do you know the v2 code didn't change v1's results?** The MLP's 13,500 v2 rows are identical to v1's.
13. **What would you do next?** Train the MLP for 150,000 steps for a fair comparison; add an experiment that tests mode averaging directly (for example, starts where demos split left/right); define success against the demos' reachable coverage; train with noise.

---
---

# Part 3: version 2.1 (branch `v2.1`, tag `v2.1`)

## 1. What v2.1 did

It ran no new held-out tests; everything is on development starts 0–299 or recomputed from saved rows.
1. **Fairness control.** I retrained the MLP for 150,000 steps, the same as flow, with the same data, batch, optimiser and learning-rate schedule. Then I compared it with flow at each policy's best k and at every k.
2. **Stuck episodes.** One fixed definition: the episode fails and the pusher moves less than 5 px in total over its last 50 steps. I counted it for every policy, every k, and 0 and 5 px noise.
3. **Corrections.** Paired intervals for v2's held-out comparisons, flow's success at its coverage-chosen k = 8, and the primary rule for nearest neighbour under noise.

## 2. The new results

| policy (dev, clean) | best k | success | mean max coverage | held-out success, same k |
|---|---|---|---|---|
| MLP, 20,000 steps | 8 | 11.4% | 0.582 | 9.2% |
| MLP, 150,000 steps | 4 | 9.0% | 0.466 | not run |
| flow, 150,000 steps | 2 | 28.2% | 0.773 | 24.5% |
| nearest neighbour | 16 | 29.7% | 0.712 | 29.8% |

(From `results/v21/analysis.json` and `results/v2/final/`; the README table is generated from them.)

- **Conclusion a): flow wins with equal training steps.** Flow (k = 2) minus the 150,000-step MLP (k = 4) is +19.2 points [15.7, 22.8]. Flow is also ahead at every matching k, from +7.8 (k = 16) to +24.9 (k = 2).
- **Longer training made the MLP worse** at every k, so the original gap of 16.8 points grew instead of closing. With 5 px noise the 150,000-step MLP succeeds at most 0.9% of the time.
- **Stuck share, clean, k = 1:** nearest neighbour 81.3%, 150,000-step MLP 56.7%, flow 0.0%. With 5 px noise these fall to 13.0%, 0.9% and 0.0%.
- **Held-out, paired:** nearest neighbour (k = 16) beat flow (k = 2) by 5.3 points [0.8, 10.0]. Flow beat the 20,000-step MLP by 15.3 points [12.6, 17.9].

## 3. The three questions

**"Did flow win only because it trained longer?"**
No. When the MLP got the same 150,000 training steps and the same schedule, it did worse, not better: best 9.0% against 11.4% at 20,000 steps. Flow still won by 19.2 points [15.7, 22.8] at each policy's best k. Two caveats: this is "equal training steps", not equal compute, because flow does 10 network passes per plan; and the best k values were picked on the same starts. The remaining differences between the two setups are listed in `docs/DECISIONS.md`: loss, input size (577,568 vs 560,672 parameters), and minibatch order.

**"Why does copying a demo beat your models?"**
Stated carefully: nearest neighbour's best held-out success (29.8%) beat flow's (24.5%) by 5.3 points [0.8, 10.0]. Two measured facts bear on it, and neither proves a mechanism:
- Its actions are always ones a human really took, from a similar state, executed as a whole 16-step piece at its best k (16).
- It benefits from executing long chunks: its success rises with k (17.0% at k = 1 to 29.7% at k = 16), while the learned policies peak at k = 2–8.

Why the learned models fall short is not isolated. Averaging between modes is a common explanation, but nothing here tests it. And an MLP fails at k = 1 even on 5 memorised demos, through closed-loop feedback.

**"Why does noise help nearest neighbour?"**
It is deterministic, so it often gets stuck: the same state gives the same chunk, the pusher stops, and nothing changes. Clean at k = 1, 81.3% of its episodes are stuck. With 5 px noise each lookup differs slightly, stuck episodes fall to 13.0%, and success rises from 17.0% to 41.7%. The gain **is consistent with** noise breaking these loops, but nothing isolates it as the cause. There is a counterexample: for the 150,000-step MLP at k = 1, noise cut the stuck share from 56.7% to 0.9%, yet its success stayed below 1% (0.8% → 0.3%). So fewer stuck episodes do not by themselves raise success. It is not robustness to noise either. Across policies, being stuck does not track poor results: flow is never stuck at k = 1 but succeeds only 20.0% of the time.

## 4. Claims that v2.1 contradicted

- **"Part of the flow–MLP gap may be training length"** (v2): wrong. Equal training steps widened the gap.
- **"Flow is never stuck"** (v2 self-review, from 60 starts at k = 1): over all v2.1 settings flow is stuck in 1 of 900 clean episodes at k = 8, and in none of the others.
- **"Nearest neighbour reached 41.7% at 5 px, so the primary rule should apply":** it was already applied in v2. Its best at 5 px was 43.3% at k = 16, and the rule chose k = 16.

## 5. Numbers to quote (v2.1)

| Number | Meaning | File |
|---|---|---|
| +19.2 points [15.7, 22.8] | flow (k = 2) − 150,000-step MLP (k = 4), dev, clean | `results/v21/analysis.json` |
| 9.0% (k = 4) vs 11.4% (k = 8) | best dev success: 150,000-step vs 20,000-step MLP | `results/v21/analysis.json` |
| 16.8 → 19.2 points | flow − MLP gap at best k, 20,000 → 150,000 MLP steps | `results/v21/analysis.json` |
| 81.3% / 56.7% / 0.0% | stuck share, clean, k = 1: nearest neighbour / 150k MLP / flow | `results/v21/analysis.json` |
| 13.0% | nearest neighbour stuck share at 5 px, k = 1 | `results/v21/analysis.json` |
| −5.3 points [−10.0, −0.8] | held-out flow (k = 2) − nearest neighbour (k = 16) | `results/v21/analysis.json` |
| +15.3 points [12.6, 17.9] | held-out flow (k = 2) − MLP (k = 8) | `results/v21/analysis.json` |
| 21.0%, 0.806 | flow dev success and coverage at k = 8 (not run held-out) | `results/v21/analysis.json` |
| 418 s, 746 s | v2.1 training and evaluation wall time | `results/v21/timings.json` |
