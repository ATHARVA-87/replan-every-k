# How often should a robot re-plan?

A policy for PushT predicts the next 16 pusher targets from the last two observations (pusher position and the 8 corners of the T block). **Question:** how many of those 16 should the robot execute before calling the policy again (k), and does the answer change when the block's sensed position is noisy?

**Answer (v2, decision rules fixed in advance).**
- **Primary rule (success):** no decision for either learned policy. Applying the 5-point success rule needed a best success of at least 30%, and neither policy reached it at any noise level.
- **Secondary rule (mean max coverage, within 0.05 of the best):** with clean sensing, flow matching should re-plan every **k = 8**, which needs 87.3% fewer plans than k = 1. Its best coverage was at k = 4, and the gap is 0.000 [−0.018, 0.020].
- **Flow replaces the v1 MLP** as main policy. Averaged over all settings it succeeds 7.0 points more often, with interval [6.4, 7.7].
- **Nearest neighbour** still has the highest success, for a reason explained below.

![v2: success and max coverage against k](results/v2/figures/policies_vs_k.png)

**v1 and v2 side by side** (main policy only):

<!-- sidebyside -->
| | v1 | v2 |
|---|---|---|
| main policy | MLP regression, 20,000 steps | flow matching, 150,000 steps, 10 Euler steps |
| decision rule (clean) | 5-point success rule: k = 8 | primary: no decision (best success below 30%); secondary (max coverage): k = 8 |
| best clean dev success | 11.4% (k = 8) | 28.2% (k = 2) |
| held-out success at that k | 10.9% (k = 8) | 24.5% (k = 2) |
| best clean dev max coverage | 0.582 (k = 8) | 0.807 (k = 4) |
| plans / 100 steps at the chosen k | 12.7 | 12.7 |
| network passes / 100 steps at the chosen k | 12.7 | 126.8 |
<!-- /sidebyside -->

**v2 decisions** (dev starts 0–299; primary = 5-point success rule, only if the best success is at least 30%; secondary = max coverage):

<!-- v2decision -->
| policy | noise (px) | primary (success, 5 points, only if best >= 30%) | secondary (max coverage, within 0.05) | secondary: best - chosen [95% CI] |
|---|---|---|---|---|
| MLP | 0 | no decision (best success 0.114 is below 0.3) | k = 16 (best k = 8, 0.582) | 0.042 [0.015, 0.069], not established |
| MLP | 5 | no decision (best success 0.064 is below 0.3) | k = 8 (best k = 8, 0.607) | 0.000 [0.000, 0.000] |
| MLP | 10 | no decision (best success 0.016 is below 0.3) | k = 8 (best k = 8, 0.512) | 0.000 [0.000, 0.000] |
| flow | 0 | no decision (best success 0.282 is below 0.3) | k = 8 (best k = 4, 0.807) | 0.000 [-0.018, 0.020] |
| flow | 5 | no decision (best success 0.119 is below 0.3) | k = 8 (best k = 4, 0.776) | 0.046 [0.028, 0.065], not established |
| flow | 10 | no decision (best success 0.016 is below 0.3) | k = 8 (best k = 8, 0.584) | 0.000 [0.000, 0.000] |
| nearest neighbour | 0 | no decision (best success 0.297 is below 0.3) | k = 16 (best k = 16, 0.712) | 0.000 [0.000, 0.000] |
| nearest neighbour | 5 | k = 16 (best k = 16, 43.3%; gap 0.0% [0.0%, 0.0%], established) | k = 16 (best k = 16, 0.774) | 0.000 [0.000, 0.000] |
| nearest neighbour | 10 | k = 16 (best k = 8, 33.3%; gap 2.3% [-5.0%, 9.3%], not established) | k = 16 (best k = 16, 0.764) | 0.000 [0.000, 0.000] |
<!-- /v2decision -->

<!-- v2compare -->
| comparison (dev, all 15 settings, paired by start) | difference [95% CI] |
|---|---|
| flow - MLP, success | 7.0% [6.4%, 7.7%] |
| flow - MLP, max coverage | 0.214 [0.203, 0.226] |
| flow - nearest neighbour, success | -20.4% [-22.9%, -18.1%] |
| MLP - nearest neighbour, success | -27.5% [-29.9%, -25.1%] |

Flow replaces the MLP as main policy (interval above 0): **yes**.
<!-- /v2compare -->

**v2 held-out test** (starts 20000–20499, run once after tagging `v2.0`, clean sensing):

<!-- v2final -->
| policy | k | dev success | final success (500 starts) [95% CI] | dev max coverage | final max coverage |
|---|---|---|---|---|---|
| flow | 1 | 20.0% | 17.9% [16.0%, 19.8%] | 0.725 | 0.704 |
| flow | 2 | 28.2% | 24.5% [22.3%, 26.7%] | 0.773 | 0.768 |
| MLP | 1 | 1.0% | 0.8% [0.3%, 1.3%] | 0.254 | 0.231 |
| MLP | 8 | 11.4% | 9.2% [7.7%, 10.8%] | 0.582 | 0.590 |
| nearest neighbour | 1 | 17.0% | 20.2% [16.8%, 23.8%] | 0.458 | 0.477 |
| nearest neighbour | 16 | 29.7% | 29.8% [25.8%, 33.8%] | 0.712 | 0.713 |
<!-- /v2final -->

**What failed or surprised, in order:**
1. **v1's MLP was weak:** 11.4% at best, beaten by nearest neighbour (29.7%). Two tuning attempts (shorter and longer training) did not help.
2. **The demonstrations rarely meet the success threshold.** Replayed to their recorded end, only 7 of 206 human demos exceed 0.95 coverage (median 0.897). The dataset's own success flag is false in every frame, because the last frame's reward repeats the previous frame's value. If the last action is held until step 300, 54 of 206 pass. So "success" mostly measures pushing past where the human stopped.
3. **The v2 bug check found no code bug.** An MLP that memorised 5 demos reproduces them closely on the recorded inputs (first action 1.7–3.2 px off). In closed loop at k = 1 the pusher is more than 5 px off the demo within 10 steps in 4 of 5 episodes, and the gap keeps growing: small pusher offsets turn into larger action offsets. My first summary of this check overstated how long it stayed on track; `docs/DECISIONS.md` records the correction.
4. **Flow needed long training.** Mean success over k was 0.8%, 9.7% and 21.5% at 20,000, 60,000 and 150,000 steps. Validation loss did not predict this, for either policy. The MLP was never tried at 150,000 steps, so part of the flow–MLP gap may be training length.
5. **Nearest neighbour succeeds more often with noise** (k = 1: 17.0% clean, 41.7% at 5 px). It is deterministic and often gets stuck. On 60 dev starts at k = 1, 46 of its 49 clean failures barely move in their last 50 steps, against 4 stuck failures with noise (`results/v2/nn_noise_check.json`). Noise breaks its loops. Its noisy success is not robustness to noise.
6. **Why flow beats the MLP is not established.** Averaging between demonstrated modes is one explanation, but no experiment here isolates it. The MLP also fails at k = 1 on 5 memorised demos, through closed-loop feedback.

<details><summary>v2: all 45 settings (plans and network passes counted separately)</summary>

<!-- v2results -->
| policy | noise (px) | k | success [95% CI] | per seed | max coverage [95% CI] | plans / 100 steps | network passes / 100 steps |
|---|---|---|---|---|---|---|---|
| flow | 0 | 1 | 20.0% [17.4%, 22.7%] | 25.3% / 10.7% / 24.0% | 0.725 [0.701, 0.749] | 100.0 | 1000 |
| flow | 0 | 2 | 28.2% [25.0%, 31.6%] | 30.7% / 21.3% / 32.7% | 0.773 [0.749, 0.797] | 50.0 | 500 |
| flow | 0 | 4 | 28.1% [25.2%, 31.0%] | 31.3% / 22.0% / 31.0% | 0.807 [0.786, 0.827] | 25.0 | 250 |
| flow | 0 | 8 | 21.0% [18.2%, 23.8%] | 22.7% / 20.7% / 19.7% | 0.806 [0.786, 0.826] | 12.7 | 127 |
| flow | 0 | 16 | 10.0% [8.1%, 12.0%] | 11.0% / 10.3% / 8.7% | 0.745 [0.724, 0.765] | 6.3 | 63 |
| flow | 5 | 1 | 9.0% [7.1%, 10.9%] | 9.7% / 10.3% / 7.0% | 0.680 [0.654, 0.705] | 100.0 | 1000 |
| flow | 5 | 2 | 11.9% [9.9%, 14.0%] | 11.0% / 13.7% / 11.0% | 0.743 [0.721, 0.764] | 50.0 | 500 |
| flow | 5 | 4 | 10.6% [8.6%, 12.7%] | 10.3% / 11.0% / 10.3% | 0.776 [0.758, 0.794] | 25.0 | 250 |
| flow | 5 | 8 | 7.1% [5.4%, 8.9%] | 8.0% / 6.3% / 7.0% | 0.730 [0.710, 0.749] | 12.7 | 127 |
| flow | 5 | 16 | 4.3% [3.1%, 5.7%] | 4.7% / 4.0% / 4.3% | 0.661 [0.643, 0.680] | 6.3 | 63 |
| flow | 10 | 1 | 1.0% [0.4%, 1.7%] | 0.3% / 2.0% / 0.7% | 0.441 [0.419, 0.464] | 100.0 | 1000 |
| flow | 10 | 2 | 0.6% [0.1%, 1.1%] | 0.7% / 1.0% / 0.0% | 0.514 [0.493, 0.534] | 50.0 | 500 |
| flow | 10 | 4 | 1.3% [0.7%, 2.1%] | 1.7% / 1.0% / 1.3% | 0.564 [0.546, 0.582] | 25.0 | 250 |
| flow | 10 | 8 | 1.6% [0.8%, 2.4%] | 1.3% / 2.0% / 1.3% | 0.584 [0.565, 0.602] | 12.7 | 127 |
| flow | 10 | 16 | 1.0% [0.4%, 1.7%] | 1.3% / 1.3% / 0.3% | 0.518 [0.497, 0.538] | 6.3 | 63 |
| MLP | 0 | 1 | 1.0% [0.4%, 1.7%] | 0.7% / 1.0% / 1.3% | 0.254 [0.231, 0.277] | 100.0 | 100 |
| MLP | 0 | 2 | 3.7% [2.4%, 5.0%] | 5.7% / 3.3% / 2.0% | 0.384 [0.356, 0.411] | 50.0 | 50 |
| MLP | 0 | 4 | 11.1% [9.1%, 13.2%] | 13.3% / 10.0% / 10.0% | 0.510 [0.481, 0.540] | 25.0 | 25 |
| MLP | 0 | 8 | 11.4% [9.3%, 13.6%] | 11.3% / 13.7% / 9.3% | 0.582 [0.552, 0.611] | 12.7 | 13 |
| MLP | 0 | 16 | 4.4% [3.1%, 5.8%] | 2.3% / 6.0% / 5.0% | 0.540 [0.515, 0.564] | 6.3 | 6 |
| MLP | 5 | 1 | 0.4% [0.1%, 0.9%] | 0.7% / 0.0% / 0.7% | 0.261 [0.238, 0.284] | 100.0 | 100 |
| MLP | 5 | 2 | 2.4% [1.6%, 3.4%] | 3.0% / 1.3% / 3.0% | 0.499 [0.474, 0.524] | 50.0 | 50 |
| MLP | 5 | 4 | 6.4% [4.9%, 8.1%] | 5.7% / 7.7% / 6.0% | 0.598 [0.569, 0.626] | 25.0 | 25 |
| MLP | 5 | 8 | 4.7% [3.3%, 6.1%] | 4.7% / 5.0% / 4.3% | 0.607 [0.581, 0.632] | 12.7 | 13 |
| MLP | 5 | 16 | 1.7% [0.9%, 2.6%] | 1.7% / 1.3% / 2.0% | 0.514 [0.492, 0.536] | 6.3 | 6 |
| MLP | 10 | 1 | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% / 0.0% | 0.233 [0.213, 0.253] | 100.0 | 100 |
| MLP | 10 | 2 | 0.3% [0.0%, 0.9%] | 0.7% / 0.3% / 0.0% | 0.407 [0.386, 0.428] | 50.0 | 50 |
| MLP | 10 | 4 | 1.6% [0.8%, 2.4%] | 1.0% / 2.3% / 1.3% | 0.510 [0.488, 0.532] | 25.0 | 25 |
| MLP | 10 | 8 | 0.7% [0.2%, 1.2%] | 1.0% / 0.0% / 1.0% | 0.512 [0.489, 0.533] | 12.7 | 13 |
| MLP | 10 | 16 | 0.3% [0.0%, 0.8%] | 0.0% / 0.0% / 1.0% | 0.444 [0.424, 0.464] | 6.3 | 6 |
| nearest neighbour | 0 | 1 | 17.0% [13.0%, 21.3%] | 17.0% | 0.458 [0.408, 0.507] | 100.0 | 0 |
| nearest neighbour | 0 | 2 | 18.0% [13.7%, 22.3%] | 18.0% | 0.449 [0.399, 0.498] | 50.0 | 0 |
| nearest neighbour | 0 | 4 | 21.0% [16.3%, 25.7%] | 21.0% | 0.482 [0.433, 0.531] | 25.0 | 0 |
| nearest neighbour | 0 | 8 | 26.3% [21.3%, 31.3%] | 26.3% | 0.587 [0.538, 0.632] | 12.7 | 0 |
| nearest neighbour | 0 | 16 | 29.7% [24.7%, 35.0%] | 29.7% | 0.712 [0.670, 0.752] | 6.4 | 0 |
| nearest neighbour | 5 | 1 | 41.7% [36.0%, 47.3%] | 41.7% | 0.557 [0.508, 0.606] | 100.0 | 0 |
| nearest neighbour | 5 | 2 | 36.7% [31.3%, 42.3%] | 36.7% | 0.562 [0.513, 0.611] | 50.0 | 0 |
| nearest neighbour | 5 | 4 | 39.3% [33.7%, 45.0%] | 39.3% | 0.587 [0.538, 0.635] | 25.1 | 0 |
| nearest neighbour | 5 | 8 | 41.7% [36.3%, 47.3%] | 41.7% | 0.653 [0.606, 0.699] | 12.7 | 0 |
| nearest neighbour | 5 | 16 | 43.3% [37.7%, 49.0%] | 43.3% | 0.774 [0.735, 0.810] | 6.4 | 0 |
| nearest neighbour | 10 | 1 | 31.3% [26.3%, 36.7%] | 31.3% | 0.617 [0.569, 0.664] | 100.0 | 0 |
| nearest neighbour | 10 | 2 | 27.3% [22.3%, 32.3%] | 27.3% | 0.612 [0.564, 0.658] | 50.0 | 0 |
| nearest neighbour | 10 | 4 | 24.7% [20.0%, 29.7%] | 24.7% | 0.592 [0.545, 0.637] | 25.0 | 0 |
| nearest neighbour | 10 | 8 | 33.3% [28.0%, 38.7%] | 33.3% | 0.654 [0.608, 0.699] | 12.7 | 0 |
| nearest neighbour | 10 | 16 | 31.0% [26.0%, 36.3%] | 31.0% | 0.764 [0.727, 0.798] | 6.4 | 0 |
<!-- /v2results -->
</details>

<details><summary>v1 (tag <code>v1.0</code>): MLP only, figure, tables, example GIF</summary>

![v1 success vs k](results/figures/success_vs_k.png)

<!-- decision -->
| noise (px) | best k | chosen k | best | chosen | difference [95% CI] | established | fewer calls than k = 1 |
|---|---|---|---|---|---|---|---|
| 0 | 8 | 8 | 11.4% | 11.4% | 0.0% [0.0%, 0.0%] | yes | 87.3% |
| 5 | 4 | 16 | 6.4% | 1.7% | 4.8% [3.0%, 6.7%] | no | 93.7% |
| 10 | 4 | 16 | 1.6% | 0.3% | 1.2% [0.3%, 2.2%] | yes | 93.7% |
<!-- /decision -->

<!-- results -->
| noise (px) | k | success [95% CI] | per seed | max coverage [95% CI] | model calls / 100 steps |
|---|---|---|---|---|---|
| 0.0 | 1.0 | 1.0% [0.4%, 1.7%] | 0.7% / 1.0% / 1.3% | 0.254 [0.231, 0.277] | 100.0 |
| 0.0 | 2.0 | 3.7% [2.4%, 5.0%] | 5.7% / 3.3% / 2.0% | 0.384 [0.356, 0.411] | 50.0 |
| 0.0 | 4.0 | 11.1% [9.1%, 13.2%] | 13.3% / 10.0% / 10.0% | 0.510 [0.481, 0.540] | 25.0 |
| 0.0 | 8.0 | 11.4% [9.3%, 13.6%] | 11.3% / 13.7% / 9.3% | 0.582 [0.552, 0.611] | 12.7 |
| 0.0 | 16.0 | 4.4% [3.1%, 5.8%] | 2.3% / 6.0% / 5.0% | 0.540 [0.515, 0.564] | 6.3 |
| 5.0 | 1.0 | 0.4% [0.1%, 0.9%] | 0.7% / 0.0% / 0.7% | 0.261 [0.238, 0.284] | 100.0 |
| 5.0 | 2.0 | 2.4% [1.6%, 3.4%] | 3.0% / 1.3% / 3.0% | 0.499 [0.474, 0.524] | 50.0 |
| 5.0 | 4.0 | 6.4% [4.9%, 8.1%] | 5.7% / 7.7% / 6.0% | 0.598 [0.569, 0.626] | 25.0 |
| 5.0 | 8.0 | 4.7% [3.3%, 6.1%] | 4.7% / 5.0% / 4.3% | 0.607 [0.581, 0.632] | 12.7 |
| 5.0 | 16.0 | 1.7% [0.9%, 2.6%] | 1.7% / 1.3% / 2.0% | 0.514 [0.492, 0.536] | 6.3 |
| 10.0 | 1.0 | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% / 0.0% | 0.233 [0.213, 0.253] | 100.0 |
| 10.0 | 2.0 | 0.3% [0.0%, 0.9%] | 0.7% / 0.3% / 0.0% | 0.407 [0.386, 0.428] | 50.0 |
| 10.0 | 4.0 | 1.6% [0.8%, 2.4%] | 1.0% / 2.3% / 1.3% | 0.510 [0.488, 0.532] | 25.0 |
| 10.0 | 8.0 | 0.7% [0.2%, 1.2%] | 1.0% / 0.0% / 1.0% | 0.512 [0.489, 0.533] | 12.7 |
| 10.0 | 16.0 | 0.3% [0.0%, 0.8%] | 0.0% / 0.0% / 1.0% | 0.444 [0.424, 0.464] | 6.3 |
<!-- /results -->

v1 held-out test (seeds 10000–10499, run once; now retired):

<!-- final -->
| k | dev success (300 starts) | final success (500 starts) [95% CI] | dev max coverage | final max coverage |
|---|---|---|---|---|
| 1 | 1.0% | 0.9% [0.5%, 1.3%] | 0.254 | 0.233 |
| 8 | 11.4% | 10.9% [9.3%, 12.6%] | 0.582 | 0.578 |
<!-- /final -->

<!-- baselines -->
| baseline | k | success | mean max coverage |
|---|---|---|---|
| hold still | 1 | 0.0% | 0.077 |
| nearest neighbour | 1 | 17.0% | 0.458 |
| nearest neighbour | 16 | 29.7% | 0.712 |
| random actions | 1 | 0.0% | 0.099 |
<!-- /baselines -->

![k=1 vs k=16](results/figures/k1_vs_k16.gif)
*One chosen example (dev start, v1 MLP, training seed 0, clean): the same start with k = 1 (left) and k = 16 (right). Picked because k = 16 succeeds and k = 1 does not; not typical.*
</details>

**What the validator found** (`results/data_report.json`, `results/v2/bugcheck.json`):

<!-- data -->
- 206 episodes, 25650 frames, episode length 49-246 (median 122); validator passed.
- warning: range: keypoints slightly outside 0..512 in 6 frames (min 14.91, max 519.25)
- warning: replay: 1 episodes where replaying the actions drifts more than 1.0 px from the recording: {50: 15.27}
- T shape matches the simulator's within 4.1e-05 px in every frame; replaying the recorded actions reproduces the recording with median gap 4.8e-05 px.
<!-- /data -->

**Reproduce v2** (Python 3.11 with CUDA PyTorch; see `requirements.lock.txt` and the Makefile):
```
make setup                              # pinned packages, data at the pinned commit, validation
make train train-flow v2-experiment     # MLP and flow (3 seeds each), 105 evaluations, statistics
make v2-report                          # tables and figure from results/   (make test: 26 tests)
```

**Limits.** Simulation only, with object positions, not camera images; one task; 3 training seeds (nearest neighbour has none). The success threshold lies above where most demos end. Noise was never seen in training, and is one Gaussian shift per step. The MLP and flow policies had different training lengths. The re-planning trade-off is already known; the contribution is careful measurement: paired starts, intervals over starts, held-out tests run once per version, a validator with planted faults and a replay check. For scale, LeRobot reports 71.0% for its larger keypoint Diffusion Policy, trained longer and evaluated on different starts. That figure is context, not a target.

Implemented with Claude Code. I set the research question, scope and evaluation rules, and reviewed the results.
