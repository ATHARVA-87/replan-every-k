# How often should a robot re-plan?

A behaviour-cloning policy for PushT predicts the next 16 pusher targets from the last two observations (pusher position and the 8 corners of the T block). **Question:** how many of those 16 should the robot execute before calling the policy again (k), and does the answer change when the block's sensed position is noisy?

**Answer (dev starts, decision rule fixed in advance):** with clean sensing, re-plan every **k = 8** steps. That makes 87.3% fewer model calls than re-planning every step, and k = 8 also had the highest success: 11.4%, against 1.0% for k = 1. On 500 held-out starts the same comparison gave 10.9% and 0.9%. With noise the best k fell to 4. Success also fell to 6.4% or less, too low for a 5-point margin to separate the k values. So the noisy-sensing choices are not useful decisions.

![success vs k](results/figures/success_vs_k.png)

<!-- decision -->
| noise (px) | best k | chosen k | best | chosen | difference [95% CI] | established | fewer calls than k = 1 |
|---|---|---|---|---|---|---|---|
| 0 | 8 | 8 | 11.4% | 11.4% | 0.0% [0.0%, 0.0%] | yes | 87.3% |
| 5 | 4 | 16 | 6.4% | 1.7% | 4.8% [3.0%, 6.7%] | no | 93.7% |
| 10 | 4 | 16 | 1.6% | 0.3% | 1.2% [0.3%, 2.2%] | yes | 93.7% |
<!-- /decision -->

<details><summary>All 15 settings: success, max coverage, model calls (each training seed and the mean)</summary>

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
</details>

**Held-out test** (seeds 10000-10499, run once after tagging `v1.0`, clean sensing):

<!-- final -->
| k | dev success (300 starts) | final success (500 starts) [95% CI] | dev max coverage | final max coverage |
|---|---|---|---|---|
| 1 | 1.0% | 0.9% [0.5%, 1.3%] | 0.254 | 0.233 |
| 8 | 11.4% | 10.9% [9.3%, 12.6%] | 0.582 | 0.578 |
<!-- /final -->

**Baselines** (dev starts, clean): nearest neighbour beats this MLP. For scale, LeRobot reports 71.0% for its much larger keypoint Diffusion Policy, trained longer and evaluated on different starts. That figure is context, not a target.

<!-- baselines -->
| baseline | k | success | mean max coverage |
|---|---|---|---|
| hold still | 1 | 0.0% | 0.077 |
| nearest neighbour | 1 | 17.0% | 0.458 |
| nearest neighbour | 16 | 29.7% | 0.712 |
| random actions | 1 | 0.0% | 0.099 |
<!-- /baselines -->

![k=1 vs k=16](results/figures/k1_vs_k16.gif)
*One chosen example (dev start, training seed 0, clean): the same start with k = 1 (left) and k = 16 (right). It was picked because k = 16 succeeds there and k = 1 does not, so it is not typical.*

**What the validator found** (`results/data_report.json`):

<!-- data -->
- 206 episodes, 25650 frames, episode length 49-246 (median 122); validator passed.
- warning: range: keypoints slightly outside 0..512 in 6 frames (min 14.91, max 519.25)
- warning: replay: 1 episodes where replaying the actions drifts more than 1.0 px from the recording: {50: 15.27}
- T shape matches the simulator's within 4.1e-05 px in every frame; replaying the recorded actions reproduces the recording with median gap 4.8e-05 px.
<!-- /data -->

**Reproduce** (inside a Python 3.11 env with CUDA PyTorch; see `requirements.lock.txt`):
```
make setup                     # install pinned packages, download data at the pinned commit, validate
make train experiment          # 3 training seeds, then 45 evaluations x 300 dev starts and the statistics
make report                    # tables, figure and GIF from results/  (make test runs the 21 tests)
```

**Limits.** Simulation only, with object positions rather than camera images. One task and one small regression policy, whose success is low. 3 training seeds. With noise, success is so low that the fixed 5-point margin admits almost every k: the 10 px "established" result only says every k is near zero. The split by start distance (`results/exploratory_thirds.json`) is exploratory. The trade-off between re-planning and chunk execution is already known; the contribution is careful measurement: paired starts, intervals over starts, a held-out test run once, and a validator with planted faults.

Implemented with Claude Code. I set the research question, scope and evaluation rules, and reviewed the results.
