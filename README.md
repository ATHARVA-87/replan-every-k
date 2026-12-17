# How often should a robot re-plan?

**Question.** A PushT policy predicts the next 16 pusher targets from the last two observations (pusher position and the 8 corners of the T block). How many should the robot execute before asking again (k), and does the answer change when the block's sensed position is noisy?

**Answer.**
- **Main decision rule: no decision.** The rule picks the largest k within 5 points of the best success, but only if that best success is at least 30%. Neither learned policy reaches 30%. On development starts with clean sensing, flow matching does best at k = 2 (28.2%).
- **Secondary rule (coverage):** flow should re-plan every k = 8. That gives success 21.0% and mean max coverage 0.806, with 87.3% fewer plans than k = 1. k = 8 was chosen on development starts and not tested on held-out starts.
- **Flow beats the MLP with equal training steps:** +19.2 points [15.7, 22.8] at each policy's best k. Training the MLP 7.5× longer made it worse.
- **Nearest neighbour, which copies the closest demonstration, had the highest held-out success:** 29.8% at k = 16, against flow's 24.5% at k = 2. Flow minus nearest neighbour is −5.3 points [−10.0, −0.8].
- **Noise lowers success for the learned policies and raises it for nearest neighbour.** That gain is consistent with noise breaking the loops where it gets stuck: its stuck share at k = 1 falls from 81.3% to 13.0%. It is not shown to be the cause. As a counterexample, for the 150,000-step MLP at k = 1, noise cut the stuck share from 56.7% to 0.9%, yet its success stayed below 1% (0.8% → 0.3%) (see [docs/v21.md](docs/v21.md)).

![clean sensing: success and coverage against k](results/v21/figures/clean_policies_vs_k.png)

<!-- v21compact -->
| policy | best dev k | dev success [95% CI] | dev success by seed (0 / 1 / 2) | dev mean max coverage | held-out success, same k |
|---|---|---|---|---|---|
| MLP, 20,000 steps | 8 | 11.4% [9.3%, 13.6%] | 11.3% / 13.7% / 9.3% | 0.582 | 9.2% |
| MLP, 150,000 steps | 4 | 9.0% [7.2%, 11.0%] | 9.3% / 8.7% / 9.0% | 0.466 | not run |
| flow, 150,000 steps | 2 | 28.2% [25.0%, 31.6%] | 30.7% / 21.3% / 32.7% | 0.773 | 24.5% |
| nearest neighbour | 16 | 29.7% [24.7%, 35.0%] | 29.7% | 0.712 | 29.8% |
<!-- /v21compact -->

Development = starts 0–299, 3 training seeds (nearest neighbour is deterministic: one run). Held-out = starts 20000–20499, run once after tagging `v2.0`. Intervals are 95% bootstrap over starts. "Equal training steps" is not equal compute: flow uses 10 network passes per plan, the MLP 1.

**Data findings** (`results/data_report.json`, `results/v2/bugcheck.json`):
- The validator passed: 206 episodes and 25,650 frames. Its planted-fault tests catch a deleted frame, a wrong timestamp rate, a missing block offset, a unit error and a NaN.
- Replaying the recorded actions reproduces the recordings within 1 px in 205 of 206 episodes.
- The human demos rarely meet the 0.95 coverage threshold that defines success: only 7 of 206 exceed it when replayed, or 54 if the last action is held until step 300. The recorded reward is coverage/0.95, and the final action's effect is never stored. So "success" partly measures pushing past where the human stopped.

**Reproduce** (Python 3.11 with CUDA PyTorch, `requirements.lock.txt`; run `make test` for the 27 tests):
```
make setup                                                       # pinned packages, data at a pinned commit, validation
make train train-flow train-mlp150k v2-experiment v21-experiment  # train all policies, evaluate on development starts
make v2-report v21-report                                         # tables and figures from results/
```

**Limits.** Simulation only, with object positions rather than camera images, and one task. Three training seeds. The success threshold sits above where most demos end. Noise was never seen in training. Best k values were picked on the same development starts they are compared on. The re-planning trade-off is already known; the contribution is careful measurement. LeRobot reports 71.0% for a larger keypoint Diffusion Policy with longer training and different starts; that figure is context, not a target. Details: [v1](docs/v1.md), [v2](docs/v2.md), [v2.1](docs/v21.md), [decisions](docs/DECISIONS.md), [walkthrough](docs/Walkthrough.md).

**How AI was used.** Implemented with Claude Code. I set the research question, scope and evaluation rules, and reviewed the results. Claude Code wrote and ran the code, and drafted the documents. `docs/DECISIONS.md` marks who made each decision.
