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

## Validator and evaluator

- **Validator tolerances** (Claude, set before the fault tests): timestamp step 0.1 s +/- 1 ms; rigid shape +/- 0.5 px against the T read from gym-pusht; keypoints may lie up to 50 px outside 0..512 (warning), beyond that is an error; length outliers outside Q1 - 3 IQR .. Q3 + 3 IQR are a warning.
- **Rigid-shape reference** (Claude): compare corner distances with the simulator's T, not only frame to frame; rejected a frame-to-frame-only check because a whole dataset in metres would still be constant across frames.
- **Fault planting** (Claude): each fault is planted in one episode of an in-memory copy (harder to catch than in all episodes); the "metres" fault assumes 1 px = 1 mm.
- **Coverage rounding** (user): the repeatability test failed because gym-pusht's coverage (shapely/GEOS) differed by 1 ULP between identical runs while physics, actions and steps were bit-identical; chosen: log max coverage rounded to 10 decimals, test still demands identical rows; rejected a tolerance inside the test and leaving the test failing.
- **Row extra column** (Claude): each row also stores `init_block_dist` (block's start distance from the goal, px) for the exploratory split by difficulty.
- **Random baseline** (Claude): random targets uniform in 0..512, seeded by the environment seed.
- **Replay check** (Claude): added after the policy did poorly, to rule out a timing or frame bug: put the simulator in each episode's first recorded state and apply the recorded actions; 205 of 206 episodes reproduce the recording within 1 px (episode 50 drifts 15.3 px, reported as a warning). This confirms action t is the command issued right after observation t.
- **Missing-offset fault test** (Claude): first version subtracted the midpoint of corners 2 and 3, which is 30 px from the block's origin; corrected to the true origin (midpoint of corners 0 and 1, read from gym-pusht). Both versions were caught.

## Baselines and policy

- **Nearest-neighbour baseline** (Claude): distance in the scaled 36-number input space over training episodes only; evaluated at k = 1 and k = 16.
- **Overfit check** (Claude): 5 episodes, 15,000 steps: loss 0.189 -> 2.2e-4 (0.1% of the start, about 3.5 px RMS), still falling; no input repeats, so nothing makes the targets ambiguous. Accepted as "approaches zero" (results/overfit.json).
- **Tuning rule** (Claude): each attempt is judged on dev starts, clean sensing, success averaged over all 5 k and 3 seeds, so tuning does not favour any k. Results in results/tuning/<attempt>/.
- **Tuning attempt 0** (Claude): config as specified, 20,000 steps: mean success 0.0633, mean max coverage 0.4540. Validation loss was lowest near step 5,000 and rose afterwards.
- **Tuning attempt 1** (Claude): 20,000 -> 5,000 steps (only change), motivated by validation loss: mean success 0.0093, max coverage 0.3375. Worse; rejected. Validation loss on held-out demos does not predict rollout success here.
- **Tuning attempt 2** (Claude): 20,000 -> 60,000 steps (only change): mean success 0.0558, max coverage 0.4320. No better than attempt 0; rejected.
- **Final policy** (Claude): attempt 0 (20,000 steps, as specified); its checkpoints were kept and restored, so the experiment uses exactly the models evaluated in tuning. Third tuning attempt not used: shorter and longer training both failed to help, and no remaining single change had a clear reason to.
- **Checkpoints in git** (Claude): the three final checkpoints (about 2.2 MB each) are committed, because GPU training is not guaranteed bit-identical and the final test must use these exact models.

## Experiment and decision

- **Parallel evaluation** (Claude): 14 worker processes, one torch thread each; each setting saved as its own CSV on completion; 45 settings took 263 s (results/timings.json).
- **Main metric** (rule): success stays the main metric, because not every success rate is below 10% (clean k = 4 and k = 8 are above).
- **Ties in the decision rule** (Claude): if two k have the same mean, the smaller k counts as best; did not occur.
- **Floor effect** (Claude, observation): with 5 and 10 px noise every success rate is at or below 6.4%, so a fixed 5-point margin admits almost every k and the rule picks k = 16. The README reports this as a limit of the fixed margin; the rule itself was not changed after seeing results.

## Self-review (step 5)

- **Validation leakage**: scaling statistics and the nearest-neighbour table use the 186 training episodes only; train and validation episode sets do not overlap (data/split.json). Validation loss was logged but used for nothing except motivating tuning attempt 1, which was judged on dev starts. No error.
- **Final seeds**: no seed >= 10000 appears in baselines, tuning or experiment results; the evaluator refuses them without `--final` (tested). No error.
- **Units and frames**: the replay check reproduces the recording within 1 px in 205 of 206 episodes; noise is in pixels and moves keypoints only (tested). No error.
- **Chunk timing**: new test checks that step t executes entry t mod k of plan t // k for k = 1, 4, 16; data tests check chunk start, padding and mask. No error.
- **Provenance**: experiment CSVs record commit `00059c5-dirty`; the dirt was the then-uncommitted stats.py, report.py and tests. `git diff 00059c5 07ca3f1` is empty for rollout, policy, data, evaluate and config, so no rerun was needed.
- **Claims**: (1) the noise-10 "established" choice of k = 16 holds only because every k is at or below 1.6% success; (2) max coverage per episode is the maximum after each step, the start's own coverage is not counted (gym-pusht gives no coverage at reset); (3) the start-distance split uses the block's origin, not the T's centre. All three are stated in the README as limits, not results.
- Nothing found needed a rerun.

## Write-up (step 7)

- **Changes after v1.0** (Claude): only write-up code changed after the tag: `report.py` (two bug fixes: a pandas column named `cov` clashed with `Series.cov`; the README marker pattern did not match empty sections) and the Makefile (`experiment` now also runs the statistics, `report` also renders the GIF). Nothing that produces results changed.
- **Figure colours** (Claude): one blue ramp, light to dark for 0, 5, 10 px noise, because noise is an ordered quantity; distinct markers and direct labels so identity does not rely on colour.
- **GIF example** (Claude): first dev start where training seed 0 succeeds with k = 16 and fails with k = 1 (start 13); labelled as a chosen, not typical, example.
- **Full results table collapsed** (Claude): the 15-row table is inside a `<details>` block to keep the README to about one page; the decision table, final test and baselines stay visible.
- **Timings file** (Claude): `results/timings.json` holds wall times copied from the run logs, so the times quoted in documents come from `results/`.

---

# Version 2 (branch `v2`)

Tag `v1.0` and every v1 result file stay unchanged. All v2 results go under `results/v2/`.

## Prediction (recorded before any v2 experiment, word for word)

[does flow matching beat the MLP? the nearest-neighbour baseline? which k is best?]

(Recorded exactly as given. It lists the questions but no answers; no answers were filled in for the user.)

## Rules fixed before running anything (user)

- **Starts**: development starts stay 0-299. New final starts: 20000-20499, used once. (v1's 10000-10499 are not reused.)
- **Decision rule**: at each noise level, apply the 5-point rule only if the best success is at least 30%. Otherwise report "no decision" and show max coverage.
- **Main policy**: the flow policy replaces the MLP as main policy only if its paired improvement on development starts has an interval above 0.
- **Step 1, bug check**: overfit the MLP on 5 training episodes; roll it out from those episodes' exact recorded starts (set with the v1 replay code) for k = 1 and k = 16; compare with replaying the recorded actions. If it mostly fails, check normalisation, observation history and chunk timing. Show the result to the user before continuing. If a bug is found, fix it and retrain the MLP first.
- **Step 2, flow matching**: same data, split, inputs, hidden layers and 3 seeds. Noise z, expert chunk a, t uniform in [0, 1], x = (1 - t) z + t a, predict a - z, with the same end-of-episode mask. Sample with 10 Euler steps. Sampling seeded by (training seed, environment seed, step). At most 3 tuning attempts.
- **Step 3**: MLP, flow and nearest neighbour on the same starts for all k and noise levels. Count plans and network passes separately. Time one evaluation first and report the total estimate.
- **Step 4**: self-review, freeze, tag `v2.0`, then run the final starts once with clean sensing: each policy at k = 1 and at its best development k.
- **Step 5**: update README and walkthrough; v1 and v2 side by side, including what failed. Say averaging is the cause only if the evidence supports it. Do not push or publish.

## v2 step 1: bug check (results/v2/bugcheck.json)

- **Recorded starts** (Claude): v1's replay state-setting moved, unchanged, into `validate.set_recorded_state`; `run_episode` takes an optional `start_obs`. v1 tests and validator still pass.
- **Overfit model** (Claude): same 5 training episodes and 15,000 steps as v1's overfit check; saved to results/v2/checkpoints/overfit5.pt and reused on reruns.
- **Finding 1 (data)**: replaying the recorded actions never succeeds on these 5 starts (mean max coverage 0.894). Over all 206 demos only 7 exceed 0.95 coverage (median 0.897); the dataset's own `next.success` is False in every frame. The success threshold lies above what almost all demonstrations reach.
- **Finding 2 (no bug found; corrected)**: offline, the overfit MLP's first action is 1.7-3.2 px from the recorded one on average. *Correction:* the first version of this line said the k = 1 state "stays within 5 px of the demo for the first 10 steps in all 5 episodes"; that was wrong (the reported data already showed episode 4 at 25 px by step 5). Measured on the pusher position, the closed-loop error first exceeds 5 px at step 4, 6, 8 and 10 in episodes 4, 2, 0 and 1, and stays below 5 px for steps 0-20 in episode 3 (results/v2/bugcheck.json, `k1_pusher_trace`). At that first step the keypoints still match the recording exactly (block not yet touched), the model's action on the *recorded* input is close (episode 4: (177.8, 238.2) vs recorded (179, 233); episode 1: (48.2, 361.4) vs (47, 364)), but in closed loop a small pusher offset produces a larger action offset, which grows: compounding error, not a code bug. The first observation is repeated the same way in training (`make_samples`: prev = current = o0 at t = 0, checked) and rollout (`prev_seen = seen` at t = 0). The MLP was not retrained.
- **Finding 3**: on the memorised episodes k = 16 beats k = 1 (2 vs 0 successes; mean max coverage 0.810 vs 0.517; replay 0.894).

## v2 checks A-C (before step 2; results/v2/bugcheck.json)

- **A** (Claude): see corrected Finding 2. No bug.
- **B, recorded reward** (Claude): `next.reward` is `clip(coverage / 0.95, 0, 1)` (median ratio reward / replayed coverage = 1.0526 = 1 / 0.95; mean gap 0.0006 over 25,650 frames), not coverage. Mismatches: (1) in 204 of 206 episodes the last frame's reward repeats the previous frame's value (mean gap 0.00016), so the effect of the final recorded action is never stored; (2) all 49 other frames off by more than 0.01 are in episode 50, whose replay drifts 15 px. All 7 demos whose replay exceeds 0.95 cross it on their final action, which is why the dataset records no success.
- **C, replay holding the last action to step 300** (Claude): 54 of 206 demos exceed 0.95 (median max coverage 0.927), against 7 when the replay stops at the recording's end. The demos end while the pusher is still moving towards its last target.
- **Withdrawn claim** (user): an earlier chat message said no policy was likely to reach 30% success. Withdrawn: LeRobot reports 71.0% for a larger keypoint model with longer training, and check C shows the demos' own actions reach 0.95 in 54 of 206 starts when allowed to finish.

## v2 rules added before flow training (user)

- The success definition and the 30% rule stay as written.
- **Secondary rule**: at each noise level, choose the largest k whose mean max coverage is within 0.05 of the best; report the paired interval; label it secondary. Note: v1 coverage results had already been seen when this rule was set.

## v2 predictions (recorded before flow training, word for word)

1. Flow vs MLP: [better / same / worse]
2. Flow vs nearest-neighbour: [better / same / worse]
3. Best k for flow with clean sensing: [1 / 2 / 4 / 8 / 16]

(Recorded exactly as given: the options are listed but none was chosen; no choice was filled in for the user.)

## v2 step 2: flow matching

- **Main-policy comparison** (Claude, fixed before any flow result): "paired improvement" = flow minus MLP success averaged over all 15 settings (5 k x 3 noise), per start, seeds averaged, bootstrap over starts; flow replaces the MLP only if the 95% interval lies above 0. Rejected comparing each at its own best k, because picking the best k on the same starts biases the comparison.
- **Flow network** (Claude): the same 3 hidden layers of 512 with GELU; inputs = 36 observation numbers + the noisy chunk (32) + t (1); output = velocity (32). Time enters by concatenation, the simplest choice.
- **Flow training** (Claude): starts from the MLP's settings (AdamW, lr 1e-3 cosine, batch 256, 20,000 steps, seeds 0-2), in a separate `flow.train` config block so flow tuning cannot change the MLP.
- **MLP** (Claude): no bug was found in step 1, so v2 uses v1's three MLP checkpoints unchanged.
- **Sampling** (Claude): z drawn with numpy from a generator seeded by (training seed, environment seed, step); 10 Euler steps from t = 0 to 1; final actions clipped to 0..512.
- **Flow overfit check** (Claude): 5 episodes, 15,000 steps: loss 1.21 -> 0.039; sampled chunks 7.6-12.3 px from the recorded actions on average (MLP: 1.7-3.4 px). Accepted as a working implementation (results/v2/flow_overfit.json).
- **Plans and passes** (Claude): `model_calls` counts plans; the new `network_passes` counts forward passes (MLP 1 per plan, flow 10, nearest neighbour, hold and random 0).
- **Nearest neighbour** (Claude): no training seed, so it runs once per setting (recorded as training seed 0).
- **Seeds** (Claude): v1's final seeds 10000-10499 are now refused even with `--final`.
- **Flow tuning rule** (Claude): same as v1: dev starts, clean, success averaged over all 5 k and 3 seeds.
- **Flow tuning attempt 0** (Claude): MLP settings, 20,000 steps: mean success 0.0084, mean max coverage 0.4672 (MLP v1 attempt 0: 0.0633, 0.4540). Validation flow loss was still falling at the end (about 0.094 -> 0.091 over the last 5,000 steps).
- **Flow tuning attempt 1** (Claude): 20,000 -> 60,000 steps (only change), because validation loss was still falling.
  Result: mean success 0.0967, mean max coverage 0.7267 (best k = 4: 0.1267, 0.7773). Kept.
- **Flow tuning attempt 2** (Claude): 60,000 -> 150,000 steps (only change), because longer training helped strongly in attempt 1. This is the last allowed attempt.
  Result: mean success 0.2147, mean max coverage 0.7713 (k = 2: 0.2822; k = 4: 0.2811, coverage 0.8068). Kept: the final flow policy is attempt 2 (150,000 steps). Validation flow loss rose (about 0.088 -> 0.100) while success rose, the same mismatch v1 saw for the MLP.
- **Training-length fairness** (Claude, a limit): flow trains 150,000 steps, the MLP 20,000. The MLP was tried at 60,000 in v1 (no gain: 0.0558 vs 0.0633) but never at 150,000, so part of the gap may be training length. Reported in the README.
- **Flow checkpoints in git** (Claude): the three final flow checkpoints are committed, as for the MLP; tuning copies stay ignored.

## v2 step 3: experiment (results/v2/experiment, summary.csv, decision.json)

- **Timing** (Claude): estimated 12-15 min from one timed evaluation per policy (results/v2/timing_one_eval.json); the 105 settings took 1,123 s (18.7 min; results/v2/timings.json). The estimate was too low.
- **MLP consistency** (Claude): the v2 MLP rows are identical to v1's 13,500 rows, so the v2 code changes did not alter the v1 policy's behaviour.
- **Main policy** (rule): flow - MLP success over all 15 settings = +7.0 points [6.4, 7.7]: interval above 0, so flow replaces the MLP as main policy.
- **Primary rule** (rule): "no decision" for flow and MLP at every noise level (best success below 30%). Nearest neighbour passes the gate only with noise (5 px: best 43.3%; 10 px: 33.3%).

## v2 step 4: self-review

- **Leakage / seeds**: v2 tuning and experiment use dev seeds 0-299 only; no final start used before the tag. Flow and MLP share the same training-only scaling (identical normaliser in both checkpoints).
- **Provenance**: experiment CSVs record `88f4613-dirty`; the only change was report.py (write-up code). Evaluation code identical.
- **Surprise checked: nearest neighbour does better with noise** (clean k = 1: 17.0%; 5 px: 41.7%). Hypothesis tested before accepting it (results/v2/nn_noise_check.json, 60 dev starts, k = 1): clean, 46 of 49 nearest-neighbour failures are "stuck" (pusher moves < 5 px in total over the last 50 steps); with 5 px noise only 4 are, and successes double (11 -> 23). Flow is never stuck (it samples fresh noise every plan). This is consistent with noise acting as random exploration that un-sticks a deterministic lookup policy (wording softened in v2.1: see the MLP counterexample below); it is not a bug, and nearest neighbour's noisy success must not be read as robustness to noise.
- **Averaging**: no experiment here isolates mode averaging. Evidence against it being the whole story: the MLP fails at k = 1 even on 5 memorised demos, through closed-loop feedback (bug check A); and flow's success depended strongly on training length (0.8% -> 21.5%). The write-up must not name averaging as the cause.
- **Fairness**: flow 150,000 training steps vs MLP 20,000 (MLP never tried at 150,000).
- Nothing found needed a rerun.

## v2 step 4: final test (results/v2/final, run once after tagging v2.0)

- Starts 20000-20499, clean, each policy at k = 1 and at its best clean dev k (flow 2, MLP 8, nearest neighbour 16). Took 351 s. The CSVs record `9df0c76-dirty`: the only uncommitted change was report.py (write-up code); the evaluation code is the tagged v2.0.

## v2 step 5: write-up

- **README** (Claude): v2 is the main story; v1 is kept side by side (generated table) and in a collapsed section with its figure, tables and GIF. It lists everything that failed in both versions. It is longer than v1's one page because the side-by-side comparison and failure list were requested.
- **Averaging** (Claude): the walkthrough's v1 text named mode averaging as the MLP's problem in three places; rewritten, because no experiment isolates it (see v2 self-review).
- **v2 figure** (Claude): 2 x 3 panels (success and max coverage x noise level), policies in the first three categorical colours with markers; the first version clipped nearest neighbour's noisy success through a shared y-axis and was fixed.
- **Not pushed or published** (user rule).

---

# Version 2.1 (branch `v2.1`)

Tags `v1.0`, `v2.0` and their results stay unchanged; v2.1 results go under `results/v21/`. Only development starts 0-299 are used; no final-test start is run again. **The v2 results had already been seen when these rules were written.**

## Rules for step 1: fairness control (user, written before running)

- Train the MLP for 150,000 steps, training seeds 0, 1, 2, matching flow's v2 training: same data, split, batch size (256), optimiser (AdamW, weight decay 0.01) and learning rate (1e-3), cosine decay stretched over all 150,000 steps. Final checkpoint, not the best. No tuning afterwards.
- Evaluate k in {1, 2, 4, 8, 16}, clean sensing, dev starts 0-299.
- One table: original MLP (20,000 steps), 150,000-step MLP, flow, nearest neighbour; success, mean max coverage, each training seed.
- Paired difference flow - 150,000-step MLP, at each policy's own best k and at every matching k; bootstrap over starts (training seeds averaged per start), 95% intervals.
- Conclusion from the interval at each policy's best k: (a) above 0: "flow wins with equal training steps"; (b) includes 0: "no clear difference with equal training steps"; (c) below 0: "the MLP wins with equal training steps". Also report how much of the original gap closed: (gap with the 20,000-step MLP - gap with the 150,000-step MLP) / gap with the 20,000-step MLP, gaps measured at each policy's best clean dev k. Wording: "equal training steps", never "equal compute" (flow uses 10 network passes per plan).
- **Best k** (Claude): the k with the highest mean success, clean, dev starts (ties to the smaller k), the same definition as v2. Picking it on the same starts that are then compared favours both policies equally, but makes the intervals slightly optimistic.

## Differences between the MLP and flow training setups (Claude, read from train.py before training)

Shared: `train()` function, data, split (186/20), training-only scaling, seeds 0-2, AdamW (weight decay 0.01), learning rate 1e-3 with cosine decay to 0 over the run's steps, batch 256, final checkpoint. Neither uses weight averaging (EMA), warm-up, gradient clipping, dropout or augmentation. Differences: (1) loss and target, inherent to the method; (2) flow's network has 69 inputs instead of 36, so 577,568 vs 560,672 parameters; (3) flow draws its noise z and time t from the same random generator as the batch indices, so its minibatch order differs from an MLP with the same seed; (4) GPU training is not bit-reproducible for either.

## Rules for step 2: stuck episodes (written before counting)

- **Definition of "stuck"** (Claude): an episode is stuck if it does not succeed and the pusher moves less than 5 px in total over its last 50 steps (sum of the step-to-step distances of the true pusher position). This is the v2 nn_noise_check definition, applied to every episode.
- Counted for the 150,000-step MLP, flow and nearest neighbour, every k, noise 0 and 5 px, 300 dev starts. Saved v2 rows hold no trajectories, so these settings are rerun with the motion recorded in each row; flow and nearest neighbour rows must match v2's exactly in every other column.
- Report: share of stuck episodes among all episodes. Association with poor results at k = 1 is described, not called a cause, unless an experiment isolates it.

## Step 3 note (Claude)

- In v2 the primary rule was already applied to nearest neighbour at 5 px: best k = 16 at 43.3% (not 41.7%, which is k = 1 and k = 8), and the rule chose k = 16 (results/v2/decision.json). v2.1 restates this with the stuck-episode caveat.

## v2.1 results and corrections (results/v21/analysis.json)

- **Timing** (Claude): training estimate 8-11 min, actual 418 s; evaluation estimate 12-15 min, actual 746 s (results/v21/timings.json).
- **Reproducibility check**: rerun flow and nearest-neighbour rows equal v2's in every shared column.
- **Step 1 conclusion** (rule): a) flow wins with equal training steps: flow (k = 2) - 150,000-step MLP (k = 4) = +19.2 points [15.7, 22.8]. The 150,000-step MLP did worse than the 20,000-step MLP at every k, so the original gap (16.8 points) grew instead of closing.
- **Correction of a v2 claim**: "part of the flow-MLP gap may be training length" (v2 DECISIONS, README, walkthrough) is contradicted: equal training steps widened the gap.
- **Correction of a v2 claim**: "Flow is never stuck" (v2 self-review) was measured on 60 starts at k = 1 only; over all v2.1 settings flow is stuck in 1 of 900 clean episodes at k = 8, and in none of the others.
- **Step 2** (Claude): stuck does not go together with poor results at k = 1 across policies (clean: nearest neighbour 81.3% stuck, 17.0% success; flow 0.0%, 20.0%; 150k MLP 56.7%, 0.8%); correlation across all settings is about 0. Not claimed as a cause.
- **New observation** (Claude): the 150,000-step MLP's success with 5 px noise is at most 0.9% at any k (20,000-step MLP: up to 6.4%).
- **Step 3** (Claude): held-out paired intervals computed from saved v2 final rows; nearest neighbour (k = 16) beat flow (k = 2) by 5.3 points [0.8, 10.0]. The primary rule had already been applied to nearest neighbour at 5 px in v2 (best 43.3% at k = 16, chosen k = 16).
- **README** (user rule): cut to one page; v1 and v2 detail moved to docs/v1.md and docs/v2.md, v2.1 detail in docs/v21.md.
- **Self-review** (Claude): v1 and v2 result files unchanged (no diff against branches `main` and `v2` outside results/v21); v2.1 rows use starts 0-299 only (21,000 episodes); all 27 tests pass; every number in README, docs/v21.md and walkthrough part 3 checked against results/v21/analysis.json, results/v2/ and results/v21/timings.json.
- **Wording** (user): every claim that nearest neighbour's gain under noise "comes mainly from" breaking stuck loops now says it "is consistent with" it, with the counterexample: for the 150,000-step MLP at k = 1, noise cut the stuck share from 56.7% to 0.9%, yet its success stayed below 1% (0.8% -> 0.3%) (results/v21/analysis.json).
