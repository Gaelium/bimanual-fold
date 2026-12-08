# Expert v2: expert v1's planner given to arms that can do each grasp, full arms, training cloth

Phase D. Spec 8: the expert "must reach ≥ 90% Tier-1 success in full-arm sim before any student training". Expert v1 (decision 042) folds 194 of 200 with floating grippers, but through the full-arm executor (decision 045) it is out of reach at step 1 in every episode: decision 028's arm assignment sends the far arm to the far hem corner, 0.51–0.66 m from its base. This item builds expert v2 in full-arm sim on the training cloth `emp256_m0.5_2k_mu_mem256`, with the executor touch-ups it needs, decision 043's stretch flag, the hidden-pick rate (Connor's answer 3), and a pre-registered gate protocol. Decision [051](../decisions/051-expert-v2.md).

Code: `training/expert/planner_v2.py` (the planner), `training/expert/run_v2.py` (runs, the protocol's chunks and its reading), `training/expert/visibility.py` (hidden picks), `training/executor/servo.py` (servo tracking error); executor touch-ups in `training/executor/pinch.py`, `motion.py`, `episode.py`, `run.py` and `training/kinematics/collision.py`; decision 043's rule is `training/student/stretch_rule.py` (PR #40's file, byte for byte). Tests: `tests/test_executor_touchups.py`, `tests/test_expert_v2.py`, `tests/test_student_stretch_rule.py`.

## 1. Development protocol (committed before the first development episode)

This section was committed before any expert v2 episode was simulated. Results are in later sections.

### 1.1 Seeds

- **Development: 1000–1049 only** (the brief's set; decision 042's development seeds). `run_v2.py dev` refuses any other seed before anything runs. These seeds say nothing about fresh starts: v1 was tuned on them and v2 is developed on them.
- **Never used here:** Gate B's paired seeds 20000–21999, v1's confirmation seeds 7000–7199 (`training.executor.run.check_seeds`), every reserved held-out seed, and the gate protocol's seeds (section 2), which no development run reads.

### 1.2 What a candidate is

A candidate is a code commit plus its `PlannerConfig` and `V2Config` (both written into every registry line). The first candidate is v2 as committed with this section (`v2_planner_config()`, `V2Config()`). A later candidate is made only from what an earlier candidate's development episodes show (failure modes, plans, clips), and is recorded with its reason. At most three candidates (compute: about 2 hours per 50-seed run on 10 processes).

### 1.3 Condition

Development runs use **randomization on** (section 2's gated condition: material and table friction, grasp miss and slip, servo tracking error). A candidate may also be run with randomization off, for diagnosis only.

### 1.4 Selection rule (fixed now)

The frozen candidate is the one with the **most Tier-1 successes on seeds 1000–1049 with randomization on**. Ties: the fewer mean steps; then the earlier candidate. A candidate with a decision 043 stop is not chosen. Smoke runs (at most three seeds, `--no-record`) check the pipeline and are not candidates' results. The chosen candidate's commit and configs go into the gate protocol (section 2) before any gate episode runs.

### 1.5 Deviation before the first candidate ran (written before it ran)

Section 1.2 named v2 as committed with this section (`8d0458a`) the first candidate. Before any development run, the two-seed smoke (seeds 1000–1001, randomization on, unrecorded, as section 1.4 allows) found two faults and two costs, and the first candidate is v2 after their fixes, not `8d0458a`:

- **Faults.** (a) Each arm's reasons in the planner's log were copied from the previous arm when the reach prefilter refused (a log fault; no plan changed). (b) The search asked the executor's full plan for every yaw at the first place before pulling the place in, so its 24 plans were spent on two places: the hem's places (about 0.41 m from each base) were never pulled into reach, and seed 1000's hem fold, its corrections and seed 1001's were refused.
- **Costs.** Seed 1000 asked 432 full plans, most of them the same grasp again for a later fold or correction on the same cloth; seed 1001 ran 9 steps in 4,047 s (physics: 200 s simulated at 0.05 of real time), so a ten-seed chunk is about an hour.
- **Changes** (tests first): the executor's grasp-pose search per yaw first and only the yaws with a pick pose (at most 6) go on; only places with a place-and-rise pose (`Executor.place_poses`, new) are asked for a full plan (at most 16 per grasp and arm); one cloth state asks each grasp once; and when the executor cannot follow the carry at v1's lift (0.8 × half the pick-place distance, 0.2 m over a hem fold), the same step is asked at 0.5, then 0.3 (the smoke's left hem corner failed at the carry for every yaw it reached).
- What the smoke showed that no planner change touches is in section 3.

### 1.6 Candidate 2, and a second deviation (written before candidate 2 ran)

- **Candidate 2** is candidate 1 with `V2Config(place_rise_first=True)`: the executor keeps only place poses whose rise has a top (`Executor.place_rise_first`, off by default, new). Why (from candidate 1's first chunk, `20261207-190623-D-expert2-dev`, seeds 1000–1009): every one of its side folds stalled with 10–19% of the cloth still past the line, and the planner's log names the side folds' lower grasps refused for want of a place-and-rise pose at every pulled place and yaw it tried (24–30 per grasp), or for the upper post's margin at the pick. An unregistered IK probe (one process, under two minutes) found the executor's first two place poses at the left side fold's band places on the hem row ((0 to −0.085, −0.26) m, five yaws) with no rise top in 18 of 20 cases (one had one of its two, one had both), and two poses with one in 20 of 20 when the executor looks past them; at the corner itself ((−0.2, −0.26) m) it found no pick pose at those five yaws.
- **Deviation from section 1.4, for compute:** a 50-seed development run is about five hours of the shared machine (an episode is 37–55 min). Candidate 2 runs on seeds 1000–1019 (two chunks) only, and the selection compares candidates on the seeds both ran (1000–1019), with section 1.4's tie rules. Candidate 1's run continues to 1049 as started.
- **A diagnostic, not a candidate:** the selected candidate on seeds 1000–1009 with the upper post's margin at 3.5 mm (`run_v2.py dev --post-margin-m 0.0035`), for Connor's question on the margin (decision 051). It cannot be selected or frozen, and the gate runs at 5 mm.

### 1.7 Candidate 3 (written before candidate 3 ran)

- **Candidate 3** is candidate 2 with `V2Config(paired_sides=True)`: the two side folds as one fold of two lines, each side with its own arm in the same step, checked from park as the hem's two arms are, else the grasp with the larger score alone (`planner_v2.py`, item 2). Why (candidate 1's first chunk): the side folds took 60 of its 108 steps, one grasp per step, and 5 of the 10 episodes ended at the 12-step limit with the hem fold or the corrections still to do. Run on seeds 1000–1019 as candidate 2 (section 1.6), compared on those seeds by section 1.4's rule. This is the last candidate (section 1.2).
- Decision 043's ledger: each candidate's chunks run in their own worktree and merge the other candidates' registry lines before each chunk, so a chunk's cumulative count may miss a chunk of another candidate that ran at the same time; the cumulative counts in section 3 are read again from every line.

## 2. Gate protocol (pre-registered; committed with `experiments/expert_v2_gate_protocol.json` before any gate episode)

This section was committed before the first development run; the protocol file, which adds the frozen commit and the chosen candidate's configs (section 1.4), is committed after the development runs and before any gate episode. Nothing here changes after a gate episode runs.

### 2.1 What it measures

Spec 8's bar: the expert "must reach ≥ 90% Tier-1 success in full-arm sim before any student training". **Measured here on this protocol only**: expert v2 at the frozen commit, both rig-cloth arms through the full-arm executor (decision 045, Connor's pinch rule under answer A with decision 051's lift-off reading, the upper post at decision 006's 5 mm), the training cloth `emp256_m0.5_2k_mu_mem256`, spec 1's Tier-1 metric as `training/eval/fold_metric.py` computes it (IoU ≥ 0.70 with the target, area ≤ 40% of the flat shirt, every vertex on the table, ≤ 12 steps; layering is not part of it).

### 2.2 Seeds

**9000–9049** (50 training-range seeds), fixed now. Why these: no registry line on any branch uses any of them (the seeds every branch's registry names, merged into spans: 0–200, 777, 1000–1128, 4500–4501, 5000–5112, 6000–6050, 7000–7200, 12345, 20000–22000, 35000–35005, and spans above 330,000,000), no document or branch names them, they are inside the training range (decision 001's `training_range`, far below the reserved range), and they are not Gate B's 20000–21999 or v1's confirmation 7000–7199. No development run reads them (`run_v2.py dev` takes 1000–1049 only). Why 50: compute (section 2.5); at N = 50 the 95% Wilson interval at 45 of 50 is 0.786–0.957.

**Not decision 001's validation set.** Decision 001 and `experiments.md` freeze the expert-bound check on the `validation` set (500 seeds). The brief gives this protocol fresh training-range seeds; the validation-set check is not run here, and is raised with Connor (decision 051).

### 2.3 Conditions

- **"on" (the gated condition): spec 8's randomization as it applies to a privileged expert.** Shirt size and proportions (the seed's garment: `sf.seeded_garment`, size ×0.9–1.1 and decision 027's proportions), start pose and wrinkles (the seed's: decision 020's Tier-1 zone, decision 027's wrinkles and tucks), material and cloth-on-table friction (`gate_b.sample_material`, decision 026's ranges), grasp miss and slip (`sf.sample_noise`, `training/cloth/grasp.py`'s PRIOR ranges, as v1's runs draw them), and servo tracking error (`training/executor/servo.py`: decision 035's PRIOR ranges per joint, gain ×0.5–1.5, speed cap 0.8–1.9 rad/s, deadband 1–6 mrad). Camera and lighting randomization do not apply: the expert reads the cloth's vertices (decision 042).
- **"off" (reported, decides nothing): the same seeds with randomization off.** Read here as: nominal material and table friction, nominal servos, no miss or slip; the seed's garment, size, proportions, tuck, wrinkles and start pose stay (with those also nominal every seed would be the same episode).

### 2.4 Reading

- **PASS** iff at least **45 of the 50** "on" episodes are Tier-1 successes (≥ 0.90 on the point estimate, spec 8's bar as written; the Wilson interval is reported beside it), every protocol seed ran exactly once, every chunk's registry line is clean, and every chunk ran the frozen code (`run_v2.py score` checks all four). Otherwise **FAIL**. The "off" condition is reported with the same reading and decides nothing.
- **Stopping once FAIL is settled.** The "on" chunks run in order (9000–9009 first). After each, if more than 5 "on" episodes have failed, 45 of 50 is out of reach: the "on" condition stops there with **FAIL**, and the "off" condition runs the same chunks and no others. Every number is then reported over the seeds run, marked curtailed. Why: a chunk is about an hour of the shared machine (section 1.5), and the verdict is the same either way. `run_v2.py score` accepts a stopped reading only on whole first chunks and, for "on", only where FAIL was settled at the last chunk run and not before.
- Decision 043's 1% stop, as decision 043 states it, halts the protocol: no further chunk starts, the stop is reported, and the protocol is unmeasured until Connor answers.
- Never tuned on, re-run or replaced: a chunk that spans a Mac sleep (`pmset -g log`) is re-run as the same chunk (a timed run), recorded as superseding the first; nothing else is re-run.
- Reported beside the verdict: failure modes (`failure_reasons`, the step labels, infeasible reports), steps, the hidden-pick rate per step and per episode (decision 008's left camera; not gated), S3's counts per episode (arm-table, arm-arm, self-contact, pinch-rule kinds; not gated here: S3 is measured on evaluation episodes of the policy), and decision 043's flag and unstable counts per chunk, per condition and cumulatively.

### 2.5 Running it

Up to ten chunks (five per condition, ten seeds each, ten processes; fewer under section 2.4's stop), "on" first, each under its own heavy-job lock hold with 45 s between holds, each chunk's registry line committed before the next starts, from a clean worktree whose code is the frozen commit (`run_v2.py gate` refuses otherwise). About 230–290 s wall per full-arm step on one process; a chunk is its longest episode, about 25–50 min.

## 3. Development results

Every development run: training seeds in 1000–1049, randomization on, 10 processes under the heavy-job lock and memguard, a clean worktree per candidate (registry lines `dirty: false`), AC power at start and end, no sleep or wake in `pmset -g log` during any run. Tables from `figures/expert_v2.py` (raw logs in `../bimanual-fold-raw/runs/<run_id>/`).

### 3.1 What the smoke showed that no planner change touches

- **Episodes are long.** An episode is 31–61 min on one process (physics at 0.05–0.11 of real time; 39–92 s of it planning), so a ten-seed chunk, which ends with its longest episode, is 50–73 min of the shared machine: over the 45-minute hold the brief asks for, which a chunk cannot be split below without fewer than ten processes.
- **Decision 045's `failure` names the first miss or slip of an episode, not why it failed.** Both smoke seeds were `slip`; of candidate 1's first 20 episodes, 9 were `miss` or `slip` while every one of them ran to the planner's end (the step limit or the corrections' stop). Decision 051's failure mode (`run_v2.failure_mode`: a crash, the executor's refusal, the step limit, the first band fold the planner gave up, else the metric's failed parts) is reported beside it.
- **The pinch rule breaks in the expert's steps.** Decision 048's exercise (v1's hem grasps carried 8 cm inward, noise off) kept the rule in 43 of 43 arm steps under decision 051's lift-off reading; in the expert's episodes over half of the arm steps break it, with randomization on and off alike, mostly by a tip touching the table at the place (section 5).

### 3.2 The three candidates on seeds 1000–1019

| | Candidate 1 (`3746ff4`, `V2Config()`) | Candidate 2 (`db9f128`, `place_rise_first`) | Candidate 3 (`a017340`, `place_rise_first`, `paired_sides`) |
| --- | --- | --- | --- |
| Runs | `20261207-190623-D-expert2-dev`, `20261207-210038-D-expert2-dev` | `20261207-230011-D-expert2-dev`, `20261208-022346-D-expert2-dev` | `20261207-220046-D-expert2-dev`, `20261208-012338-D-expert2-dev` |
| Tier-1 successes | **0 of 20** (Wilson 0–0.161) | **0 of 20** | **0 of 20** |
| IoU, mean (range) | 0.504 (0.409–0.601) | 0.548 (0.464–0.631) | 0.543 (0.434–0.618) |
| Area ≤ 40% | 9 of 20 (mean 0.416) | 13 of 20 (0.379) | 15 of 20 (0.383) |
| Steps, mean | 11.1 | 10.75 | **8.1** |
| Failure modes | step limit 10; unfinished left side 7, right side 2; IoU 1 | IoU 9, IoU and area 4; step limit 7 | IoU 13, IoU and area 5; step limit 1; hem unreached 1 |
| Steps per fold | left 65, right 63, hem 72, corrections 22 | left 80, right 78, hem 38, corrections 19 | sides (paired) 80, hem 45, corrections 37 |
| Grasps (arm steps): missed, slipped; vertices held, mean | 40, 40 of 254; 2.17 | 34, 40 of 243; 2.24 | 34, 38 of 228; 2.19 |
| Planner's refusals in folds it gave up | place 1,262, pick 465, post margin 176, reach 90 | none given up | carry 128, post margin 48 |
| Decision 043 | 0 flagged, 0 unstable | 0, 0 | 0, 0 |

What they show:

- **Candidate 1:** the planner gave up a side fold in 9 of 20 episodes: for the grasps it asked, the executor found no place it could rise from (its first two place poses had no rise top), no pick pose at that yaw, or the upper post's 5 mm margin refused the pick. Ten more ran out of steps: the side folds took 128 of the 222 steps. A side fold ended with 6–25% of its cloth past the line (median 15%).
- **Candidate 2:** with the executor passing over place poses it cannot rise from, no fold was given up for want of a plan; IoU rose by 0.044 on the mean. The side folds still stall: after their four attempts a side had 1–21% of its cloth past the line (median 10.5%), so the corrections' stop or the step limit ends the episode.
- **Candidate 3:** pairing the sides cut the steps to 8.1 on the mean but not the residue: each side still gets one pinch per step and four attempts. Its first paired step ran one arm in 18 of 20 episodes (the two carries meet: arm-arm in the carry); its later paired steps ran both arms in 38 of 60. The pair ended with 11–39% of the cloth past either side line (median 27%). The corrections then stop after one that does not raise the IoU (v1's rule), with steps to spare.
- **Why a side fold stalls:** a side fold starts with about 25% of the cloth past its line. One pinch moves 7–8% of the cloth back on a side's first grasp (candidates 1 and 2: 0.072 and 0.077 of the vertices on the mean) and 3.5–4% per grasp over all (0.035 and 0.038). v1's two floating grippers on the two ends of a side moved 19% on the first step and 15% per step over all, with randomized material and grasp noise on (`20261206-111501-D-expert-confirm`, 623 side-fold steps). The pinch holds as much cloth as v1's (2.2 vertices on the mean against 2.8): it is the one grasp per side, not the grasp, that folds less.

### 3.3 Selection (section 1.4's rule, with section 1.6's seeds)

All three candidates have 0 successes on 1000–1019; no candidate has a decision 043 stop. The tie goes to the fewer mean steps: **candidate 3** (8.1, against 10.75 and 11.1). Its commit (`a017340`) and configs (`v2_planner_config()`, `V2Config(place_rise_first=True, paired_sides=True)`, as its registry lines record them) are the gate protocol's.

### 3.4 Candidate 1 on the rest of the development seeds

Candidate 1's run went on to 1049 as started (section 1.6): `20261208-001104-D-expert2-dev`, `20261208-032829-D-expert2-dev`, `20261208-065231-D-expert2-dev` (seeds 1020–1049, 3,458–4,349 s per chunk). **0 of 30** (IoU 0.496 on the mean, 0.257–0.614), so **0 of 50 over 1000–1049** (Wilson 0–0.071). Over the 50: the step limit 23, a side fold given up 23 (left 18, right 5), IoU 3, the hem fold never reached 1; 10.7 steps on the mean.

### 3.5 The 3.5 mm diagnostic (not a candidate)

Candidate 3 on seeds 1000–1009 with the executor's upper-post margin at 3.5 mm instead of 5 mm (`20261208-053503-D-expert2-diag-margin35`, `run_v2.py dev --post-margin-m 0.0035`; its registry line says so), against candidate 3's own first chunk at 5 mm (`20261207-220046-D-expert2-dev`), same seeds and randomization:

| | 5 mm | 3.5 mm |
| --- | --- | --- |
| Tier-1 successes | 0 of 10 | 0 of 10 |
| IoU, mean (range) | 0.534 (0.434–0.618) | 0.556 (0.446–0.619) |
| Area ≤ 40% | 7 of 10 | 9 of 10 |
| Grasp tilts run (90° / 85° / 80° / lower) | 0 / 0 / 96 / 23 | 72 / 12 / 7 / 18 |
| Vertices held per grasp, mean | 2.29 | 2.97 |
| The post's refusals in the grasps the planner asked | 331 | 0 |
| The pair's cloth past the side lines at its end, median | 28% | 22% |
| Arm steps breaking the pinch rule | 56 of 119 | 55 of 109 (depth over 3 mm: 1,689 violation steps against 2,572) |

At 3.5 mm the executor takes the top-down pinch in most grasps and each grasp holds about 30% more cloth, but the side folds still stall and no episode folds. The margin is not what keeps expert v2 under the bar; it is Connor's question all the same (decision 051), and the gate ran at 5 mm.

## 4. The gate (section 2's protocol, run once)

`experiments/expert_v2_gate_protocol.json` was committed at `cc10ba2` (8 Dec 03:15; `258b5be` on the gate's run branch, reachable from `run/20261208-043634-D-expert2-gate-on`; hashes in this study are the branch's before its rebases onto PR #40's and PR #41's merges) and pushed with the branch before the first gate episode (04:36): frozen commit `a017340` (candidate 3), its configs, seeds 9000–9049. Every gate chunk ran from `runs/expert-v2-gate` (`a017340`, the protocol file, and merges of the development runs' registry lines; `run_v2.py gate` checked the tree clean and the code the frozen commit's before each chunk).

- **"on" (gated), chunk 0, seeds 9000–9009** (`20261208-043634-D-expert2-gate-on`, 3,504 s, AC power at start and end, no sleep or wake): **0 of 10** Tier-1 successes (Wilson 0–0.278). More than 5 "on" episodes had failed after the first chunk, so 45 of 50 was out of reach and the "on" condition stopped there, as section 2.4 fixed before the run. IoU 0.566 on the mean (0.428–0.647), area ≤ 40% in 6 of 10; 7.2 steps on the mean (at most 9): every episode ended on the corrections' stop (9) or their limit (1) with steps to spare. Failure modes: IoU 6, IoU and area 4.
- **"off" (reported), chunk 0, the same seeds:** `20261208-080850-D-expert2-gate-off` (3,260 s, AC power, no sleep or wake): **1 of 10** (seed 9006: IoU 0.729, area 0.285, 8 steps; Wilson 0.018–0.404). IoU 0.601 on the mean (0.525–0.729), area ≤ 40% in all 10; 7.6 steps (at most 9); no miss or slip. The nine failures are all IoU: the pair ended with 18–35% of the cloth past the side lines and the hem fold within 2% in 8 of 9. Seed 9006 with randomization on folded to IoU 0.647 (`20261208-043634-D-expert2-gate-on`).
- **Verdict: FAIL** (curtailed: 10 of the 50 protocol seeds run per condition). `run_v2.py score` read both from the registry (`20261208-113427-D-gate-expert-v2-on`: kind `eval`, gate `D-expert-v2-protocol`, verdict FAIL, curtailed, no problems; `20261208-113429-D-gate-expert-v2-off`: reported, no verdict): every chunk line clean and on the frozen code, each protocol seed run once. Spec 8's bar is not met, and by section 2.4 nothing here is re-run or tuned on these seeds. The reading was first recorded at 09:04 from the gate's run branch as `20261208-090409-D-expert2-score-on` and `20261208-090428-D-expert2-score-off`; those two lines were taken out of this branch before reaching main, because expert v1's `tests/test_expert.py` reads every `-D-expert` line as v1's (training cloth, no gate), which a gate line cannot meet and this item may not edit. Recorded again at 11:34 from this branch's clean head (`run_v2.py score` now names its lines `-D-gate-expert-v2-<condition>` with the cloth in their config, test first): the same chunks, the same reading. The first two stay in the history of `run/20261208-091752-D-expert2-render`.

**Clips** (`run_v2.py render`: the recorded episode re-run at the frozen commit, from the gate's run branch, and rendered natively from decision 045's two arm views, every 6th physics step at 33.3 frames per second; both reproduced their recorded episode):

- `media/clips/expert-v2-gate-on-9006-failure-{front,threequarter}.mp4` and `-final.png`, run `20261208-091752-D-expert2-render`: seed 9006 with randomization on, a failure. Four paired side steps (the left arm's first grasp and the right arm's fourth missed), the hem fold with both arms to IoU 0.661, then one correction across the right edge that lowered it to 0.647, and the corrections' stop. 6,189 frames per view (186 s).
- `media/clips/expert-v2-gate-off-9006-success-{front,threequarter}.mp4` and `-final.png`, run `20261208-100541-D-expert2-render`: the same seed with randomization off, the gate's only success. Four paired side steps and four hem steps, IoU 0.729, area 0.285. 8,011 frames per view (240 s).

The four clips are 33–48 MB each (161 MB together, against 125 MB for every earlier clip in `media/clips/`): the episodes are three to four minutes of simulated time.

![Tier-1 successes per run with 95% Wilson intervals and spec 8's bar](expert-v2/success.png)

![Each run's failed episodes by failure mode](expert-v2/failure_modes.png)

Both figures and every table in sections 3–5 from `python figures/expert_v2.py --runs "<label>=<run>+<run>;..."` with the twelve runs above (one label per candidate, the diagnostic and each gate condition), from the raw logs.

## 5. Reported beside the verdict (not gated)

Over every expert v2 episode of this item (120: 100 development and diagnostic, 20 gate; the twelve runs of sections 3 and 4):

- **Decision 043:** 0 episodes flagged (final rest stretch ≥ 1.3), 0 unstable, no stop, in every chunk, in every logical run and over all 120. (Each candidate's worktree merged the others' registry lines before each chunk; the cumulative counts in some chunk blocks miss a chunk of another candidate that ran at the same time. Read again here from every line: 0 of 120.)
- **Hidden picks** (decision 008's left optical centre, a ray test on the mesh at the moment each step was planned; not gated): **17 of 1,397 grasps** (1.2%, Wilson 0.8–1.9%), in 17 of 1,144 steps and 17 of 120 episodes; left arm 4 of 665, right arm 13 of 732; side folds 6 of 785, hem 4 of 441, corrections 7 of 171. Gate: 1 of 101 ("on"), 0 of 110 ("off").
- **S3's counts** (not gated here: S3 is read on the policy's evaluation episodes): no arm–arm contact, no non-finger arm–table contact, no arm–platform contact, no joint over 60% of stall, in any episode. **Self-contact in 97 of 120 episodes**, every step of it one contact-only pair per arm, the lower wedge's outer face against the upper tip block, in the carry and the release: the jaw closed with nothing or almost nothing between the fingers (2 of the 10 "off" episodes, where no grasp misses; 8–10 of 10 in every chunk with miss and slip on). **The pinch rule is broken in 774 of 1,397 arm steps (119 of 120 episodes)**: a tip touching the table at the place (in the release), touching again while carrying, or pressing deeper than 3 mm at the pick (at most 4.0 mm). It is not the servo randomization: the gate's "off" chunk (nominal servos) breaks it in 74 of 110 arm steps (at the place 49, while carrying 47, depth 48), "on" in 70 of 101 (63, 51, 21). The plan check passed every one of these steps, and decision 048's exercise (v1's hem grasps carried 8 cm inward, noise off) had none at the place. Not traced here; raised with Connor (decision 051).

## 6. What this says, and what was not verified

- **What keeps expert v2 under the bar is the side folds, not feasibility.** From candidate 2 on, the executor plans a grasp for every side-fold attempt the planner makes; the hem fold, with both arms in most episodes, ends within v1's 2% redo fraction in 34 of the 44 episodes of candidates 2 and 3 and the gate's "on" chunk whose hem fold ran to its end. One pinch per side per step moves too little of a side across its line (section 3.2), so after four attempts the sides still overhang the target and the IoU stays at 0.43–0.65 with randomization on (0.525–0.729 off). Pairing the sides saves steps, the 3.5 mm post holds more cloth per grasp, and neither changes this.
- **v1's floating rate was never 90% under this randomization.** With grasp noise and randomized material v1 folds 135 of 200 with two floating grippers per side (decision 042, `20261206-111501-D-expert-confirm`). The bar under "on" asks more of a one-arm-per-side expert than v1's strategy gave with no arms at all.
- **What could, none of it tried here** (each is Connor's to choose, decision 051's question 1): a side-fold strategy for one arm (several grasps along a side's edge in one step, a drag of the edge, or a search over grasp sequences in the privileged sim); bases from which both arms reach a side (decision 007's placement is frozen); or a restated bar.
- **Not verified:** any of this on the real arms or cloth; whether the attachment grasp (2–3 vertices of a 2,000-vertex mesh in decision 031's jaw volume) holds as much as a real pinch of this cloth; the gate past its first chunk (the protocol's stop); "off" past the same chunk; the 3.5 mm post past ten seeds; why the tips touch the table at the place and press past 3 mm at the pick when the plan check passed (section 5); what the corrections would do with v1's stop rule relaxed; the hidden-pick reading against a rendered image (it is a ray test on the mesh).
