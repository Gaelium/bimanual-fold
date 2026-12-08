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
- **The pinch rule breaks under randomization.** Decision 048's exercise (noise and servo error off) kept the rule in 43 of 43 arm steps under decision 051's lift-off reading; here about half of the arm steps break it, mostly by the tips touching the table at the place (section 5).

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
