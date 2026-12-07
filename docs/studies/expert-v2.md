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
