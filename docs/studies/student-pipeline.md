# Phase D's student pipeline: built and tested, not trained

Branch `training/student`, decision [050](../decisions/050-student-pipeline.md). Spec 8's student pipeline from the observation to Gate D's harness, and the data-budget plan of decision 036. **No student is trained**: spec 8's expert gate (≥ 90% Tier-1 success in full-arm sim) is not met (decision 045: expert v1 0/50 on the arms). Every training below is a software test that a network can learn a handful of samples, recorded as a test, never as a result.

## 1. What was built

| Part | Module | Tests |
| --- | --- | --- |
| Observation: the ZED Mini pair rendered with the arms parked, decision 034's frozen pipeline into the (2, 136, 168) grid, joint states, gripper feedback; the randomization (PROPOSED ranges) | `training/student/observation.py` | `tests/test_student_observation.py` (21, renders) |
| Spec 8's step as arrays (per arm act, pick, place, 32 yaw bins, pinch or scoop, lift; done) | `training/student/actions.py` | in `test_student_dataset.py` |
| Decision 043's rule: flag, exclusion, the 1% stop per run and cumulatively | `training/student/stretch_rule.py` | `tests/test_student_stretch_rule.py` (59) |
| The `bf-student-v1` dataset: per step the grid, joints, the expert's label, the action the step carried out and its outcome, policy 1's keypoint labels; training seeds only, decision 043 on write and read, LeRobot per-frame mapping | `training/student/dataset.py` | `tests/test_student_dataset.py` (52) |
| Policy 2 (FCN heatmaps) and policy 1's keypoint net; losses; decoders; behaviour cloning on MPS; ONNX export and parity | `training/student/nets.py`, `train.py`, `policies.py` | `tests/test_student_nets.py` (9, MPS and ONNX) |
| Policy 1's planner: expert v1's `Planner` on mask cells, its frame fitted to keypoints | `training/student/keypoint_planner.py` | `tests/test_student_keypoint_planner.py` (8) |
| The episode loop (expert or student acts, expert labels, the action that ran recorded; floating or full-arm executor), behaviour cloning and DAgger for either policy | `training/student/rollout.py`, `dagger.py` | `tests/test_student_loops.py` (24) |
| Gate D's harness: S2 native, S1 and T2 interfaces, S3 scoring, the guard, held-out twins, the rehearsal | `training/eval/gates/student.py`, `heldout_draws.py` | `tests/test_student_eval_harness.py` (28) |
| The data budget: measurement and plan | `training/student/budget.py` | `tests/test_student_budget.py` (23) |
| The end-to-end smoke run | `training/student/smoke.py` | section 4 |

## 2. Seeds

Training range only, outside Gate B's paired seeds 20000–21999; no held-out seed was drawn by any run here. Synthetic tests 1000–1011; observation tests 1000; the harness rehearsal 7620–7625 and the end-to-end smoke 7600–7615 (policy 2 on 7600–7607, policy 1 on 7608–7615), apart from expert v1's development and confirmation seeds (1000–1049, 7000–7199) so their episodes are not mistaken for expert v1's; the budget measurement renders the logged states of 7000–7008 from `20261206-111501-D-expert-confirm` (states only: nothing is simulated or scored). The held-out twins are tested on training seeds 0, 1, 7, 1000, 123456, 19999 and 22000 (the two edges of Gate B's paired range included), never on a reserved seed.

## 3. The harness rehearsal (a test, expert v1 acting; raw `../bimanual-fold-raw/student-smoke/20261207-154327/rehearsal_*`)

Spec 1's full randomization (grasp noise on, decision 026's material, the appearance, the PROPOSED observation randomization), decision 034's pipeline observing each step, the same episode code as S2. Commit `c31901f`.

| Executor | Seeds | Processes | Tier-1 success | Steps | Wall per episode | Rendering per episode | S3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| floating | 7620, 7621, 7622 | 3 | 3/3 (IoU 0.753, 0.729, 0.737) | 6, 4, 3 | 149.1, 109.3, 105.1 s | 7.4, 5.7, 5.3 s | does not apply |
| full arms | 7623, 7624 | 2 | 0/2 (IoU 0.209, 0.223) | 0, 0 | 13.7, 19.4 s | 1.1, 1.0 s | 2/2 pass, **vacuous**: nothing ran |

Both full-arm episodes ended at their first step, which the executor found infeasible (the left arm's place: no IK at any of the tried tilts and yaw offsets, after expert v1's re-plan), as decision 045 found for expert v1 on the arms (0/50). The record keeps the unexecuted step in `not_run`, not in the step records, so decision 043 reads the episode as the expert's runners keep it. The S3 pass only shows the checks read the record's fields; no arm moved.

After the rebase onto decision 048 (`357c546`, raw `../bimanual-fold-raw/student-smoke/20261207-162243/rehearsal_full_arm`): 7623 and 7624 again 0/2 at the first step (7623 at the left arm's place, 7624 now at its carry, both IK; 14.6 and 19.1 s), each record carrying decision 048's pinch-rule record (ok, 0 violation steps); the workers' peaks 2.88 and 2.92 GB with one observation rendered.

## 4. The end-to-end smoke (a test; raw `../bimanual-fold-raw/student-smoke/20261207-174332/` after review round 1, `20261207-154327/dagger/` before)

Behaviour cloning on four expert episodes, then one DAgger round with the student alone, on the floating executor with spec 1's randomization; the student acts through its ONNX export in four worker processes (onnxruntime on CPU). Width 16, 300 MPS steps, batch 16.

**After review round 1** (commit `c353a5e`, both policies, heavy-job lock, mains power, no sleep or wake in the window; policy 2 318.0 s, policy 1 337.4 s). Every step's outcome was "ran" (no refusal, no step limit), every sample holds policy 1's labels for all 10 keypoints, and decision 043's rule ran on each round as its own logical run: 16 episodes, none flagged, none unstable, no stop.

| Policy | Round | β | Seeds | Kept / episodes | Tier-1 success | Samples, training |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0 (expert) | 1 | 7600–7603 | 4 / 4 (rest worst 1.11–1.20×) | 3/4 (IoU 0.656 failed, 0.815, 0.835, 0.797) | 18 samples; loss 26.26 → 5.86, 16.1 s |
| 2 | 1 (student) | 0 | 7604–7607 | 4 / 4 (1.08–1.12×) | 0/4 (IoU 0.412, 0.273, 0.288, 0.588; 4–5 steps each, ending on its own done) | none (last round) |
| 1 | 0 (expert) | 1 | 7608–7611 | 4 / 4 (1.09–1.11×) | 4/4 (IoU 0.842, 0.817, 0.748, 0.812) | 16 samples, keypoint targets; loss 10.72 → 3.01, 13.0 s |
| 1 | 1 (student) | 0 | 7612–7615 | 4 / 4 (1.07–1.18×) | 3/4 (IoU 0.703, 0.095 failed, 0.721, 0.733; 7, 9, 10 and 6 steps) | none (last round) |

Policy 2's expert round repeats the run before the round exactly: its four episodes' arrays are identical to the earlier ones, array for array (the new run adds the outcome and keypoint arrays). Its training loss is not (26.26 → 5.86 now, 25.87 → 5.97 then, on the same data and configuration), and so neither is its student; why is not investigated. Policy 1's student succeeded on 3 of 4 starts after 16 samples: the network predicts the keypoints only on the first step, and expert v1's own planner does the folding on mask cells in the frame fitted to them, so a rough fit on a near-flat start is enough on these seeds. It took 6–10 steps where the expert took 4. That is what the smoke shows (the training path, the ONNX student, the planner on predicted keypoints run end to end), not a success rate: 4 episodes, a network trained on 16 samples, on the floating executor.

How many keypoints the rendered camera sees falls as the shirt is folded: 9–10 of 10 on the flat start, 3–7 after the first two folds, none on most finished expert episodes (the front-side vertices end inside the fold).

**Before the round** (commit `c31901f`, policy 2 only, wall 307.7 s): round 0 as above (3/4, the same IoUs; loss 25.87 → 5.97); round 1 0/4 (IoU 0.008, 0.000, 0.488, 0.164; each student episode 5 steps); 8 episodes, none flagged or unstable, no stop. The datasets (`round_00`, `round_01`, 296 kB and 396 kB) held 18 and 20 steps.

## 5. Networks: MPS, ONNX

Both networks are the same small U-Net (three stride-2 stages, GroupNorm; five input channels: mask, height / 5 cm, the two coordinates, steps / 12). Measured in `20261207-173913-D-student-budget` at width 32: policy 2 1,223,147 parameters, policy 1 1,221,492; an MPS training step on a batch of 32 grids 0.211 s and 0.193 s; ONNX (TorchScript exporter, opset 17, dynamic batch) 5.1 MB, 7.9 and 7.5 ms per grid on CPU in onnxruntime (0.208 s, 0.191 s, 8.0 and 7.8 ms in `20261207-161628`).

`tests/test_student_nets.py`, 9 tests (software tests; never results):
- shapes and decoders of both networks; the loss masked to acting arms on steps that are not done; points outside the grid reported;
- overfit on MPS: policy 2 (width 16) fits six synthetic steps (five with the left arm acting, one done) in 1,000 steps: loss under 0.3× its first value, done and acting arms exact, picks and places within 2 cells, yaw within one bin, lift within 1 cm; policy 1 fits four rectangles' ten keypoints within 2 cells and their visibility exactly;
- ONNX parity, untrained and after 40 training steps: every output within 1e-4 of PyTorch's (relative to its scale), and the decoded step the same.

History, kept: the first run (`c31901f`, heavy job of 15:43) failed three of these (both overfit tests at 300 steps with 1-cell and exact-bin tolerances, and the decode comparison after training); the overfit tests were lengthened and given the tolerances above, and the second run (`de580cc`) passed them; the decode comparison failed again, on the continuous lift compared exactly (a 4e-8 difference, every other field equal), and now compares the lift within 1e-4 (`260803c` on the branch; the same change was `edc634c` before the rebase, which no branch keeps). `c31901f` and `de580cc` are reachable through the run tags `run/20261207-155218-D-student-budget` and `run/20261207-161628-D-student-budget`. At `357c546` (after the rebase) all 9 pass, with the other 173 student tests (182 in 51.8 s, heavy-job lock); after review round 1, at `120f30e`, with the other 215 (224, and 84 in `experiments` and the held-out sampler: 308 in 62.7 s, heavy-job lock).

## 6. The data budget (decision 036)

Decision 036: "Phase D's planned episodes must fit in 48 hours of Mac compute, measured". Which episodes count is not settled, so the plan is laid out for both readings, and for the strict one cut by a quarter; the numbers are a projection (decision 050, section 12). `python -m training.student.budget plan --measure ../bimanual-fold-raw/runs/20261207-173913-D-student-budget/budget_measure.json` reproduces them (`budget_plan.json` beside it; the episode peak now comes from the measurement itself).

**Review round 1 corrected this section.** Its first version put the split layout's physics on 10 processes beside a separate render process, 11 at once, over the machine's 10 (Connor allowed more than 10 only for Gate B's throughput). Every layout now counts physics and render processes together (`total_processes`, held at 10 or fewer by a test), and the finding changed: within 10 processes, neither plan fits 48 h at today's costs.

**Measured** (`20261207-173913-D-student-budget`; commit `c353a5e`, clean tree, mains power at start and end, `pmset -g log` with no sleep or wake in the window, 193.8 s; tag `run/20261207-173913-D-student-budget`). It supersedes `20261207-173331-D-student-budget` (the same measurement at `80073a3`, started while two record files had uncommitted edits, so its line says dirty), which supersedes `20261207-161628-D-student-budget` (`de580cc`) and, through it, `20261207-155218-D-student-budget` (`c31901f`, whose notes named 10 processes where 3 ran). All four agree within 5%. New in this measurement: one floating episode alone in a fresh process, for the peak of a process that simulates and renders, which before was a smoke run's number without a registry line.

| Quantity | 1 process | 3 processes |
| --- | --- | --- |
| Observation (render + pipeline), mean | 0.875 s (0.212 + 0.664) | 0.922 s (0.232 + 0.690) |
| Observations per hour, all processes | 2,730 | 7,011 |
| Camera build per episode | 2.29 s | 2.40 s |
| Render-only process peak (3 camera builds each) | 3,966 MB | 4,099 MB |

One floating episode that simulates and renders, alone (seed 7625, expert v1, grasp noise on, randomized material, policy 1's labels too): 3,170 MB at its peak, 111.5 s for 3 steps (4.8 s of it rendering and the pipeline), Tier-1 success (IoU 0.846), clean under decision 043 (worst rest stretch 1.124×). MPS training step 0.211 s (policy 2) and 0.193 s (policy 1), batch 32, width 32; ONNX 7.9 and 7.5 ms per grid on CPU.

**Memory decides the online layout.** At 3.2 GB per simulating and rendering worker, this item's 14 GB plan holds 4 workers (memguard kills at 20 GB in all), not the registry's 10. The pools are capped there (`rollout.MAX_RENDER_PROCESSES`), the budget measurement's render pool too. Where the 3.2 GB goes is not measured; decision 034's SGBM bound (`real/depth/sgbm.py`) puts the frozen HH mode's buffers at about 4 × W × H × numDisparities bytes per pass, and a renderer keeps some memory after its episode (the render-only peak rose 0.4–0.5 GB per extra camera build).

**Per episode**, one process, the registry's 10-process costs plus the measured observations: expert floating 240 s (5.245 steps), student floating 450 s (12 steps, the upper bound), full arms 1,278 s (5.245 steps; per-episode part assumed, UNVERIFIED). The floating episode alone took 111.5 s against the 10-process line's 170 s for its 3 steps, so at 4 or 9 processes these hours are over-estimates by an unmeasured amount.

| Plan | Online, as built (4 processes) | Split, not built (9 physics + 1 render process) | Full-arm step at which it is 48 h (split) |
| --- | --- | --- | --- |
| strict: 400 expert, 2 × 80 DAgger, 80 validation, 80 ablation, 2 × 500 S2 on the arms, 45,000 training steps | 108.0 h (expert 6.7, DAgger 5.0, validation 2.5, ablations 2.5, S2 88.8, training 2.6) | **49.5 h, over** (3.0, 2.2, 1.1, 1.1, S2 39.4, 2.6) | 219 s (today 228 s); online 63 s |
| strict_min: the same with 300 expert, 2 × 60 DAgger, 60 validation, 60 ablation | 103.9 h | **47.6 h, fits by 0.4 h** (2.2, 1.7, 0.8, 0.8, S2 39.4, 2.6) | 230 s; online 75 s |
| data_only: 2,000 expert, 3 × 300 DAgger, 400 validation, 400 ablation, 220,000 training steps (S2 outside) | 99.3 h without the gates | **51.3 h without the gates, over** (14.8, 12.5, 5.6, 5.6, training 12.9; 90.7 h with them) | none (no full-arm episode counts) |

Reading: S2 alone is 39.4 h of the 48 on 9 physics processes, so under the strict reading everything else must fit in about 8.6 h. The collection as built cannot meet any plan; within the 10 processes the split layout (physics processes that never render, beside one render process) meets only `strict_min`, by 0.4 h and 2 s of full-arm step, and only on paper: it is not built, and its memory (9 × 1.25 GB of full-arm physics, decision 045's peak, plus about 4.1 GB: about 15.4 GB) is above this item's 14 GB plan and under memguard's 20 GB, UNVERIFIED in a run. Expert rounds could instead render afterwards from logged states (the expert labels from the state, so nothing changes), which the online layout cannot do for student rounds. So the data-generation item has to build and measure the split layout and either cut the floating episodes or the full-arm step cost; which reading holds, and whether a plan this tight is acceptable, is Connor's.

## 7. Not verified

- No student was trained or evaluated; nothing here says how well either policy will do.
- Policy 1's planner was tested on rasterised synthetic shirts with oracle keypoints, and ran on cloth with predicted keypoints only in the smoke (4 episodes, a network trained on 16 samples); its residual threshold on mask cells is not chosen. Its keypoint labels' visibility comes from the render's depth; whether it matches what the real camera sees is not measured.
- S1 and T2 are interfaces (robot-sim's runner and a crumpled-start generator do not exist); S2 has never run (its conditions are PROPOSED, so the guard refuses it); S3 reads decision 048's `pinch_rule` record, which the full-arm records carry since the rebase, but it has never scored a full-arm episode in which an arm moved.
- The full-arm executor has not run a multi-step episode with any policy (expert v1 is infeasible at its first full-arm step), so the full-arm per-episode cost is assumed.
- The observation randomization's ranges are PROPOSED (UNVERIFIED); the LeRobot conversion of `lerobot_frames()` was not run (`lerobot` is not installed).
- The online and split layouts' hours at 4 and 9 processes are projected from the registry's 10-process costs; the split layout is not built, and no plan has been run, so none of them is "measured" in decision 036's sense.

