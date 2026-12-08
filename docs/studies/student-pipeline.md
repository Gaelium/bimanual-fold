# Phase D's student pipeline: built and tested, not trained

Branch `training/student`, decision [050](../decisions/050-student-pipeline.md). Spec 8's student pipeline from the observation to Gate D's harness, and the data-budget plan of decision 036. **No student is trained**: spec 8's expert gate (≥ 90% Tier-1 success in full-arm sim) is not met (decision 045: expert v1 0/50 on the arms). Every training below is a software test that a network can learn a handful of samples, recorded as a test, never as a result.

## 1. What was built

| Part | Module | Tests |
| --- | --- | --- |
| Observation: the ZED Mini pair rendered with the arms parked, decision 034's frozen pipeline into the (2, 136, 168) grid, joint states, gripper feedback; the randomization (PROPOSED ranges) | `training/student/observation.py` | `tests/test_student_observation.py` (21, renders) |
| Spec 8's step as arrays (per arm act, pick, place, 32 yaw bins, pinch or scoop, lift; done) | `training/student/actions.py` | in `test_student_dataset.py` |
| Decision 043's rule: flag, exclusion, the 1% stop per run and cumulatively; the runner's edge counts at the flagged readings | `training/student/stretch_rule.py` | `tests/test_student_stretch_rule.py` (60) |
| The `bf-student-v1` dataset: per step the grid, joints, the expert's label, the action the step carried out and its outcome, policy 1's keypoint labels; training seeds only, decision 043 on write and read, LeRobot per-frame mapping | `training/student/dataset.py` | `tests/test_student_dataset.py` (53) |
| Policy 2 (FCN heatmaps) and policy 1's keypoint net; losses; decoders; behaviour cloning on MPS; ONNX export and parity | `training/student/nets.py`, `train.py`, `policies.py` | `tests/test_student_nets.py` (10, MPS and ONNX) |
| Policy 1's planner: expert v1's `Planner` on mask cells, its frame fitted to keypoints | `training/student/keypoint_planner.py` | `tests/test_student_keypoint_planner.py` (8) |
| The episode loop (expert or student acts, expert labels, the action that ran recorded, the edges at or over 1.3× counted at each rest point; floating or full-arm executor), behaviour cloning and DAgger for either policy, each round's decision 043 block in its own registry line | `training/student/rollout.py`, `dagger.py` | `tests/test_student_loops.py` (33) |
| Gate D's harness: S2's runner (native; built in review round 2, tested with a fake episode, never run on a held-out set), S1 and T2 interfaces, S3 scoring, the guard, held-out twins, the rehearsal | `training/eval/gates/student.py`, `heldout_draws.py` | `tests/test_student_eval_harness.py` (39) |
| The data budget: measurement and plan | `training/student/budget.py` | `tests/test_student_budget.py` (28) |
| The end-to-end smoke run | `training/student/smoke.py` | section 4 |

**Review round 3** (decision 050 sections 4 and 8). Each DAgger round's decision 043 block now reaches the registry: `dagger.run` appends one line per round (`<run id>-rNN`, `kind` train, `metrics.stretch_rule` the round's block, its own logical run) before a stop is raised and before training on the round, so a stop holds across runs and every round is in the cumulative count. Before, the block went only to `round_NN/rule.json` and the exception. The registry is a required argument (None only in a declared smoke or test mode). The episode loop records how many edges are at or over 1.3× at each rest point, and the rule reads it at the flagged readings. The real-path check (a test; raw in the agent's scratch, `student-r3/edges_7626.json` and `edges_7627.json`, at `fb576f9`), expert v1 acting:
- seed 7626, floating executor: 3 steps, Tier-1 success, worst rest 1.111×, the count recorded at the start, after each step and at the final settle, 0 at each, 87.8 s, peak 3.19 GB;
- seed 7627, full arms: infeasible at its first step, as decision 045 found for expert v1, so only the start (1.004×) and final (1.003×) settles were counted, 0 at each; peak 2.88 GB.

## 2. Seeds

Training range only, outside Gate B's paired seeds 20000–21999; no held-out seed was drawn by any run here. Synthetic tests 1000–1011; observation tests 1000; the harness rehearsal 7620–7625 and the end-to-end smoke 7600–7615 (policy 2 on 7600–7607, policy 1 on 7608–7615), apart from expert v1's development and confirmation seeds (1000–1049, 7000–7199) so their episodes are not mistaken for expert v1's; the budget measurement renders the logged states of 7000–7008 from `20261206-111501-D-expert-confirm` (states only: nothing is simulated or scored); review round 3's real-path check of the edge counts ran one episode each on 7626 (floating) and 7627 (full arms), the next seeds after the rehearsal's, for the same reason. The held-out twins are tested on training seeds 0, 1, 7, 1000, 123456, 19999 and 22000 (the two edges of Gate B's paired range included), never on a reserved seed.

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

`tests/test_student_nets.py`, 10 tests (software tests; never results):
- shapes and decoders of both networks; the loss masked to acting arms on steps that are not done; points outside the grid reported;
- overfit on MPS: policy 2 (width 16) fits six synthetic steps (five with the left arm acting, one done) in 1,000 steps: loss under 0.3× its first value, done and acting arms exact, picks and places within 2 cells, yaw within one bin, lift within 1 cm; policy 1 fits four rectangles' ten keypoints within 2 cells and their visibility exactly;
- ONNX parity, untrained and after 40 training steps: every output within 1e-4 of PyTorch's (relative to its scale), and the decoded step the same; for KeypointNet after training (added in review round 2), the decoded keypoints and visibility the same (away from ties).

History, kept: the first run (`c31901f`, heavy job of 15:43) failed three of these (both overfit tests at 300 steps with 1-cell and exact-bin tolerances, and the decode comparison after training); the overfit tests were lengthened and given the tolerances above, and the second run (`de580cc`) passed them; the decode comparison failed again, on the continuous lift compared exactly (a 4e-8 difference, every other field equal), and now compares the lift within 1e-4 (`260803c` on the branch; the same change was `edc634c` before the rebase, which no branch keeps). `c31901f` and `de580cc` are reachable through the run tags `run/20261207-155218-D-student-budget` and `run/20261207-161628-D-student-budget`. At `357c546` (after the rebase) all 9 pass, with the other 173 student tests (182 in 51.8 s, heavy-job lock); after review round 1, at `120f30e`, with the other 215 (224, and 84 in `experiments` and the held-out sampler: 308 in 62.7 s, heavy-job lock); after review round 2, at `e1be158`, all 10 with the other 230 (240, and the 84: 324 in 66.7 s, heavy-job lock); after review round 3, at `fb576f9`, all 10 with the other 242 (252, and the 84: 336 in 67.7 s, heavy-job lock), and the full suite 2,383 passed, 1 skipped (opt-in) in 933.9 s.

## 6. The data budget (decision 036)

Decision 036: "Phase D's planned episodes must fit in 48 hours of Mac compute, measured". Which episodes count is not settled, so the plan is laid out for both readings, and for the strict one cut by a quarter; the numbers are a projection (decision 050, section 12). `python -m training.student.budget plan --measure ../bimanual-fold-raw/runs/20261207-173913-D-student-budget/budget_measure.json` reproduces them (`budget_plan.json` beside it, regenerated in review round 2; round 1's kept as `budget_plan.review-round-1.json`; the episode peak comes from the measurement itself).

**Review round 2 corrected this section again.** The strict plans had no line for Gate D's S1 or T2 (spec 8: "Gate D: S1, S2 and S3 from section 1, with T2 reported"), so round 1's finding, that `strict_min` fits by 0.4 h, was not supported. S1 and T2 run in Simulo's worker (decision 036: "S1 runs there headless in parallel"), which is compute on this Mac. Every plan now has S1 (50) and T2 (50) for the shipped policy beside S2 (2 × 500). Simulo's per-episode cost is a stand-in, UNVERIFIED: the native full-arm episode times 1.29, the larger flex-run-over-native wall ratio of the two S1-sized parity batches on this cloth (1,172.1 s against 908.0 s, `20261206-205100-B-gate-parity-friction`; 1,120.5 against 882.1 s, `20261206-194202-B-flex-parity-friction`), measured on floating, open-loop scripted folds. T2 is costed at the 12-step limit (a crumpled start needs flattening steps; no generator or Tier-2 expert exists). The lowest stand-in (native's cost, T2 at the expert's 5.245 steps) is given beside it. Left out, with their hours: the other policy's S1 and T2 ("report both" read as both policies' S2), 8.2 h split (3.9 h at the lowest stand-in); section 10's verification re-run of S1 and S2, after Phase D, 22.3 h. No measurement changed, so no new registry line.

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

**Per episode**, one process, the registry's 10-process costs plus the measured observations: expert floating 240 s (5.245 steps), student floating 450 s (12 steps, the upper bound), full arms 1,278 s (5.245 steps; per-episode part assumed, UNVERIFIED); in Simulo's worker (the stand-in) S1 1,650 s and T2 3,646 s (12 steps). The floating episode alone took 111.5 s against the 10-process line's 170 s for its 3 steps, so at 4 or 9 processes these hours are over-estimates by an unmeasured amount.

| Plan | Online, as built (4 processes) | Split, not built (9 physics + 1 render process) | At the lowest stand-in (split) | Full-arm step at which it is 48 h (split) |
| --- | --- | --- | --- | --- |
| strict: 400 expert, 2 × 80 DAgger, 80 validation, 80 ablation, 2 × 500 S2 on the arms, S1 and T2 50 each, 45,000 training steps | 126.4 h (expert 6.7, DAgger 5.0, validation 2.5, ablations 2.5, S2 88.8, S1 5.7, T2 12.7, training 2.6) | **57.7 h, over** (3.0, 2.2, 1.1, 1.1, S2 39.4, S1 2.5, T2 5.6, 2.6) | 53.4 h, over | 179 s (198 s at the lowest stand-in; today 228 s); online 50 s |
| strict_min: the same with 300 expert, 2 × 60 DAgger, 60 validation, 60 ablation | 122.3 h | **55.8 h, over** (2.2, 1.7, 0.8, 0.8, S2 39.4, S1 2.5, T2 5.6, 2.6) | 51.6 h, over | 188 s (208 s); online 60 s |
| data_only: 2,000 expert, 3 × 300 DAgger, 400 validation, 400 ablation, 220,000 training steps (the gates outside) | 99.3 h without the gates | **51.3 h without the gates, over** (14.8, 12.5, 5.6, 5.6, training 12.9; 98.9 h with them) | 51.3 h without the gates (94.7 h with) | none (no full-arm episode counts) |

Reading: Gate D's evaluations (S2 for both policies, S1 and T2 for the shipped one) are 47.6 h of the 48 on 9 physics processes (43.4 h at the lowest stand-in). With the training's 2.6 h they are 50.2 h, so at this item's stand-in no cut of the floating episodes makes a strict plan fit; at the lowest stand-in they leave 2.0 h for every floating episode, and `strict_min`'s take 5.5 h. No plan as laid out fits, in either layout, at either stand-in. Round 1's "strict_min fits by 0.4 h" (47.6 h) left S1 and T2 out and is withdrawn. A strict plan fits only with a cheaper full-arm step: 188 s or less for `strict_min` (208 s at the lowest stand-in), 228 s today. Decision 045 names the route to one: "If full-arm episodes do not fit the data budget (decision 036), the approach and the park are shortened (a park nearer the cloth, or no park between steps when the camera view is clear) under a new decision" (review round 3; the plans are unchanged). The collection as built cannot meet any plan; the split layout (physics processes that never render, beside one render process) is not built, and its memory (9 × 1.25 GB of full-arm physics, decision 045's peak, plus about 4.1 GB: about 15.4 GB) is above this item's 14 GB plan and under memguard's 20 GB, UNVERIFIED in a run. Expert rounds could instead render afterwards from logged states (the expert labels from the state, so nothing changes), which the online layout cannot do for student rounds. So the data-generation item has to build and measure the split layout, and the full-arm step and Simulo's full-arm episode have to be measured; which reading holds, whether the gates count, and whether the plan or the full-arm step has to give, is Connor's.

## 7. Not verified

- No student was trained or evaluated; nothing here says how well either policy will do.
- Policy 1's planner was tested on rasterised synthetic shirts with oracle keypoints, and ran on cloth with predicted keypoints only in the smoke (4 episodes, a network trained on 16 samples); its residual threshold on mask cells is not chosen. Its keypoint labels' visibility comes from the render's depth; whether it matches what the real camera sees is not measured.
- S1 and T2 are interfaces (robot-sim's runner and a crumpled-start generator do not exist); S2's runner is built and tested with a fake episode in place of the held-out episode (its pool with a pure function in two spawned workers, its registry line against the once-per-policy guard), but it has never run a real episode on any seed, and never on its held-out set (its conditions are PROPOSED, so the guard refuses it); S3 reads decision 048's `pinch_rule` record, which the full-arm records carry since the rebase, but it has never scored a full-arm episode in which an arm moved.
- No real DAgger run has written its round lines to a registry (the lines are tested with a fake collector and a temporary registry; the smoke writes none), and the smoke was not re-run after review round 3.
- The full-arm executor has not run a multi-step episode with any policy (expert v1 is infeasible at its first full-arm step), so the full-arm per-episode cost is assumed.
- The observation randomization's ranges are PROPOSED (UNVERIFIED); the LeRobot conversion of `lerobot_frames()` was not run (`lerobot` is not installed).
- The online and split layouts' hours at 4 and 9 processes are projected from the registry's 10-process costs; the split layout is not built, and no plan has been run, so none of them is "measured" in decision 036's sense.
- S1's and T2's cost in Simulo's worker is a stand-in (the native full-arm episode × 1.29, from floating open-loop parity batches; or × 1 at the lowest stand-in), and T2's steps are bounded by the 12-step limit: no full-arm episode and no student observation has run in Simulo, and no crumpled start exists.

