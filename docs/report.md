# Report

The design phase ends with a first version of this report. Every number cites a run ID in `experiments/registry.jsonl`, except in the first three Gate A rows, which quote robot-sim test output and say so (note under the table).

## Gates

| Gate | Where | Pass bar | Result | Run IDs |
| --- | --- | --- | --- | --- |
| A: existing tests and frozen numbers | robot-sim | Spec 5, Gate A bullet 1: every existing test and frozen number unchanged | **Met** for every suite re-run, through robot-sim PR #50 (`feat/bimanual-fold` at `6b328d6`): `pnpm test:run` 139 files, 1828 passed, 6 expected-fail, 0 skipped (baseline `0044766`: 109 / 1631 / 6 / 0; every added test is new); the S4 gate values print as at the baseline; the bridge's one pre-existing failure unchanged. One-robot forks and copies store what `0044766` stored ([016](decisions/016-cloud-persistence-and-fork-remap.md)). The cloth-gpu e2e project was not re-run after the baseline (no cloth code changed) | none: robot-sim test output in the [ledger](robot-sim-baseline.md), not registry runs |
| A: save, reload, export, re-import; native replay | Simulo + native | Spec 5, Gate A bullet 2: a scripted two-arm motion gives identical joint trajectories after save, reload, export and re-import; native replay matches WASM within the T1 tolerance (1e-6 rad) | **Partial.** WASM round trip (save → reopen → `.robot-sim.zip` export → import) bit-identical in qpos and qvel over 300 ticks × 8 steps of a scripted 14-DoF sequence, through an in-process stand-in for the worker's scene branches ([014](decisions/014-multi-robot-project-persistence.md)). Native replay: one scratch measurement, max \|Δqpos\| 3.098e-8 rad, not a test or a gate. The registered native-replay gate is not built | none: robot-sim test output and one scratch measurement, not registry runs |
| A: e2e two-arm tracking and collision rejection | Simulo e2e | Spec 5, Gate A bullet 3 | **Partial.** Both arms track their own scripted trajectories at once in robot-sim's `physics-two-arm-load` e2e. The arm–arm collision check exists only in Python ([006](decisions/006-ik-and-collision-algorithm.md)); its TypeScript twin, the parity test and a Simulo e2e that rejects a planned collision are not built | none: robot-sim e2e output, not a registry run |
| A: reachability | native (Python: exact IK, and reach maps where marked) | Spec 5, Gate A bullet 4: every Tier-1 keypoint reachable by at least one arm with a top-down grasp; the hem fold reachable by both arms. Read as decision 020 reads it ([020](decisions/020-connor-answers-gate-a.md)): `from_above` grasps (top-down or pinches tilted down to 45°), the hem fold with both arms at once, on the Tier-1 zone ±2 cm / ±7.5°, youth XS ×0.9–1.1 | **PASS** ([007](decisions/007-arm-placement.md), Accepted). Exact IK on all 375 Tier-1 samples at the published base poses: every fold keypoint and the hem fold with both arms at once on 100% (375 of 375); the relay also 100%. Left base (−0.3593, −0.0550) m, +160.796°; right base (+0.3608, −0.0550) m, −134.204°; 0.720 m apart, beside the body. Position error ≤ 0.5 mm, orientation ≤ 5.0 mrad; arm–arm ≥ 13.2 mm at the two-arm hem fold, table ≥ 5.02 mm. Reported, not the bar: top-down only FAIL (collar 0%); the side folds' core pick-and-place pairs on 82.4% of the starts (left 93.3%, right 89.1%), a risk for the expert's 90% and for S1 (report section 4.4). History: on spec 1's ±8 cm / ±20° zone the check failed for every size candidate (top-down worst keypoint 9.3%, hem fold 0% at every verified placement), and Connor shrank the zone (decision 020) | `20261202-112528-A-arm-placement` (supersedes `20261202-100023-A-arm-placement`, whose default-orientation comparison rows had left the hem side, every other number reproduced exactly; that run superseded the dirty `20261202-090309-A-arm-placement`, same numbers); history: `20261201-233049-A-arm-placement`, frontier `20261202-015648-A-placement-frontier` and `20261202-042603-A-placement-frontier-ik`, checks `20261202-024155-A-placement-checks` and `20261202-033609-A-placement-hem2-bound` |
| A: camera coverage | sim | Spec 5, Gate A bullet 4: the camera covers the placement zone with both arms parked | **not started**: the camera study (spec 5.5) can start from the final placement (run `20261202-112528-A-arm-placement`) | |
| B | M5 Pro | Spec section 6 | not run | |
| C | sim (+ bench in HW phase) | Spec section 7 | not run | |
| S1 Tier-1 fold | Simulo, 50 held-out seeds | ≥ 80% | not run | |
| S2 Tier-1 fold | native, 500 held-out seeds | ≥ 80%, within 10 points of S1 | not run | |
| S3 Safety | every sim eval episode | no violations | not run | |
| T2 Crumpled | Simulo, 50 held-out seeds | reported (stretch ≥ 50%) | not run | |
| E readiness | mock arms + replayed frames | end-to-end, fault stops both | not run | |
| R1 Real fold | real arms, calibration shirt, 10 trials | ≥ 7/10 and no e-stop caused by the system | hardware phase | |
| R2 Real fold, unseen shirt | real arms, second shirt of similar size, 10 trials | reported | hardware phase | |

Gate A's first three rows quote robot-sim test output recorded in [`robot-sim-baseline.md`](robot-sim-baseline.md) and the decision records. Those numbers are not registry runs, and the table says so. The reachability row's numbers all come from the runs listed.

**Answered questions.** On 2 Dec 2026 Connor answered the Gate A stop ([decision 020](decisions/020-connor-answers-gate-a.md)): the Tier-1 zone becomes ±2 cm / ±7.5°; Gate A's reachability check reads "top-down grasp" as top-down plus pinches tilted down to 45° (`from_above`) and the hem fold as both arms at once; the shirt stays youth XS. The reachability row now reports the placement study re-run on the new zone (run `20261202-112528-A-arm-placement`, which supersedes `20261202-100023-A-arm-placement`; [placement study](studies/placement.md) section 4); its last sentence keeps the old zone's result. The camera study starts from that placement. He also answered the robot-sim questions (CI ignored, cloud path unchanged, pre-existing bugs left, npm `@mujoco/mujoco` 3.6.1 kept) and chose the MIT license.

## Decisions

See `docs/decisions/`.

## Sim-to-real gap, open items, not verified

To be filled.
