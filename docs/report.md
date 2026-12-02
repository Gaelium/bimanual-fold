# Report

The design phase ends with a first version of this report. Every number cites a run ID in `experiments/registry.jsonl`.

## Gates

| Gate | Where | Pass bar | Result | Run IDs |
| --- | --- | --- | --- | --- |
| A | Simulo + native | Spec section 5 | reachability part: **FAIL** (top-down: worst keypoint 9.3%, hem fold with both arms 0%; stop question to Connor in [decision 007](decisions/007-arm-placement.md)); other parts not run | `20261201-233049-A-arm-placement`; frontier `20261202-015648-A-placement-frontier` and its exact-IK check `20261202-042603-A-placement-frontier-ik`; checks `20261202-024155-A-placement-checks`, `20261202-025336-A-placement-hem2-bound`, superseded by `20261202-033609-A-placement-hem2-bound` (same numbers) |
| B | M5 Pro | Spec section 6 | not run | |
| C | sim (+ bench in HW phase) | Spec section 7 | not run | |
| S1 Tier-1 fold | Simulo, 50 held-out seeds | ≥ 80% | not run | |
| S2 Tier-1 fold | native, 500 held-out seeds | ≥ 80%, within 10 points of S1 | not run | |
| S3 Safety | every sim eval episode | no violations | not run | |
| T2 Crumpled | Simulo, 50 held-out seeds | reported (stretch ≥ 50%) | not run | |
| E readiness | mock arms + replayed frames | end-to-end, fault stops both | not run | |
| R1 Real fold | real arms, calibration shirt, 10 trials | ≥ 7/10 and no e-stop caused by the system | hardware phase | |
| R2 Real fold, unseen shirt | real arms, second shirt of similar size, 10 trials | reported | hardware phase | |

## Decisions

See `docs/decisions/`.

## Sim-to-real gap, open items, not verified

To be filled.
