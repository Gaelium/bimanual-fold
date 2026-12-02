# figures

One script per figure, each reading raw logs and the registry. `make figures` (added later) regenerates all of them.

| Script | Figure | Reads |
| --- | --- | --- |
| `placement_reach_maps.py` | `docs/studies/placement/reach-maps.png`: one arm's reach per grasp family | `runs/<run_id>/reach_maps.npz` of the placement study |
| `placement_sizes.py` | `docs/studies/placement/sizes.png`: best worst-case coverage per size, zone and grasp policy | `runs/<run_id>/result.json` of `20261201-233049-A-arm-placement` by default, the one run that searched every size (spec 1's zone) |
| `placement_coverage.py` | `docs/studies/placement/coverage.png` (the provisional placement, report 3.3; `--placement` the old `placement.json`, `--run 20261201-233049-A-arm-placement`) and `final-coverage.png` (`--out final-coverage.png`, the final placement, report section 4): pick targets reached at the chosen placement, per policy, over the zone `placement.json` names | `models/rig/placement.json` (or `--placement`), `runs/<run_id>/verify_raw.json` |
| `placement_frontier.py` | `docs/studies/placement/frontier.png`: Gate A pass/fail per Tier-1 zone (±d, ±θ) and grasp policy, youth XS | `runs/<run_id>/frontier.json` of the latest `*-A-placement-frontier` registry line (`--run` to pick one), plus `runs/<id>/frontier_ik.json` of every `*-A-placement-frontier-ik` line on that run (exact IK on further zones; `--ik` to pick) |

The run is the one `models/rig/placement.json` names (override with `--run`). `python -m training.studies.placement.render` makes the MuJoCo renders.
