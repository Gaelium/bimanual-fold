# figures

One script per figure, each reading raw logs and the registry. `make figures` (added later) regenerates all of them.

| Script | Figure | Reads |
| --- | --- | --- |
| `placement_reach_maps.py` | `docs/studies/placement/reach-maps.png`: one arm's reach per grasp family | `runs/<run_id>/reach_maps.npz` of the placement study |
| `placement_sizes.py` | `docs/studies/placement/sizes.png`: best worst-case coverage per size, zone and grasp policy | `runs/<run_id>/result.json` |
| `placement_coverage.py` | `docs/studies/placement/coverage.png`: pick targets reached at the chosen placement, per policy | `models/rig/placement.json`, `runs/<run_id>/verify_raw.json` |
| `placement_frontier.py` | `docs/studies/placement/frontier.png`: Gate A pass/fail per Tier-1 zone (±d, ±θ) and grasp policy, youth XS | `runs/<run_id>/frontier.json` of the latest `*-A-placement-frontier` registry line (`--run` to pick one), plus `runs/<id>/frontier_ik.json` of every `*-A-placement-frontier-ik` line on that run (exact IK on further zones; `--ik` to pick) |

The run is the one `models/rig/placement.json` names (override with `--run`). `python -m training.studies.placement.render` makes the MuJoCo renders.
