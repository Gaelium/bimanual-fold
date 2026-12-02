# figures

One script per figure, each reading raw logs and the registry. `make figures` (added later) regenerates all of them.

| Script | Figure | Reads |
| --- | --- | --- |
| `placement_reach_maps.py` | `docs/studies/placement/reach-maps.png`: one arm's reach per grasp family | `runs/<run_id>/reach_maps.npz` of the placement study |
| `placement_sizes.py` | `docs/studies/placement/sizes.png`: best worst-case coverage per size, zone and grasp policy | `runs/<run_id>/result.json` of `20261201-233049-A-arm-placement` by default, the one run that searched every size (spec 1's zone) |
| `placement_coverage.py` | `docs/studies/placement/final-coverage.png` (the default `--out`; the final placement, report section 4) and `coverage.png` (the provisional placement, report 3.3: `--placement` that run's `placement.json`, which `git show 85f6354:models/rig/placement.json` prints, as published on `main`; the `run/` tag does not hold it, because the study writes it after the run's code commit; `--out coverage.png`): pick targets reached at the chosen placement, per policy, over the zone `placement.json` names | `models/rig/placement.json` (or `--placement`), `runs/<run_id>/verify_raw.json` |
| `placement_frontier.py` | `docs/studies/placement/frontier.png`: Gate A pass/fail per Tier-1 zone (±d, ±θ) and grasp policy, youth XS | `runs/<run_id>/frontier.json` of the latest `*-A-placement-frontier` registry line (`--run` to pick one), plus `runs/<id>/frontier_ik.json` of every `*-A-placement-frontier-ik` line on that run (exact IK on further zones; `--ik` to pick) |
| `garment_mesh.py` | `docs/studies/garment/garment-mesh.png`: the sewn shirt mesh (panels, seams, openings, keypoints), one randomized start and sections through the layers (decision 027) | `runs/<run_id>/meshes/*.json` of the latest `*-B-garment-mesh` registry line (`--run`, `--seed` to pick), or its copy in `../bimanual-fold-raw/runs/` |

The run is the one `models/rig/placement.json` names (override with `--run`). The placement figures look for `runs/<run_id>/` in the checkout first, then in `../bimanual-fold-raw/runs/` next to the main checkout, so they also work from a fresh worktree. `python -m training.studies.placement.render` makes the MuJoCo renders.
