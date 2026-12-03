# models/task

The Tier-1 T-shirt fold task package ([decision 021](../../docs/decisions/021-rig-and-task-package.md)): `tier1_fold.json`, read through `training.task_package.load_task()`. It holds the start distribution, the shirt's keypoints, the three-step fold and the success metric's parameters, in the rig's world frame (`models/rig/rig.json`, the zone frame).

The file holds no number of its own. `python -m training.task_package` generates it from the code and files that define each value, and `--check` (run by `tests/test_task_package.py`) fails if the committed file differs from a fresh build:

| Section | Generated from |
| --- | --- |
| `garment` | `models/rig/placement.json` `shirt` (youth XS, Gildan 5000B chart; decisions 005, 007, 020) |
| `start_distribution` | `training/garment/tier1.py` (±2 cm, ±7.5°, decision 020), the nominal pose in `placement.json` (x 0, y 0, yaw 0.796°), `training/garment/size_priors.json` (size ×0.9–1.1), and the proportion, wrinkle and tuck priors of `training/garment/garment_randomization.json` (decision 027, UNVERIFIED priors, file hash recorded) |
| `keypoints` | `training.garment.flat_shirt.keypoints` (names, shirt-frame positions of the target size) with a one-line definition each, the ten `FOLD_KEYPOINTS` flagged, and each point's zone-frame position at the nominal pose |
| `fold_sequence` | `flat_shirt.fold_plan`: `left_side`, `right_side`, `hem_up`, each with its fold line, moving part, pick names and the nominal picks and places in the zone frame; the target rectangle [−W/4, W/4] × [0, L/2] |
| `success_metric` | `training/eval/fold_metric.py` (`IOU_MIN` 0.70, `AREA_RATIO_MAX` 0.40, `MAX_STEPS` 12, raster cell 1 mm, 10 mm below-table tolerance) and, for "no vertex hangs off the table", the table top of `rig.json`'s work surface |
| `heldout_seeds` | `experiments/heldout_seeds.json` by path, hash and set name only (the Tier-1 sets S1, S2, validation and benchmark; T2 is left out because Gate T2 starts from Tier 2's crumpled drop, which this start distribution does not describe); the package never copies a seed |

## Schema (`format: "bimanual-fold-task/1"`)

Lengths in metres, angles in degrees where the key says `deg`, positions as [x, y].

| Key | Meaning |
| --- | --- |
| `format`, `name`, `status`, `decision`, `generated_by`, `schema` | Identity and provenance. A reader refuses another `format`. |
| `rig` | The rig manifest the frames and the table refer to. |
| `frames.zone`, `frames.shirt` | The zone frame (the rig's world) and the shirt frame (origin at the body centre, +y hem to collar, +x the viewer's right seen from the hem). A start places the shirt frame at (x, y, yaw) in the zone frame. |
| `spec` | Spec 1's start, fold and success wording, quoted. |
| `garment` | `target_size`, `source_url`, `source_row`, `params_m` (`flat_shirt.ShirtParams`), `lie`, `mesh`. |
| `start_distribution` | `tier`, `nominal_pose` {`x_m`, `y_m`, `yaw_deg`, `source`}, `position_range_m`, `yaw_range_deg`, `range_decision`, `size_scale_range`, `size_scale_source`, `sampling` (draw order from the guarded training RNG), `proportions` (factor ranges), `wrinkles`, `tuck` (as in `garment_randomization.json`), `garment_sampler`, `randomization_source` {`path`, `sha256`, `status`}. |
| `keypoints[]` | `name`, `definition`, `fold_keypoint`, `shirt_frame_m`, `nominal_zone_m`. |
| `fold_sequence` | `steps[]` {`name`, `line` {`point_shirt_m`, `normal_into_moving_part`}, `moving_part`, `picks`, `nominal` {pick name: {`pick_zone_m`, `place_zone_m`}}}, `target_rect_shirt_m` {`xmin`, `xmax`, `ymin`, `ymax`}, `target_rect_rule`, `place_rule`, `nominal_note`. |
| `success_metric` | `iou_min`, `area_ratio_max`, `max_steps`, `raster_cell_m`, `below_table_tol_m`, `table_bounds_m` [xmin, xmax, ymin, ymax], `table_source`, `frame`, `implementation`, `source`. |
| `heldout_seeds` | `path`, `sha256`, `frozen`, `training_range`, `reserved_range`, `sets` {name: purpose}, `rule`, `gate_sampling`. |

## Loader

```python
from training.task_package import load_task
task = load_task()
cfg = task.tier1_config()        # Tier1Config at the package's nominal pose (yaw 0.796 deg) and ranges
params = task.target_params()    # the target shirt's ShirtParams
mp = task.metric_params()        # fold_metric.MetricParams
bounds = task.table_bounds()     # for fold_metric.evaluate(..., table_bounds=bounds)
seeds = task.heldout_seeds("S2") # read from experiments/heldout_seeds.json; only for the gate a set is named for
```

**Held-out starts.** `heldout_seeds(name)` returns a set's seed list and nothing more. Do not pass those seeds to `sample_tier1_start` (or to `start_distribution.sampling`): it takes training-range seeds only and raises `ReservedSeedError` on every held-out seed, as decision 001 requires. A held-out start is drawn by the evaluation runner's own sampler, which does not exist yet; the first gate or validation run adds it and points this section at it (`heldout_seeds.gate_sampling` in the package says the same).

`tier1_config()` differs from `Tier1Config()`'s defaults in one value: the nominal yaw is the placement study's 0.796° (collar perpendicular to the base-to-base line), not 0. Code that draws Tier-1 starts for the rig takes the package's config.
