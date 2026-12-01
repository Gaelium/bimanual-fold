# Experiments

## `registry.jsonl` — append-only run registry

One JSON object per line, one line per training or evaluation run. Never edit or delete a line; a correction is a new line with `"supersedes": "<run_id>"`. Failed and aborted runs are kept.

| Field | Type | Meaning |
| --- | --- | --- |
| `run_id` | string | `YYYYMMDD-HHMMSS-<phase>-<slug>` |
| `date` | string | ISO 8601 start time |
| `kind` | string | `train`, `eval`, `bench`, `study`, `calib` |
| `phase` | string | `A`–`E`, `HW` |
| `gate` | string or null | gate this run decides (`S1`, `B-stability`, …), else null |
| `bimanual_fold_commit` | string | full SHA |
| `robot_sim_commit` | string or null | full SHA of the `robot-sim` commit used, null if not used |
| `dirty` | bool | true if either tree had uncommitted changes; dirty runs never decide a gate |
| `config_hash` | string | sha256 of the canonical JSON config |
| `config` | object or string | the config itself, or a path to it |
| `seeds` | object | `{"set": "<name in heldout_seeds.json>"}` or `{"range": [lo, hi]}` or an explicit list |
| `wall_time_s` | number | wall-clock seconds |
| `metrics` | object | numbers, with units in the key name where not obvious |
| `logs` | list | paths to logs and trajectory files (may be outside the repo) |
| `media` | list | paths of manifest entries produced |
| `notes` | string | one line |

## `heldout_seeds.json` — frozen evaluation seeds

Generated once by `make_heldout_seeds.py` and checked by `test_heldout_seeds.py`. Training, expert tuning and DAgger draw seeds only from `training_range`; every set lives in `reserved_range`. S1 is the first 50 seeds of S2.
