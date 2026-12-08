# Experiments

## `registry.jsonl` — append-only run registry

One JSON object per line, one line per training or evaluation run. Never edit or delete a line. Failed and aborted runs are kept.

**Corrections.** A correction is a new run: it gets its own new `run_id` and its own line, and that line carries a `"supersedes": "<run_id>"` field naming the run it corrects. The corrected line stays exactly as it was. These scripts take this as `--supersedes RUN_ID`: `tools/joint_limit_sweep.py`, `tools/actuator_study.py`, `training/kinematics/ik_study.py`, `training/studies/cloth_priors/mujoco_bending.py`, `training/studies/placement/study.py`, `training/studies/placement/checks.py --hem2-bound`, `training/cloth/sweep.py`, `training/cloth/render.py`, `training/cloth/probes.py`, `real/calibration/study.py` (`python -m real.calibration.study`), and the Gate B scripts `training/cloth/gate_b.py` (its runs and its `score` command), `training/cloth/gate_b_depth.py`, `training/cloth/gate_b_render.py` and `training/cloth/gate_b_browser.py`, and the full-arm executor's `training/executor/run.py` (its `sim`, `audit` and `render` commands) and `training/executor/selfcheck.py` (its `measure` command, `python -m training.executor.selfcheck measure`). `training/studies/placement/frontier.py` and `training/studies/placement/checks.py` in its default mode (without `--hem2-bound`, where it accepts `--supersedes` but ignores it) also write registry lines but do not take `--supersedes` yet; a correction of one of their runs adds the flag first. A correction can itself be corrected, which makes a chain (`20261201-193403-A-arm-actuator-priors` supersedes `…193243…`, which supersedes `…185608…`); records cite the newest run of a chain.

Expert v1's `training/expert/run.py` (decision 042) also takes `--supersedes RUN_ID`, on its `sim`, `ideal` and `render` commands (added to this page on 7 Dec 2026).

The real loop's runners (decision 046) take it too and write `power`: `python -m real.loop.stream` (the readiness gate's replayed stream) and `python -m real.loop.gate run` (the readiness gate's parts; a smoke with `--only` writes no line) (added to this page on 7 Dec 2026).

The student's gate runner (decision 050), `python -m training.eval.gates.student gate S2 --run-id ... --onnx ...`, takes it too and writes `power`; its line's `seeds` is `{"set": "S2"}` and its `metrics.evaluation` (the ONNX policy's sha256, the gate, the conditions) is what the once-per-policy guard reads. A run that stops part-way still writes its line, with `aborted` and no gate (added to this page on 7 Dec 2026).

The student's DAgger loop (decision 050, `training.student.dagger.run`) writes one line per round: `run_id` `<run id>-rNN`, `kind` train, `seeds` the round's list, `power`, and `metrics.stretch_rule`, the round's decision 043 block, which `training.student.stretch_rule.Ledger.read` reads for the cumulative count and the stop; the line is written before a stop is raised, and with `aborted` if the round's dataset failed part-way. A real run must name the registry (only a declared smoke or test run writes none); it takes no `--supersedes`, since a DAgger round is not re-run: a correction is a new run with a new run id (added to this page on 8 Dec 2026).

| Field | Type | Meaning |
| --- | --- | --- |
| `run_id` | string | `YYYYMMDD-HHMMSS-<phase>-<slug>` |
| `date` | string | ISO 8601 start time |
| `kind` | string | `train`, `eval`, `bench`, `study`, `calib` |
| `phase` | string | `A`–`E`, `HW` |
| `gate` | string or null | gate this run decides (`S1`, `B-stability`, …), else null. A partial or smoke run decides none: the Gate B scripts give a gate only over the gate's full episode set (from PR #17's fourth round, `gate_b.py score` only over seeds 20000–21999, each of its seed's kind, and B-throughput only over the fold seeds 20000–20999; `gate_b_depth.py` only over the first 50 fold shirts). A reading of earlier runs decides none unless every run it reads has a line here, every line of it clean, at the reading's robot-sim commit (from PR #17's fifth round: `gate_b.py score` and `gate_b_depth.py --source-run`, which also check the recorded candidate; B-throughput also needs the throughput run to reproduce the fold run's records). On the training cloth (decision 037, `--cloth emp256_m0.5_2k_mu_mem256`), Gate B runs in seed chunks whose lines decide none; `gate_b.py score --cloth ...` decides B-stability and B-layering, under Connor's 5 Dec layering ruling, only when the chunks cover seeds 20000–21999 exactly once, and `gate_b_depth.py --cloth ...` decides none (decision 036, amendment 3) |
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
| `supersedes` | string, optional | `run_id` of the earlier run this line corrects (see Corrections); absent on a first run |
| `power` | object, optional | the Mac's power state (`pmset -g batt`: source, charge, state) at the start and end of a timed run, `{"start": ..., "end": ...}`; on battery the same episodes ran 15–17% slower (flex study section 3.9). Written by `training/cloth/sweep.py` from decision 028's addendum on, by `training/cloth/render.py` from that addendum's review on (its renders `20261203-053823-B-flex-render` and `20261203-053933-B-flex-render` predate it), and by the Gate B runners `training/cloth/gate_b.py`, `gate_b_render.py`, `gate_b_browser.py` and, from PR #17's third round on, `gate_b_depth.py` (its first run `20261203-131112-B-gate-depth` predates it); absent on earlier lines. `training/cloth/fold_rate.py run --sequential` (decision 037's check on) adds `per_config`, the same pair for each configuration's own pool. Expert v1's `training/expert/run.py` (decision 042) writes it on every `sim`, `ideal` and `render` line |
| `decides` | string, optional | what the line decides, where the gate alone does not say it: `gate_b_browser.py`'s upper bound can rule the browser bar out (`"B-browser: FAIL, …"`, below 0.5×) but never pass it, so at or above 0.5× its line has gate null and `"decides": "nothing"` (from PR #17's fourth round; absent on its earlier lines); absent on other lines |
| `aborted` | string, optional | why the run stopped before it finished (a crash, a kill); its `metrics` cover only the output it wrote, `wall_time_s` runs to its last output, and the line is appended afterwards from that output with the run's own code. Absent on a run that finished |

**Reproducing a run.** Every line pins `bimanual_fold_commit`, and the tag `run/<run_id>` points at that commit. Re-run a line from its tag (`git checkout run/<run_id>`, with robot-sim at `robot_sim_commit`), not from `main`: later code may change defaults the run relied on. Decision 020 did so on 2 Dec 2026. It moved the Tier-1 zone from ±8 cm / ±20° to ±2 cm / ±7.5° (`training/garment/tier1.py`, the default grid of `geometry.zone_samples`). It also limited `training/studies/placement/study.py` to youth XS under decision 020's Gate A reading. Every placement-study line before `20261202-090309-A-arm-placement` (the first on decision 020's zone) used spec 1's zone and reproduces only from its tag. `checks.py` and the figure scripts read the zone from the `placement.json` or run they check.

## `heldout_seeds.json` — frozen evaluation seeds

Generated once by `make_heldout_seeds.py` and checked by `test_heldout_seeds.py`. Training, expert tuning and DAgger draw seeds only from `training_range`; every set lives in `reserved_range`. S1 is the first 50 seeds of S2.
