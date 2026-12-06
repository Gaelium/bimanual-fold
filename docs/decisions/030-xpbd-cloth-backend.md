# 030 — XPBD training cloth through robot-sim's `xpbd-serve`: the episode driver, the calibration, and a failed feasibility pre-check

- **Date:** 2026-12-03 (runs into 4 Dec)
- **Phase:** B (spec 6: bake-off candidate 2, XPBD in WGSL, floating grippers; decision 026's calibration of XPBD compliances and damping)
- **Status:** **Not adopted (Connor, 4 Dec 2026): XPBD work stopped; findings in robot-sim issue [#61](https://github.com/Gaelium/robot-sim/issues/61).** He chose flex `emp256_m0.5_2k` as the training cloth, with four amendments to Gate B (decision [036](036-connor-answers-gate-b.md); amended on 5 Dec 2026 to `emp256_m0.5_2k_mu_mem256`, decision [037](037-connor-answers-fold-rate.md)). robot-sim PR #58 (XPBD in Simulo) is parked as a draft, not merged. The study's numbers stand as evidence. The rest of this status is the record as it stood at the stop, when it was **Proposed**: the XPBD cloth at robot-sim `f84c02d` **fails the Gate B pre-checks on stability and layering** in all 14 training configurations tried on the flex grid's 50 starts; throughput passes as measured. Decision 026's stop-and-ask (XPBD unstable at a range end) and spec 6's fallback (neither candidate passes: stop and ask with the numbers) both apply, so the bake-off's next step is Connor's. Not a Gate B result.
- **Made in Connor's place:** yes, all of it: driving the XPBD cloth from Python through `xpbd-serve` with flex's episode code; how the calibration tests run on XPBD and the choices they lead to (40 substeps, the hang-fitted stretch compliance, B passed through unchanged); the stability definition; the candidates; the recommended configuration for the record; the frame-logged render. Connor's answers of 3 Dec (decision 029) are his own: throughput may be measured on more than 10 processes, the layering bar is read on the mean over episodes, off-table is not instability, XPBD's fold driver and episode server come first. Not adopting XPBD is also his (4 Dec 2026, decision [036](036-connor-answers-gate-b.md)).
- **Commits / runs:** PR `training/xpbd-feasibility`. Lock moved to robot-sim `f84c02d` (the head of `feat/bimanual-fold`; it descends from PR #17's `6ff624c`). *Since the rebase onto main (5 Dec 2026):* this PR no longer moves the lock. `main` pins `de51b86`, which descends from `f84c02d`, and the registry lines of these runs keep `f84c02d`, the commit they ran at. Code: `training/cloth/xpbd_client.py`, `xpbd_episode.py`, `xpbd_calibration.py`, `xpbd_sweep.py`, `xpbd_render.py`; flex's fold motion and grasp draws factored out of `scripted_fold.py` and `grasp.py` for both backends (flex's command trace pinned by `tests/test_fold_motion.py`). Tests: `tests/test_xpbd_client.py`, `test_xpbd_episode.py`, `test_xpbd_calibration.py`, `test_xpbd_sweep.py`, `test_xpbd_render.py`, `test_fold_motion.py`. Runs: `20261203-230032-B-xpbd-calibration`, `20261203-234816-B-xpbd-grid`, `20261204-004507-B-xpbd-grid`, `20261204-002604-B-xpbd-throughput`, `20261204-003209-B-xpbd-throughput`, `20261204-004158-B-xpbd-throughput`, `20261204-002317-B-xpbd-render`. Study: [XPBD feasibility](../studies/xpbd-feasibility.md).

## Context

Spec 6's bake-off takes "the first that passes Gate B": 1. MuJoCo flex, 2. XPBD in WGSL. Decision 029 (PR #17, Proposed) finds flex `emp256_m0.5_2k` failing Gate B on the depth render, throughput (423.8 per hour on 14 processes) and the browser, and continues the bake-off with XPBD; Connor's answer 5 puts XPBD's fold driver and episode server first. robot-sim's `feat/bimanual-fold` carries the XPBD cloth (`src/clothXpbd`) and an episode server, `xpbd-serve` (protocol v1: JSON lines on stdio, a lockstep GPU batch per process, attachment grasp, floating jaws or full arms), whose own document lists a known issue: about half the fold steps explode, cause not isolated.

Decision 026: "XPBD compliances are calibrated with the same cantilever and hang tests. Damping has no prior: Phase B records the range it needs for stability in its own decision before the first gate run", and finding the XPBD cloth unstable at a range end is a stop-and-ask, not a narrowing.

This item is a feasibility study, like flex's (decision 028): 50 seeds per configuration on flex's grid starts, not Gate B (PR #17's seeds 20000–21999 are left untouched: XPBD is not calibrated or tuned on them).

## Options and decisions

### 1. Driving the XPBD cloth: `xpbd-serve` from Python, with flex's episode

1. A Python or Node re-implementation of the episode on top of robot-sim's solver. Two copies of the fold would drift.
2. **`xpbd-serve` driven by Python (chosen).** The fold plan, pick and place points, TCP rotations, phase times and carry path come from the functions flex's episode uses (`scripted_fold.plan_fold_motion`, `path_point`, factored out of `Episode.fold_step`; a SHA-256 of flex's whole command trace pins the refactor). Each fold step becomes one `step` request per env with keyframes on step boundaries (the carry sampled at up to 180 points: at most 239 keyframes against the server's 256). The grasp volume is flex's; miss and slip are drawn on the client by flex's own draw (`grasp.draw_grasp`) and sent as `draws`. The metric and layering functions are flex's. The client sizes the server's request cap from the batch, refuses oversized lines itself, and raises on refusals, a dead server and timeouts.

The frame-logged render splits a fold step into 2-step commands; each command gets a keyframe at its end on the line between the timeline's neighbours, so the chunked motion is the one-command motion, and the render compares its episode with the recorded run (seed 1023 matched to the last digit).

### 2. Stability: the server's `exploded` (edge ≥ 2×) or a vertex beyond 3 m

The server flags an env when an edge reaches 2× its rest length or a vertex goes non-finite; the driver adds flex's 3 m bound. An exploded env stops and its later folds have no layering reading. Off-table is reported apart (Connor's answer 4).

### 3. Stretch: calibrate the compliance by the hang, at 40 substeps

With one XPBD iteration per substep, the solver adds h² Σ w |∇C|² to every compliance, so α means a different cloth at each substep count: the nominal youth XS hung by its shoulders stretches 4.02%, 1.07% and 0.21% at α = 0 with 10, 20 and 40 substeps. Decision 026's 0.77–4.03% (nominal 2.9%) is reachable in full only at 40 substeps: α = 0.004829, 0.02637 and 0.03879 m/N (checked: 0.770%, 2.894%, 4.025%). 20 substeps reaches 2.9% (α = 0.01857) and 4.03% but not the low end; 10 substeps reaches only the high end at α = 0. **Chosen: 40 substeps, α from the hang.**

### 4. Bending: B passed through unchanged

The cantilever (ASTM D1388, read through the inextensible heavy elastica) on fine strips (8 cells per bending length) reads B × 0.25 at nominal and B × 0.37 at the high end at 40 substeps, softer at fewer (the same extra compliance, larger for short edges). At the garment's 1.97 cm spacing the strips read stiffer: bending length 1.74 cm against 1.125 cm at nominal (+55%) at 40 substeps; but there the overhang is 1–2 cells, which decision 026 already found too coarse for the test. A B rescaled to either reading would fit a test the garment's mesh cannot resolve. **Chosen: decision 026's B unchanged, the readings recorded** (study section 3.1); the hardware phase's bending length decides.

### 5. Damping: no stable value found

The calibration's static tests use 10/s (it does not move a static equilibrium); without cloth–cloth contact the hang settles there (fastest vertex 0.001–0.013 m/s after 8 s), with it the hang never settles (0.17–1.04 m/s). In the fold, 1/s, 5/s and 20/s keep 0, 1 and 4 of 50 episodes stable. **None of the values tried gives stability, so no range is recorded as needed;** damping is not what fails.

### 6. Contact and the rest of the solver: varied one at a time

From the calibrated `s40_cal`: substeps (10, 20, 40), decision 026's hang range ends, detection every 4 substeps, damping 5 and 20/s, collision thickness 1 mm, the friction prior's low ends, no jaw colliders, contact capacity 64 (the server's maximum), and no cloth–cloth contact as a diagnostic. Study sections 3.2–3.3 have every number.

### 7. The configuration for the record: `s40_cal_detect4`

40 substeps, contact detection every 4, α = 0.02637 m/N, decision 026's B, damping 1/s, the server's contact defaults, the stock jaws. It is the calibrated configuration with the one change that measurably helps (crossings after the start settle 35% against 73%). It fails: 5/50 stable, 77.1% / 85.3% / 90.4% inside another layer after the three folds, 0/50 folds; 632–784 episodes per hour measured on the whole machine, upper bounds since most episodes exploded.

## Evidence

| Run | Code | Content |
| --- | --- | --- |
| `20261203-230032-B-xpbd-calibration` | `1fac8ca` | cantilever strips and the two-point hang at 10, 20, 40 substeps; α grid and fits; the hang with self-contact |
| `20261203-234816-B-xpbd-grid` | `91806ba` | 11 configurations × seeds 1000–1049, one GPU batch each (two earlier attempts stopped on driver bugs, not recorded) |
| `20261204-004507-B-xpbd-grid` | `dad6b6f` | contact capacity 64 (3 configurations) and damping 20/s, same seeds |
| `20261204-002604-B-xpbd-throughput` | `0fad6d8` | `s40_cal_detect4`, 1 × 64: 632 episodes per hour |
| `20261204-003209-B-xpbd-throughput` | `fe42a69` | `s40_cal_detect4`, 4 × 32: 784 per hour |
| `20261204-004158-B-xpbd-throughput` | `2ccb427` | `s40_cal`, 1 × 64: 1,305 per hour |
| `20261204-002317-B-xpbd-render` | `d2b816d` | seed 1023, `s40_cal_detect4`: first fold (rig top camera, 3/4 view) and the hem fold beside flex `elliptic_margin` |

| Configuration (50 seeds) | Stable | Inside another layer after the start settle | After folds 1 / 2 / 3 (mean; episodes measured) | Folds |
| --- | --- | --- | --- | --- |
| `default` (server defaults: 10 substeps, α 0) | 0/50 | 7.2% | 39.6% (34) / 71.2% (20) / — | 0/50 |
| `s40_cal` (nominal) | 0/50 | 72.8% | 94.7% (17) / 97.5% (3) / — | 0/50 |
| `s40_cal_hang_low` / `_high` (range ends) | 10/50 / 0/50 | 59.7% / 81.3% | 91.7% / 94.8% / 97.1%; 96.6% / — / — | 0/50 |
| **`s40_cal_detect4`** | **5/50** | **35.0%** | **77.1% (43) / 85.3% (37) / 90.4% (5)** | **0/50** |
| `s40_cal_detect4_cap64` | 9/50 | 34.5% | 75.9% (48) / 85.2% (41) / 89.5% (9) | 0/50 |
| `s40_cal_nojaw` | 20/50 | 72.8% | 94.9% (41) / 96.7% (26) / 97.6% (21) | 0/50 |
| `s40_cal_noself` (diagnostic) | 2/50 | 93.6% (93.1% within a thickness, 2.6% piercing) | 89.7% / 90.4% / 95.2% | 0/50 |
| flex `elliptic_margin` | 50/50 | 0.6% | 4.00% / 8.96% / 22.80% | 39/50 |
| flex `emp256_m0.5_2k` | 50/50 | 0.07% | 0.19% / 0.30% / 0.62% | 8/50 |

The other configurations (20 substeps, damping 5 and 20/s, 1 mm thickness, the friction low ends, capacity 64 at the defaults and at `s40_cal`) are in the study; none keeps more than 4/50 stable or gets the first fold under 38%.

## What would reverse it

*Since 4 Dec 2026: Connor chose flex (decision [036](036-connor-answers-gate-b.md)) and stopped XPBD work in this run. robot-sim issue [#61](https://github.com/Gaelium/robot-sim/issues/61) holds the findings below and the stale-contact lead for later; a fix there and this study passing at a new pin would be a reason to ask him again. The list below is the record at the stop.*

- **robot-sim changes to the XPBD cloth**: a cloth–cloth contact that does not push the layers through each other at 20–40 substeps, and a grasp attachment that does not tear a many-layered stack (without cloth–cloth contact 44 of 50 episodes explode in the hem fold; three scratch probes find its grasps holding 4–8 layers of a crumpled shirt and passing 2× during the close or as the two grippers converge). Then this study re-runs at the new pin, and a pass goes on to Gate B on decision 029's seeds.
- **Connor's choice at the stop**: flex `emp256_m0.5_2k` (decision 029) or another candidate instead of XPBD.
- **The hardware phase's measurements** replace the calibration targets (hang sag, bending length) and so the compliance and the bending choice of section 4.
- **A solver with more than one iteration per substep** (or a warm-started multiplier) changes the substep dependence of section 3, and the calibration is redone.
