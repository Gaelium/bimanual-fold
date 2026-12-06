# Flex fold rate: why the patch configurations fold less often

Phase B follow-up, before Phase D. Connor's instruction of 4 Dec 2026 (decision 036, in PR #18; quoted from this item's brief): "Before Phase D, find out why the patch configurations fold less often (35% vs elliptic_margin's 78%, always on footprint IoU). Test first: emp256_m0.5_2k with elliptic cones and decision 026's cloth-cloth friction (0.404) on 50 seeds. Then score ideal kinematic folds with the metric to rule it out. The expert's >= 90% gate stands."

Code: `training/cloth/fold_rate.py` (runs with step-boundary states, ideal kinematic folds, IoU loss by edge, landing errors, the paired test), four candidates in `training/cloth/sweep.py` (`FOLD_RATE_CANDIDATES`: Connor's test, the same with a larger MuJoCo arena, and two hem-arc script variants of the Gate B cloth), `--notes` and the lock's robot-sim commit in `training/cloth/render.py`; figures and tables from `figures/flex_fold_rate.py`; tests `tests/test_flex_fold_rate.py`. Nothing in the scene, the fold script, the metric or any bar changed.

## Verdict

- **The metric, the target and the fold lines are not the cause.** Folding every start exactly along the scripted fold's three lines, with no physics and one fabric thickness between layers, passes spec 1's metric on 50 of 50 starts in every variant, on both garments (IoU median 0.934–0.961, lowest 0.870; area ratio at most 0.225). Run `20261204-200649-B-flex-ideal-fold`.
- **The cause is frictionless cloth–cloth contact once the layers can no longer pass through each other.** `elliptic_margin` is frictionless too, but its layers cross (22.8% of vertices inside another layer after the hem fold, on these seeds), and the crossed layers plausibly hold the flaps in place, acting like friction (not measured directly; section 3). The patches stop the crossing (0.62%), and the frictionless layers then slide: when the right side is folded over the left, the left side is pushed back out past its line, and the hem carry spreads the right side and the collar. The Gate B cloth's folded shirt ends with 215 cm² of cloth outside the target on average against 96 cm² for `elliptic_margin`. Missed target area is about the same (47 against 58 cm²).
- **Connor's test, as literally configured, overflows MuJoCo's constraint memory.** With cloth–cloth friction on (contact dimension 3, so three constraint rows per cloth–cloth contact instead of one), the 64 MB arena of decision 028's scene overflows in the start settle of 39 of 50 episodes (`mjWARN_CNSTRFULL` on 111 steps: 3 in each of 36 episodes, 1 in each of 3). On an overflowing step MuJoCo does not just leave out the extra rows: it clears every constraint row of that step, so the table contacts, every cloth–cloth contact and the cloth's edge equality constraints all vanish for that step (section 1). The layers fall through each other (15.5% / 15.3% / 16.1% of vertices inside another layer after the three folds), and those episodes fail decision 029's stability test (no MuJoCo warning). Its 31 of 50 folds are not a valid measurement of friction. Run `20261204-192313-B-flex-fold-rate`.
- **With a 256 MB arena, the only further change, friction alone raises the Gate B cloth from 8 to 38 folds of 50** (33 gained, 3 lost, exact p = 2.3 × 10⁻⁷), level with `elliptic_margin`'s 39 of 50 on the same starts (4 gained, 5 lost, p = 1.0). No MuJoCo warning, no NaN, no explosion; worst rest stretch 1.056 at the start and 1.247 folded. Run `20261204-194012-B-flex-fold-rate`.
- **It costs layering and speed.** After the hem fold, 1.13% of vertices are inside another layer on the mean (25 of 50 episodes at or over 1%), against 0.62% (10 of 50) without friction: above Gate B's 1% bar on these 50 starts. Throughput halves: 192 episodes per hour on 10 processes against 407 for the Gate B cloth in the same session, so about 9,200 against 19,500 episodes in the 48 hours of Connor's data budget (decision 036; a 50-episode, nominal-material measurement).
- **A script change of the kind the brief allows does not do it.** With the cloth unchanged, lowering the hem fold's arc from 0.8 to 0.4 or 0.2 of half the carry gives 11/50 and 10/50 (p = 0.55 and 0.73 against 8/50).
- **Friction is a change to the training cloth Connor accepted, so it is not adopted.** The question for Connor is at the end; he answered it with (a) on 5 Dec 2026 (the dated note there).

## 0. What the records say (no new runs)

Spec 1's fold metric (`training/eval/fold_metric.py`) has four conditions: footprint IoU with the target rectangle ≥ 0.70, footprint area ≤ 40% of the flat footprint, on the table, ≤ 12 steps. Per episode, from the recorded metric fields (`python -m training.cloth.fold_rate facts`):

| Run | Configuration | Seeds, material | Folds | Failing conditions | IoU median | Area ratio median (max) |
| --- | --- | --- | --- | --- | --- | --- |
| `20261203-094338-B-gate-fold` (Gate B, decision 029, PR #17) | `emp256_m0.5_2k` | 20000–20999, randomized | 350/1000 | IoU only: 624; IoU and area: 26; table 0; steps 0 | 0.664 | 0.280 (0.496) |
| `20261202-182144-B-flex-grid` (decision 028) | `elliptic_margin` | 1000–1049, nominal | 39/50 | IoU only: 11 | 0.776 | 0.233 (0.307) |
| `20261202-182144-B-flex-grid` | `base` | 1000–1049, nominal | 39/50 | IoU: 10; table: 1 | 0.764 | 0.219 (0.270) |
| `20261202-145554-B-flex-grid` | `elliptic_friction` (base + elliptic cones + cloth–cloth friction, no margin, no patches) | 1000–1049, nominal | 42/50 | IoU only: 8 | 0.790 | 0.209 (0.257) |
| `20261203-040258-B-flex-layer-grid` (decision 028 addendum) | `emp256` (1,500 vertices) | 1000–1049, nominal | 22/50 | IoU only: 28 | 0.687 | 0.273 (0.348) |
| `20261203-040747-B-flex-layer-grid` | `emp256_m0.5_2k` | 1000–1049, nominal | 8/50 | IoU only: 42 | 0.645 | 0.291 (0.375) |
| `20261203-052359-B-flex-layer-replicate` | `elliptic_margin` | 6000–6049, nominal | 36/50 | IoU only: 14 | 0.750 | 0.239 (0.293) |
| `20261203-051216-B-flex-layer-replicate` | `emp256_m0.5_2k` | 6000–6049, nominal | 21/50 | IoU only: 29 | 0.687 | 0.281 (0.382) |

- **Yes, always on footprint IoU.** Every failure of the patch configurations fails the IoU condition; in Gate B's fold run 26 of the 650 failures also fail the area condition (area ratio above 0.40), and none fails on the table or the step count. The only non-IoU failure in these records is `base`'s one shirt off the table.
- **35% against 78% mixes two experiments.** Gate B's 35% (350 of 1,000) is on randomized material and seeds 20000–20999; `elliptic_margin`'s 78% (39 of 50) is decision 028's grid, nominal material, seeds 1000–1049. Like for like, the Gate B cloth folds 8 of 50 on the grid's seeds and 21 of 50 on seeds 6000–6049, against 39 and 36 of 50 for `elliptic_margin`.
- **In Gate B's run, bending stiffness decides most of it.** By quartile of the drawn bending rigidity: 52%, 51%, 30% and 7% fold (130, 127, 75, 18 of 250). Table friction (30–40%), areal density (31–40%) and Poisson ratio (32–36%) matter little. By tuck: 45% untucked, 28–33% with the left sleeve or a hem corner tucked, 8% with the right sleeve tucked. (Tables from `figures/flex_fold_rate.py`, Gate B's logged final states read as records; no Gate B seed was run again.)

### Contact settings

| Setting | `elliptic_margin` | `emp256_m0.5_2k` (Gate B cloth) | Connor's test, `emp256_m0.5_2k_mu` | `emp256_m0.5_2k_mu_mem256` |
| --- | --- | --- | --- | --- |
| Garment | 1,500-vertex target | 2,000-vertex target (1,946–1,998) | same | same |
| Friction cone | elliptic | elliptic | elliptic (already) | elliptic |
| Cloth–cloth contact dimension | 1 (frictionless) | 1 (frictionless) | **3** | **3** |
| Cloth–cloth friction in the MJCF | 0.404 0.005 0.0001, inactive at dimension 1 | same, inactive | same, **active** | same, active |
| Contact solref / solimp | (0.01 s, 1) = 2 × timestep / (0.95, 0.99, 0.5 mm, 0.5, 2) | same | same | same |
| Margin (vertex spheres, shirt flex) | 0.3 mm | 0.3 mm | 0.3 mm | 0.3 mm |
| Gap | 0 | 0 | 0 | 0 |
| Collision-only patches | none | 16 × 8 per panel (194–216 patches on these seeds), radius 0.5 mm, margin 0.5 mm, contype = conaffinity = 4 | same, at dimension 3 | same |
| Table | dimension 3, μ 0.4557, priority 1; no margin of its own (0), so cloth–table contacts (the vertex spheres; the flex's triangles never touch the table) use the cloth's 0.3 mm (`training/cloth/scene.py` gives the table no margin; in the compiled model every table contact's `includemargin` is 0.3 mm, both cloths, seed 1000, checked 5 Dec) | same | same | same |
| MuJoCo arena (`<size memory>`) | 64 MB | 64 MB | 64 MB | **256 MB** |

Elliptic cones were already in place in `emp256_m0.5_2k`. Decision 026's 0.404 was already written into every cloth geom, but at contact dimension 1 MuJoCo ignores it. So Connor's test changes exactly one thing: the cloth's contact dimension, 1 → 3, on the vertex spheres, the shirt flex and the patches (`FOLD_RATE_CANDIDATES` in `training/cloth/sweep.py`; a test checks that nothing else differs).

## 1. Connor's test

Seeds 1000–1049: decision 028's grid seeds (training seeds, 23 tucked). They pair each new episode with the recorded episodes of `elliptic_margin` (`20261202-182144-B-flex-grid`) and `emp256_m0.5_2k` (`20261203-040747-B-flex-layer-grid`). The registry holds only study runs on them (all of kind `study`: decision 028's full runs, grids and layer grids, its five-seed layer screens on 1000–1004 and its renders on seeds 1019, 1024 and 1044, and this item's runs and renders); none of Gate B's seeds 20000–21999 and no reserved held-out seed is used. Both references were run again with the new step-boundary recorder, and both reproduce their recorded episodes exactly, 50 of 50 (same metric fields; the recorder changes nothing).

| Run | Configuration | Folds (Wilson 95%) | Failing | Paired with the Gate B cloth: gained / lost, exact p | Paired with `elliptic_margin` |
| --- | --- | --- | --- | --- | --- |
| `20261204-200312-B-flex-fold-rate` | `elliptic_margin` (reference, reproduced) | 39/50 (0.65–0.87) | IoU: 11 | +32 / −1, p = 7.9 × 10⁻⁹ | — |
| `20261204-195549-B-flex-fold-rate` | `emp256_m0.5_2k` (reference, reproduced) | 8/50 (0.08–0.29) | IoU: 42 | — | +1 / −32, p = 7.9 × 10⁻⁹ |
| `20261204-192313-B-flex-fold-rate` | Connor's test, 64 MB arena | 31/50 (0.48–0.74) | IoU: 19 | +28 / −5, p = 6.6 × 10⁻⁵ | +5 / −13, p = 0.096 |
| `20261204-194012-B-flex-fold-rate` | the same, 256 MB arena | 38/50 (0.63–0.86) | IoU: 12 | +33 / −3, p = 2.3 × 10⁻⁷ | +4 / −5, p = 1.0 |

Exact p: two-sided binomial test on the discordant seeds (`fold_rate.paired`). Every failure in every run fails on IoU only.

| Run | MuJoCo warnings | NaN / explosions / errors | Worst rest stretch: start / folded | Peak stretch | Inside another layer after folds 1 / 2 / 3, mean (episodes ≥ 1%) | Solver iterations, mean | Episodes per hour, 10 processes | Power |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `elliptic_margin` | 0 | 0 / 0 / 0 | 1.054 / 1.133 | 2.89 | 4.0% (47) / 9.0% (50) / 22.8% (50) | 81.6 | 833 | AC, 73% → 70% |
| `emp256_m0.5_2k` | 0 | 0 / 0 / 0 | 1.059 / 1.188 | 2.43 | 0.19% (3) / 0.30% (3) / 0.62% (10) | 89.1 | 407 | AC, 78% → 73% |
| Connor's test, 64 MB | **111 `mjWARN_CNSTRFULL` in 39 episodes** | 0 / 0 / 0 | 1.256 / 1.244 | 2.57 | 15.5% (38) / 15.3% (38) / 16.1% (48) | 98.2 | 189 | AC, 100% → 88% |
| the same, 256 MB | 0 | 0 / 0 / 0 | 1.056 / 1.247 | 2.60 | 0.27% (2) / 0.33% (2) / **1.13% (25)** | 91.3 | 192 | AC, 88% → 78% |

All four runs were in one session on AC power, one after another, 10 processes each (the memory rule's cap). The runs record each phase's last state as float32, so the figures below read the step boundaries without re-running anything.

**The arena overflow.** MuJoCo's warning, printed once per overflowing episode in the run's stdout log (`../bimanual-fold-raw/runs/20261204-192313-B-flex-fold-rate/stdout.log`, 39 warning lines of its 168; copied into the run folder the registry line's `logs` name from the agent's scratch on 5 Dec, after the line was written), reads "Insufficient arena memory for the number of constraints generated. Increase arena memory allocation above 64M bytes", at Time = 0.0250 s of the start settle in 36 episodes and 0.0300 s in 3. The episodes' warning counts (`warnings` in `episodes.jsonl`) put the overflow on 111 steps: 3 in each of 36 episodes, 1 in each of 3. Each frictionless contact is one constraint row; with an elliptic cone at dimension 3 it is three (MuJoCo's Computation chapter gives condim 1 as "1 for elliptic, 1 for pyramidal" and condim 3 as "3 for elliptic, 4 for pyramidal"; https://mujoco.readthedocs.io/en/stable/computation/index.html, fetched 2026-12-05). Only the cloth–cloth contacts change: the table's contacts are at dimension 3 already (the table geom has `condim="3"` and `priority="1"`, `training/cloth/scene.py`), and the cloth's edge equality rows do not change. So the largest constraint count in an episode (`nefc_max`) rose from 31,179 (Gate B cloth) to 75,610 with friction and room for every row (256 MB), about 2.4 times.

**What MuJoCo does on an overflowing step.** It does not stop adding constraints; it clears every constraint row of that step. In MuJoCo 3.7.0, `arenaAllocEfc` (`src/engine/engine_core_constraint.c`) calls `mj_warning(d, mjWARN_CNSTRFULL, d->narena)` when an allocation fails, then `mj_clearEfc(d)`, and returns; `mj_clearEfc` (`src/engine/engine_memory.h`) sets `nefc` to 0 and keeps the contact list (https://raw.githubusercontent.com/google-deepmind/mujoco/3.7.0/src/engine/engine_core_constraint.c and https://raw.githubusercontent.com/google-deepmind/mujoco/3.7.0/src/engine/engine_memory.h, fetched 2026-12-05). `tests/test_flex_fold_rate.py::test_arena_overflow_clears_every_constraint_row_of_the_step` shows it on the pinned 3.7.0 with a toy scene (400 overlapping spheres at contact dimension 3 on a plane, one equality constraint): with a 3 MB arena every step keeps its 1,160 contacts in the list but has no constraint row and no constraint force, where a 64 MB arena has 3,483 rows. So on those 111 steps the table contacts, every cloth–cloth contact and the cloth's edge equality constraints all vanished, not only the extra contact rows. The 39 overflowing episodes' worst rest stretch at the start is 1.256, against 1.055 in the 11 clean ones, and they had 21.8% of vertices inside another layer after the start settle alone (the 11 others 0.17%). They folded 27 of 39; the 11 clean episodes folded 4 of 11. The run's `nefc_max` counts only the steps whose rows fit: 50,018–65,491 in the 39 overflowing episodes and 56,176–65,581 in the 11 clean ones (the run's largest, 65,581, is a clean episode's). The 256 MB variant changes the arena only (a test checks it), and its workers used about 0.6 GB each when sampled three minutes into the run (an informal look at the process list; the sample was not logged).

## 2. Ideal kinematic folds

`python -m training.cloth.fold_rate ideal` folds each start state along the scripted fold's own three lines (`flat_shirt.fold_lines`: x = −W/4, x = +W/4, then y = 0, in the shirt's starting frame, as `scripted_fold.plan_steps` places them). Each fold mirrors the moving side across its line and lifts it to one fabric thickness (0.8345 mm, decision 026) above the top of the stack beneath. No physics. The final positions go through `fold_metric.evaluate` exactly as `run_episode` calls it (a test checks the two agree on a simulated episode). Four variants: the flat rest shape or the actual start state (wrinkles and any tuck), mirrored like the script's `sleeve_place = "mirror"`, or with `flat_shirt.fold_map`'s sleeve fold-back into the band.

| Garment / variant | Folds | IoU median (min–max) | Area ratio median (max) | 1 − IoU charged to left / right / hem-fold line / collar |
| --- | --- | --- | --- | --- |
| 1,500 v., start state, mirrored | 50/50 | 0.937 (0.886–0.961) | 0.216 (0.224) | 0.037 / 0.015 / 0.012 / 0.002 |
| 1,500 v., start state, fold-back | 50/50 | 0.955 (0.938–0.968) | 0.209 (0.215) | 0.015 / 0.015 / 0.012 / 0.002 |
| 2,000 v., rest shape, mirrored | 50/50 | 0.941 (0.889–0.965) | 0.218 (0.225) | 0.041 / 0.013 / 0.010 / 0.002 |
| 2,000 v., start state, mirrored | 50/50 | 0.944 (0.893–0.972) | 0.217 (0.225) | 0.036 / 0.013 / 0.010 / 0.002 |
| 2,000 v., start state, fold-back | 50/50 | 0.961 (0.942–0.973) | 0.210 (0.217) | 0.013 / 0.013 / 0.010 / 0.002 |

(Three of the eight variants are not shown; all eight are in the run's summary. The three are rest-shape rows, and their medians are within 0.003 of the matching start-state rows': 0.934 and 0.955 for the 1,500-vertex garment mirrored and folded back, 0.961 for the 2,000-vertex garment folded back. Their lowest starts differ more: the 1,500-vertex rest shape, mirrored, has the lowest IoU of all eight variants, 0.870, against 0.886 from the start state.) Even the worst start's ideal fold (IoU 0.870) is 0.17 above the 0.70 bar, so the metric, the target rectangle and the fold lines are consistent: a fold along the script's lines passes. The left edge costs most because the mirrored left sleeve sticks out past x = −W/4 (1.9 cm at the 95th percentile); folding the sleeves back into the band removes it.

## 3. Diagnosis

**Where the IoU is lost.** `fold_rate.iou_loss` rasterizes the final footprint and the target at 1 mm and charges every cell of the union that is not in the intersection to the nearest target edge, so the four charges add up to 1 − IoU.

| Configuration | 1 − IoU, mean | Charged to left / right / hem-fold line / collar line | Cloth past the edge, 95th percentile (median over episodes, cm): left / right / collar | Cloth outside / target missed (mean, cm²) |
| --- | --- | --- | --- | --- |
| Ideal fold of the same starts (2,000 v.) | 0.061 | 0.036 / 0.013 / 0.010 / 0.002 | 1.9 / 0.0 / 0.0 | 15 / 17 |
| `elliptic_margin` | 0.247 | 0.086 / 0.075 / 0.044 / 0.042 | 2.5 / 2.3 / 1.4 | 96 / 58 |
| `emp256_m0.5_2k` | 0.356 | **0.149 / 0.101** / 0.042 / **0.064** | **5.2 / 3.3 / 2.5** | **215** / 47 |
| Connor's test, 64 MB | 0.289 | 0.102 / 0.074 / 0.065 / 0.048 | 3.0 / 1.7 / 1.8 | 112 / 75 |
| the same, 256 MB | 0.247 | 0.076 / 0.073 / 0.048 / 0.051 | 2.1 / 2.1 / 2.0 | 96 / 61 |
| Gate B fold run, its 350 folds | 0.255 | 0.095 / 0.082 / 0.035 / 0.043 | 3.1 / 2.9 / 1.9 | 136 / 37 |
| Gate B fold run, its 650 failures | 0.390 | 0.165 / 0.116 / 0.043 / 0.067 | 5.9 / 4.2 / 2.8 | 261 / 49 |

The Gate B cloth does not fall short of the target; it overflows it. Its folded shirt is too wide and too long: the excess is cloth past the side lines (5.2 cm on the left) and past the collar, while the target area it leaves uncovered is the smallest of the four configurations. The same shape holds in Gate B's own 1,000 episodes. With friction the excess falls to `elliptic_margin`'s (96 cm²).

**When it happens.** The runs keep each phase's last state, so the same rasters can be read fold by fold (`figures/flex_fold_rate.py --phase-table`, `fold_rate.side_overflow`; no simulation). Cloth past a side line is counted over the whole shirt, above and below the hem-fold line, because the hem fold later lays the lower half onto the upper half. Cloth past the collar is the part of the final measure charged to the collar line.

| Configuration | Past the left line (cm², mean): after the left fold → after the right fold → end of the hem carry → final | Past the right line: after the right fold → end of the hem carry → final | Past the collar line: end of the hem carry → after release → final | Left side past its line after the right fold, 95th pct. (median, cm): below / above the hem-fold line |
| --- | --- | --- | --- | --- |
| `elliptic_margin` | 0 → 57 → 40 → 44 | 4 → 35 → 37 | 35 → 31 → 15 | 1.0 / 1.7 |
| `emp256_m0.5_2k` | 2 → **140** → 86 → 102 | 12 → **69** → 71 | 38 → 50 → 45 | **4.0 / 4.2** |
| friction, 256 MB | 0 → 40 → 34 → 33 | 2 → 30 → 35 | 34 → 36 → 28 | 0.0 / 2.4 |

Two moments make the difference:

- **The right side fold pushes the left side back out.** Right after its own fold the left side is inside its line in every configuration. During the right side fold, when the right flap and sleeve are laid over it, the Gate B cloth's left side moves back out past x = −W/4: 140 cm², reaching 4.0 cm past the line below the hem-fold line and 4.2 cm above it (95th percentile, medians), against 57 cm² for `elliptic_margin` and 40 with friction. The hem fold then lays the lower half's overflow onto the upper half's.
- **The hem carry spreads the right side and the collar.** While both grippers still hold the hem, the cloth past the right line grows from 12 to 69 cm² (`elliptic_margin` 4 to 35, friction 2 to 30). After release the Gate B cloth's collar overflow does not settle back as the others' does (50 → 45 cm², against 31 → 15 and 36 → 28).

**Do the patches change how the flap lands?** Not where the grippers put it: at the end of each carry the gripped points are within 0.4 cm of their targets along the fold in every configuration (medians, `fold_rate.landing`). They change what the cloth already folded does when the next flap arrives. Without friction, and with the layers kept apart, a folded side slides out from under the flap laid over it, and the stack does not settle back inside the collar line. `phases.png` shows one start fold by fold (seed 1023, a typical failure: among the starts that both `elliptic_margin` and the friction run fold, its IoU, 0.638, is the nearest to the median of the Gate B cloth's 42 failures, 0.638). The same start with friction (256 MB) ends at IoU 0.85.

![Seed 1023 fold by fold](flex-fold-rate/phases.png)

![Final footprints of six starts the Gate B cloth fails and elliptic_margin folds](flex-fold-rate/overlays.png)

![Where the IoU is lost](flex-fold-rate/iou-loss.png)

Clips (`media/clips/`, seed 1023): `flex-fold-rate-fail-1023-top.mp4` (Gate B cloth, IoU 0.64; render run `20261204-202212-B-flex-render`) and `flex-fold-rate-friction-1023-top.mp4` (friction, 256 MB arena, IoU 0.85; `20261204-202336-B-flex-render`), each with a 3/4 view and final stills. Both renders reproduce their run's record for that seed (IoU 0.6378 and 0.8500). Their 16 manifest rows first carried `render.py`'s default scene label, "(decision 028 addendum)"; on 5 Dec it was corrected by hand to "flex scripted fold (decision 028), candidate … (flex fold-rate study)", and `render.py` now takes `--scene` for later renders.

**Script-only variants (cloth unchanged).** Since part of the overflow arrives during the hem carry, the hem fold's arc was lowered, with the side folds and everything else as decision 028 has them (`FoldScript.hem_arc_height_ratio`, an existing field; decision 028's addendum tried only higher and slower hem carries, for layering). Same 50 starts, 10 processes, AC power.

| Run | Hem arc (peak / half the carry) | Folds (Wilson 95%) | Paired with the Gate B cloth (8/50) | Paired with `elliptic_margin` (39/50) | Inside another layer after folds 1 / 2 / 3, mean (episodes ≥ 1%) | Worst rest stretch, folded | Episodes per hour |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204-195549-B-flex-fold-rate` | 0.8 (decision 028) | 8/50 (0.08–0.29) | — | +1 / −32, p = 7.9 × 10⁻⁹ | 0.19% (3) / 0.30% (3) / 0.62% (10) | 1.188 | 407 |
| `20261204-211306-B-flex-fold-rate` | 0.4 | 11/50 (0.13–0.35) | +7 / −4, p = 0.55 | +0 / −28, p = 7.5 × 10⁻⁹ | 0.19% (3) / 0.30% (3) / 0.62% (6) | 1.179 | 428 |
| `20261204-212008-B-flex-fold-rate` | 0.2 | 10/50 (0.11–0.33) | +5 / −3, p = 0.73 | +1 / −30, p = 3.0 × 10⁻⁸ | 0.19% (3) / 0.30% (3) / 0.80% (12) | 1.243 | 415 |

Neither helps; every failure is still on IoU (39 and 40). No warning, NaN or explosion in either.

**Why `elliptic_margin` folds without friction.** Its layers interpenetrate: 22.8% of vertices are inside another layer after the hem fold, and every episode is over 1%. Vertices caught inside a neighbouring layer cannot slide freely over it, which plausibly acts like friction (not measured directly). Decision 028's records agree: `elliptic_friction` (no patches, friction on) folds 42 of 50 on the same starts. The patches were added to stop exactly that crossing (decision 028 addendum), so they also removed the only thing that held a frictionless flap in place.

## 4. Recommendation

What raises fold success: turn on decision 026's cloth–cloth friction in the Gate B cloth (contact dimension 3), with the MuJoCo arena raised to 256 MB so that every step's constraint rows fit. On these 50 starts it takes the scripted fold from 8 to 38 folds (76%), level with `elliptic_margin`. That is a change to the training cloth Connor accepted at Gate B, so it is **not adopted here**. Gate B as Connor's 4 Dec amendments set it (decision 036: throughput becomes a data budget of 48 hours of Mac compute, the 0.5× browser bar and the depth render leave Gate B, parity stays) would have to be measured again on it. On these 50 starts:

- stability: no MuJoCo warning, NaN or explosion, worst rest stretch 1.056 at the start and 1.247 folded; Gate B's 2,000 randomized episodes were not run;
- layering on the mean: 1.13% of vertices inside another layer after the hem fold, against the bar of under 1% (25 of 50 episodes at or over 1%; 0.62% and 10 of 50 without friction);
- parity: not measured. The vendored `emp256_m0.5_2k` bundle in Simulo's worker (robot-sim `de51b86`, decision 038) is the Gate B cloth, contact dimension 1 and a 64 MB arena; the friction cloth (contact dimension 3, 256 MB arena) would have to be rebuilt into it and measured;
- data budget: 192 episodes per hour on 10 processes against 407 for the Gate B cloth in the same session, so about 9,200 against 19,500 episodes in 48 hours. This is a 50-episode, nominal-material measurement; whether Phase D's planned episodes fit was not checked.

The fold lines are not the fix: an ideal fold along the same lines passes 50 of 50, and the gripped points end each carry within 0.4 cm of the script's targets (medians). The hem carry's height is not either: lowering its arc leaves the Gate B cloth at 10–11 of 50 (section 3), and decision 028's addendum saw no gain from higher or slower hem carries on patch configurations in its five-seed screens. Script changes aimed at the first moment above (the left side pushed out by the right side fold), such as placing the second sleeve inside the band instead of mirrored, holding the first side down, or folding the hem first, were not tried. The expert's ≥ 90% gate stands: even with friction, decision 028's script folds 76% of these starts (and `elliptic_margin` 78%), so Phase D's expert needs more than the cloth change.

**Question for Connor.** On seeds 1000–1049, turning on cloth–cloth friction (μ 0.404, contact dimension 3) in `emp256_m0.5_2k`, with MuJoCo's arena raised from 64 to 256 MB, raises the scripted fold from 8/50 to 38/50 (p = 2.3 × 10⁻⁷; `elliptic_margin` 39/50), with no MuJoCo warning or NaN and worst rest stretch 1.056 at the start. It raises the mean layering after the hem fold from 0.62% to 1.13% (above Gate B's 1% bar) and halves throughput from 407 to 192 episodes per hour on 10 processes. Should I (a) adopt it as the training cloth and re-run Gate B (stability, layering, throughput, depth render) on it, (b) keep the Gate B cloth and try script changes aimed at the folded side being pushed out by the next fold, on the same 50 seeds, or (c) something else?

*Note (5 Dec 2026, after review).* The question above is kept as it was asked; it was pending with Connor when this note was written and is not asked again or answered here. Its option (a) names Gate B's checks as they stood before Connor's 4 Dec amendments (decision 036). Read against the amended Gate B, re-running Gate B on the friction cloth means: stability; layering on the mean (1.13% against the bar of under 1% on these 50 starts); parity, with the friction cloth (contact dimension 3, 256 MB arena) rebuilt into the vendored `emp256_m0.5_2k` bundle in Simulo's worker (robot-sim `de51b86`, decision 038) and measured; and the data budget, where 192 against 407 episodes per hour on 10 processes is about 9,200 against 19,500 episodes in 48 hours (a 50-episode, nominal-material measurement). All-core throughput, the 0.5× browser bar and the depth render are no longer Gate B checks (heights per layer count are still reported).

*Answered (5 Dec 2026).* Connor chose (a): `emp256_m0.5_2k_mu_mem256` becomes the training cloth and Gate B is re-run on it, with his ruling on layering and, first, a check of the solver's iteration cap (200, on seeds 1000–1049). His layering ruling: "< 1% after each side fold, as written. After the hem fold, a 2% mean." On these 50 starts the friction cloth gives 0.27% and 0.33% after the side folds and a 1.13% mean after the hem fold, within the ruled bars; this study's statements that 1.13% is above the 1% bar (Verdict, section 4, the question and the note above) read against spec section 6's bar as written on 4 Dec (under 1% after each fold). Decision 037, in the next PR, records his answer verbatim; no run or number in this study changes because of it. [Decision 037](../decisions/037-connor-answers-fold-rate.md) and the iteration-cap check ([friction-iterations.md](friction-iterations.md)) followed.

## Not verified

- Friction on randomized material: every new run here uses nominal material. Gate B's material draws (bending stiffness above all) were not re-run with friction, so whether friction lifts Gate B's 35% the way it lifts the nominal 16% is UNVERIFIED.
- Gate B with friction, as Connor's 4 Dec amendments set it (decision 036): stability on 2,000 randomized episodes, layering on the mean over 1,000 fold episodes, parity in Simulo's worker and the data budget were not measured. The layering and episodes-per-hour numbers above are 50 episodes of nominal material on 10 processes, and whether Phase D's planned episodes fit in 48 hours was not checked.
- Whether a smaller arena than 256 MB is enough. 256 MB held 75,610 constraints with no warning; nothing smaller was tried.
- Script changes other than the hem fold's arc height: none was run. The only script-only variants were the hem arc at 0.4 and 0.2 of half the carry (section 3; `20261204-211306-B-flex-fold-rate`, `20261204-212008-B-flex-fold-rate`). Placing the second sleeve inside the band instead of mirrored, holding the first side down and folding the hem first were not tried.
- Simulo (WASM) with friction: not run. Parity, the Gate B check that stays, would need the friction cloth (contact dimension 3, 256 MB arena) rebuilt into the vendored `emp256_m0.5_2k` bundle in Simulo's worker (robot-sim `de51b86`, decision 038; its `flex-scene.json` records contact dimension 1 and a 64 MB arena) and measured. Whether the worker can allocate a 256 MB arena is UNVERIFIED.

## Commands

```
python -m training.cloth.fold_rate facts
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_mu            # 20261204-192313
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_mu_mem256     # 20261204-194012
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k               # 20261204-195549
python -m training.cloth.fold_rate run --configs elliptic_margin              # 20261204-200312
python -m training.cloth.fold_rate ideal                                      # 20261204-200649
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_hem_arc0.4    # 20261204-211306
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_hem_arc0.2    # 20261204-212008
python figures/flex_fold_rate.py --runs 20261204-200312-B-flex-fold-rate,20261204-195549-B-flex-fold-rate,20261204-192313-B-flex-fold-rate,20261204-194012-B-flex-fold-rate,20261204-211306-B-flex-fold-rate,20261204-212008-B-flex-fold-rate \
    --ideal 20261204-200649-B-flex-ideal-fold --gate-fold 20261203-094338-B-gate-fold --phase-seed 1023 --phase-table --table tables.md
```

The figures and every table here come from that last command (the Gate B tables from `--gate-fold`, the fold-by-fold table from `--phase-table`; the two parts were run separately, with the same code for the shared tables).

Each ran under the heavy-job lock, from a clean checkout of the commit its registry line names.
