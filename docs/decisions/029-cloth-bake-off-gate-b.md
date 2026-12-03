# 029 — Training-cloth bake-off: Gate B on MuJoCo flex (`emp256_m0.5_2k`)

- **Date:** 2026-12-03
- **Phase:** B (spec 6: the bake-off, Gate B)
- **Status:** **Proposed.** Flex's Gate B result is this decision's first evidence, and XPBD's Gate B finalizes it. **Gate B on flex `emp256_m0.5_2k`: FAIL.** Measured: stability fails by one episode of 2,000 (a dropped shirt slid off the table and fell); layering after each fold is under 1% on the mean over episodes but not in every episode (230 of 1,000 at or over 1% after the hem fold, 244 after at least one fold); the depth render does not show the expected layer count (17.6% of pixels against a 90% rule); throughput is 421 episodes per hour on 10 processes against 500. Browser, parity and full arms were not run (no flex cloth in Simulo, no full-arm cloth runner), and the real fit belongs to the hardware phase. **The bake-off moves to candidate 2, XPBD** (the ruling below). Its Gate B runs under the strict readings fixed in this record before it runs, on flex's 2,000 seeds. Questions 1–4 wait for XPBD's result; question 5 is answered: XPBD's fold and episode server come first.
- **Made in Connor's place:** yes, in two parts.
  - **Before the runs, by the Gate B item:** the protocol (the seeds, the episode mix and its randomization, no grasp noise in the fold episodes, the reading of the layering bar as a mean over episodes (superseded on 3 Dec by the stricter per-episode reading), throughput measured on the memory rule's 10 processes, the depth render's layer count and its 90% pass rule, floating grippers for every episode).
  - **After flex's runs, by the run's orchestrator (3 Dec 2026):**
    - continue the bake-off with XPBD instead of stopping;
    - fix the strict readings for the rest of the bake-off;
    - defer questions 1–4 until XPBD's Gate B result is known;
    - answer question 5 (XPBD first).
  - **By this record, in the ruling's strict direction (3 Dec 2026):** XPBD is not calibrated, tuned or debugged on the 2,000 paired seeds before its Gate B.

  Not made in Connor's place: anything that loosens a bar. If XPBD passes only under a looser reading, the run stops and asks.
- **Commits / runs:** PR `records/gate-b` (bimanual-fold #17; the ruling is recorded in its second round, with no new runs). Code: `training/cloth/gate_b.py` (the runs), `training/cloth/gate_b_depth.py` (the depth render), `training/cloth/gate_b_render.py` (the clips), an optional `boundaries` log in `training/cloth/scripted_fold.py`; tests `tests/test_gate_b.py`, `tests/test_gate_b_depth.py`, `tests/test_gate_b_render.py`, `tests/test_gate_b_figure.py`; figures from `figures/gate_b.py`. robot-sim pinned at `6ff624c` (`feat/bimanual-fold` after PR #55; `robot_sim.lock.json`). Runs (clean trees, mains power, each tagged `run/<run_id>` on its code commit): `20261203-094338-B-gate-fold` (1,000 fold episodes, the stability, layering and throughput checks), `20261203-120606-B-gate-stress` (500 pick-and-place and 500 drop episodes, stability), `20261203-131112-B-gate-depth` (the depth render of 50 folded shirts); the clips `20261203-131441-B-gate-render` (fold seed 20004), `20261203-131612-B-gate-render` (drop 21857), `20261203-131658-B-gate-render` (pick-and-place 21000) and `20261203-131759-B-gate-render` (drop 21744, the one that left the table), each re-run from its seed and identical to its Gate B record.

## Context

Spec 6 replaces OGC, the high-fidelity cloth that cannot train (about 0.33× real time in Chrome, with halts in documented scenes), with a training cloth chosen by a bake-off "in this order; take the first that passes Gate B": 1. MuJoCo flex; 2. XPBD in WGSL. Gate B (M5 Pro):

| Check | Pass bar |
| --- | --- |
| Stability | 2,000 randomized episodes (drops, pick-and-place, all three folds) with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest |
| Layering | After each fold, < 1% of vertices inside another layer; a depth render of the folded shirt shows the expected layer count |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores |
| Browser | The two-arm fold scene runs at ≥ 0.5× real time in Chrome |
| Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes |
| Real fit (hardware phase) | Sim matches the measured hang sag within 1.5 cm RMS and the bending length within 20% |

Spec 6 also asks for "full arms for every gate". Flex goes first: decision 028's addendum found one flex configuration, `emp256_m0.5_2k`, that passes the layering pre-check on two 50-seed sets (`flex_layering_pass` true), at 417–420 episodes per hour on 10 processes.

## Options

1. **MuJoCo flex, `emp256_m0.5_2k`** (decision 028 and its addendum): decision 028's scene (a sphere on every vertex, contact time constant 2 × step, elliptic cones, frictionless cloth–cloth contacts, bending repairs, attachment grasp) plus collision-only patches, a 16 × 8 grid per panel at a 0.5 mm margin, on a 2,000-vertex garment. The only flex configuration that passed the layering pre-check twice: 0.19% / 0.30% / 0.62% and 0.18% / 0.28% / 0.65% after the three folds (runs `20261203-040747-B-flex-layer-grid`, `20261203-051216-B-flex-layer-replicate`), 417 and 420 episodes per hour on 10 processes. **Run through Gate B here.**
2. **Another flex configuration.** `emp256` (615–625 episodes per hour) fails the layering pre-check on fresh seeds (1.18% after the hem fold, run `20261203-050723-B-flex-layer-replicate`); `elliptic_margin` (decision 028 section 13) is fast but 18.3% after the hem fold (run `20261202-183328-B-flex-final`). Neither can pass Gate B's layering bar as measured; not run.
3. **XPBD in WGSL** (robot-sim PR #56, `bf/xpbd-cloth`, open, not merged, at `b800f45`): a batched XPBD solver with self-collision, attachment grasping and a headless settle command, held to a strict-f32 oracle by frozen parity envelopes. By its own account it has no fold driver or episode server, its compliances are uncalibrated (decision 026's fit tests not done), and no fold was simulated; its measurements are a flat garment settle (0% inside another layer at a 1.5 mm collision thickness, 1.02% at 2.0 mm) and settle speed (5.5×, 1.6× and 0.5× real time per instance at batch 1, 16 and 64). **No Gate B check can run on it at the pin yet.** It is the bake-off's second candidate, and Gate B runs on it once it has a fold driver and an episode server (the ruling below).
4. **OGC.** Excluded by spec 6 ("Leave OGC alone"; it stays the viewer).
5. **Stop and ask** (spec 6's fallback) if neither candidate passes.

## Protocol

The episode protocol was written before any Gate B episode ran, in `training/cloth/gate_b.py`'s docstring at `93fbfe4`, the code commit of the fold and stress runs; the depth render's protocol was written before any folded shirt was rendered (its bullet below):

- **Seeds.** Fresh training-range seeds that no earlier run used (a test checks the registry): 1,000 fold episodes (20000–20999) and 1,000 stress episodes (21000–21499 pick-and-place, 21500–21999 drops). The reserved range is refused.
- **Randomized per seed.** The garment (decision 027: size ×0.9–1.1, proportions, wrinkles, at most one tuck) at the 2,000-vertex budget; its Tier-1 start (decision 020's zone); its material from decision 026's ranges with their own laws (areal density and Poisson ratio uniform, bending rigidity and cloth-on-table friction log-uniform). The shell thickness is a free knob in this bend-only mode and cloth–cloth contacts carry no friction in this configuration, so neither is drawn.
- **Fold episodes:** decision 028's scripted three-step fold (left side, right side, hem up with both grippers), without grasp noise, so that each fold is executed and the layering after it is the cloth's. **Pick-and-place:** one to three random primitives, each with one gripper or both, and grasp noise (miss and slip rates each U(0, 0.3) per episode). **Drops:** one gripper lifts a random keypoint 0.15–0.35 m above the table and lets go; the cloth falls and settles for 2 s; grasp noise as above.
- **Stability:** an episode is stable if it runs to its end with finite state, no explosion (the runner's test: any vertex velocity component above 20 m/s or position coordinate beyond ±3 m), no MuJoCo warning and no error, and its worst edge stretch at rest (after the start settle, every primitive or fold, and the final settle) is below 1.3×: decision 028's definition, unchanged. (Since 3 Dec a shirt that leaves the table is also a stability failure, reported separately from numerical failures; see "Readings fixed for the rest of the bake-off".)
- **Layering:** `training/cloth/layering.py` at decision 026's 0.8345 mm, unchanged. The run's protocol read the bar as the mean over the 1,000 fold episodes after each fold below 1% (as decision 028 read the pre-check), with the share of episodes at or over 1% reported next to it, because the pre-checks already had episodes over 1% (decision 028 addendum). Since 3 Dec the bake-off reads the bar per episode, which is stricter. Flex fails that reading.
- **Depth render** (`training/cloth/gate_b_depth.py`): the folded shirts of the first 50 fold episodes in seed order (their logged final states), rendered by MuJoCo's depth buffer from the rig's ZED Mini left camera (models/rig/camera.json: 0.94 m, straight down, HD2K, prior intrinsics). The expected count E(p) at a pixel is the number of mesh triangles whose projection contains it. The count read from depth is D(p) = 1 + round((h(p) − offset − z1) / pitch), with the first layer's height z1, the layer pitch and the renderer's offset calibrated on each episode's own flat two-layer start state, never on a folded one. Scored on pixels inside the footprint away from changes in E (E constant over a 17 × 17 pixel window, about 1.1 cm). **Pass rule, made in Connor's place:** D = E on at least 90% of the scored pixels, pooled. This rule and the method were written in the module's docstring before any folded shirt was rendered. An unregistered smoke on two of the 50 episodes, run to check the render's alignment, showed the folded stacks standing well above resting layers, and only then was a descriptive measure added (the rendered height minus the height E resting layers would show); both went into commit `d95b856`, the registered run's code. The rule did not change.
- **Throughput:** the fold run's measured rate, episodes per hour of run wall time, on 10 worker processes, the memory rule's cap; the machine has 15 cores.
- **Modes.** Every episode is a floating-gripper episode: decision 028's scene carries two mocap grippers and no arms, and no full-arm cloth runner exists.

## Evidence

**Gate B on flex `emp256_m0.5_2k`, robot-sim `6ff624c`, MuJoCo 3.7.0, M5 Pro on mains power at 100%** (figures `docs/studies/gate-b/gate-b.png` and `depth-layers.png`, from `figures/gate_b.py`):

| Check | Pass bar | Measured | Verdict | Runs |
| --- | --- | --- | --- | --- |
| Stability | 2,000 randomized episodes with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest | **1,999 of 2,000 stable.** Folds 1,000 / 1,000, pick-and-place 500 / 500, drops 499 / 500. No NaN, no MuJoCo warning, no error in any episode; worst edge stretch at rest 1.287× (fold seed 20939, after its start settle; 99th percentile 1.196×), pick-and-place 1.223×, drops 1.152×. The one failure, drop seed 21744: one gripper lifted a corner to 31.7 cm near the table's far edge (y = 0.347 m of the placeholder table's 0.40 m) and let go; the whole shirt (1,974 vertices) slid off the table and fell, and the runner stopped it when a vertex coordinate passed ±3 m, its explosion test (largest vertex speed 7.95 m/s, free fall; the scene has no floor). Recorded as an explosion, as the protocol defines it. Under the reading fixed on 3 Dec, a shirt that leaves the table is a stability failure reported separately: **0 numerical failures** (no NaN, MuJoCo warning, error or solver halt in any of the 2,000), **1 shirt off the table** (21744) | **FAIL** (1 episode, off the table) | `20261203-094338-B-gate-fold`, `20261203-120606-B-gate-stress` |
| Layering, vertices | after each fold, < 1% of vertices inside another layer | Mean over the 1,000 fold episodes after folds 1 / 2 / 3: **0.26% / 0.34% / 0.82%** (95% bootstrap intervals 0.22–0.30%, 0.31–0.39%, 0.75–0.90%). Per episode, 58, 77 and **230** of the 1,000 are at or over 1% after the three folds (the hem fold's median 0.51%, 90th percentile 1.57%, worst 15.6%); 756 are under 1% after all three, so 244 are at or over 1% after at least one fold | **FAIL** under the per-episode reading fixed for the bake-off on 3 Dec (244 of 1,000 episodes). The mean, which was the run's protocol reading, is under 1% after every fold | `20261203-094338-B-gate-fold` |
| Layering, depth render | the depth render of the folded shirt shows the expected layer count | Over the 50 folded shirts (seeds 20000–20049), the count read from depth equals the mesh's on **17.6%** of 3,343,082 scored pixels (within one layer: 25.3%); per episode 0–40.4% (median 11.4%), all 50 below 90%. The calibration holds on the flat start (two layers read as two on 84–95% of those pixels, median 93%), but the folded stacks are not resting layers: on the scored pixels they stand a median 13.5 mm above the height their layer count would rest at (10th–90th percentile 0.5–32.5 mm; where the mesh has 8 layers, +20.5 mm), and their highest points reach 50–117 mm (median 72 mm). The design's 8 layers are the most common count in the target rectangle's core in 22 of the 50 | **FAIL** | `20261203-131112-B-gate-depth` |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores | **421.2 episodes per hour** measured: 1,000 fold episodes in 8,547 s on 10 processes (the memory rule's cap; the machine has 15 cores), 85.1 s per episode per process, 0.151 × real time per process. At this per-process rate 500 per hour needs 12 processes (UNVERIFIED: 11–15 processes were not measured) | **FAIL** at 10 processes | `20261203-094338-B-gate-fold` |
| Browser | the two-arm fold scene at ≥ 0.5× real time in Chrome | Not run: robot-sim at `6ff624c` has no flex cloth (no worker streaming of flex vertices, no bending repairs, no collision patches in WASM, no cloth scene). For scale only, not the check: the same cloth runs at 0.151× real time per native process | **not run** | — |
| Parity | Simulo and headless agree on ≥ 90% of 50 episodes | Not run, for the same reason: no Simulo cloth episode to compare | **not run** | — |
| Real fit | hardware phase | Not run: hardware phase | hardware phase | — |
| Full arms | spec 6: "full arms for every gate" | Every one of the 2,000 episodes used floating grippers; the flex runner has no full-arm mode | **not run** | — |

Also measured (reported, not gated): the scripted fold succeeds under spec 1's metric in 350 of 1,000 fold episodes (35.0%, Wilson 95% 32.1–38.0%; 125 of 495 tucked starts, 225 of 505 untucked). With the material randomized over decision 026's ranges, the hem fold's mean layering (0.82%) sits above the pre-checks on nominal material (0.62% and 0.65%). 91 pick-and-place and 90 drop episodes end with some vertices off the 1.0 × 0.8 m placeholder table (up to 464 vertices after a pick-and-place); only 21744 left it entirely. Grasp noise worked as drawn: 255 missed and 185 slipped grasps in the pick-and-place episodes, 65 and 62 in the drops; 501 of the 998 pick-and-place primitives used both grippers.

**XPBD** (robot-sim PR #56, open at `b800f45`, not merged into `feat/bimanual-fold`): no Gate B check can run on it yet. Its own PR records no fold driver or episode server, no fold simulated, uncalibrated compliances, and measurements on a flat settle and stacked squares only (0% inside another layer at a 1.5 mm collision thickness; 1.02% at 2.0 mm from a missed contact in the settle's initial drop; 5.5×, 1.6× and 0.5× real time per instance at batches of 1, 16 and 64 on this Mac's GPU). These are its PR's test outputs, not registry runs.

**Pre-checks** (decision 028 addendum): `emp256_m0.5_2k` held 0.19% / 0.30% / 0.62% and 0.18% / 0.28% / 0.65% on two 50-seed sets at nominal material, every episode stable, at 417 and 420 episodes per hour (runs `20261203-040747-B-flex-layer-grid`, `20261203-051216-B-flex-layer-replicate`). Gate B's 1,000 randomized fold episodes reproduce the throughput (421) and keep the mean under 1%.

## Decision

**Gate B on flex `emp256_m0.5_2k`: FAIL. The bake-off moves to candidate 2, XPBD.**

The first candidate is MuJoCo flex, in its only configuration that passed the layering pre-check. Under the run's protocol it misses three checks as measured:
- stability, by one dropped shirt that left the table;
- the depth render's layer count;
- throughput on the 10 processes the memory rule allows.

Under the readings fixed below, it also misses the per-vertex layering bar: 244 of 1,000 episodes are at or over 1% after at least one fold. So it fails all four checks that ran. No number changed between the two readings. Browser, parity and full arms were not run.

Spec 3 stops the run when "a gate still fails after its phase's fallback", and spec 6's fallback for Gate B is the second candidate. XPBD has not been measured, so the run does not stop here: it continues with XPBD. This is the orchestrator's ruling, made in Connor's place. XPBD first needs a fold driver and an episode server (robot-sim work after PR #56). Its Gate B then runs on flex's 2,000 seeds under the readings below.

This decision stays **Proposed** until XPBD's Gate B:
- If XPBD passes, it is the training cloth (spec 6: "take the first that passes Gate B").
- If XPBD falls short, the run stops and asks, with both candidates' numbers and questions 1–4.
- If XPBD passes only under a looser reading, that is also a stop-and-ask.

Until then, flex `emp256_m0.5_2k` stays the working training-cloth configuration for anything that does not need the gate. It is the only measured candidate: stable in 1,999 of 2,000 randomized episodes, with its mean layering under 1%. No training starts on it.

## Readings fixed for the rest of the bake-off

The orchestrator's ruling fixed these readings in Connor's place on 3 Dec 2026. That was after flex's runs and before any XPBD Gate B episode. Wherever the stop asked which reading applies, the ruling took the strict one, so no bar is weakened. Flex's numbers are the measured ones, unchanged.

| Check | Reading for XPBD's Gate B (and any later candidate) | Flex under it |
| --- | --- | --- |
| Layering, vertices | < 1% of vertices inside another layer after each fold **in every episode**; the mean over episodes is reported too | **FAIL**: 58 / 77 / 230 of 1,000 at or over 1% after folds 1 / 2 / 3, 244 after at least one; means 0.26% / 0.34% / 0.82% |
| Layering, depth render | the rule as set before flex's render: the count read from depth equals the mesh's on at least 90% of the scored pixels (Protocol, above) | **FAIL**: 17.6% |
| Episode set | the same Gate B episodes and seeds as flex's runs (1,000 folds on 20000–20999, 500 pick-and-place on 21000–21499, 500 drops on 21500–21999), so the two backends pair seed by seed | the set flex ran |
| Stability | decision 028's definition (Protocol, above). A shirt that leaves the table is a stability failure too, reported separately from numerical failures (NaN, explosion, solver halt) | **FAIL**: 1,999 of 2,000; 0 numerical failures, 1 shirt off the table (drop 21744) |
| Headless throughput | episodes per hour on the process count the run uses, at most 10 processes (Connor's cap since the 2 Dec memory crash) unless he lifts it; never extrapolated to more | **FAIL**: 421.2 per hour on 10 |

Every other check stays as spec 6 writes it: Browser, parity, full arms, and the real fit in the hardware phase.

The seeds are training-range seeds (`experiments/heldout_seeds.json`). They are reused on purpose, so that the two backends pair seed by seed; flex's fresh-seed rule covered flex's own runs. Flex's outcome on each of these seeds is now known. So XPBD must not be calibrated, tuned or debugged on them before its Gate B, which keeps the pairing a test rather than a fit. This item added that rule in Connor's place, in the ruling's strict direction.

## Questions for Connor (deferred until XPBD's Gate B result)

These came from the Gate B stop. They decide anything only if XPBD also falls short. Until then the strict readings above apply.

1. **Throughput.** Flex measured 421 episodes per hour on 10 processes. May Gate B's throughput be measured on more processes under the memory guard? At this per-process rate, 12 would be needed; the machine has 15 cores. Until answered: at most 10.
2. **Layering, per vertex.** May the bar "< 1% after each fold" be read as a mean over episodes? Flex passes that reading (0.26% / 0.34% / 0.82%). Until answered, the bar applies to every episode, which flex fails (230 of 1,000 at or over 1% after the hem fold).
3. **Layering, depth render.**
   - The folded flex shirts stand a median 13.5 mm above resting layers, so a count read from height matches the mesh on 17.6% of pixels.
   - May "shows the expected layer count" be read more loosely, for example as distinct terraces where the folds put them? Until answered, the 90% per-pixel rule applies.
   - Is a lofted fold a problem for the sim-to-real depth pipeline? If so, this check cannot pass before the fold gets flatter (a pressing step, or cloth–cloth friction).
4. **Stability.** One shirt slid off the placeholder table during a drop and fell freely. Should drops keep the shirt over the table, through a larger work surface or drops away from the edge? Either change would also change the paired episode set. Until answered, a shirt that leaves the table is a stability failure, reported separately.
5. **Answered in Connor's place on 3 Dec (the orchestrator's ruling): XPBD's fold driver and episode server come first, in spec 6's order.** The flex-only work waits: flex in Simulo's worker (streaming flex vertices, the bending repairs, about 200 collision patches per garment), a flex cloth episode server, and a full-arm flex runner. It is needed only if the bake-off comes back to flex.

## What would reverse it

- **XPBD passes Gate B under the readings above.** It becomes the training cloth, and this decision is accepted with XPBD's runs. Flex's FAIL stands.
- **XPBD falls short, or passes only under a looser reading.** The run stops and asks, with both candidates' paired numbers and questions 1–4. Connor's answers may lead to flex's failed rows being re-measured as registered runs, with no bar changed (for example, throughput on 12 or more processes if he lifts the cap).
- **A flex configuration, or a fold script with a pressing step, passes the strict readings.** That needs a folded stack flat enough for the depth count, every episode under 1% after each fold, and ≥ 500 episodes per hour on at most 10 processes.
- **The task package's work surface replaces the placeholder table.** The drop that fell off would be re-run on it, for both backends.
- **Simulo integration of XPBD (or flex) makes Browser and parity measurable.** Either check could fail independently of the rows above.
