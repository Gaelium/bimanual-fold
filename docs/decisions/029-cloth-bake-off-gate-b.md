# 029 — Training-cloth bake-off: Gate B on MuJoCo flex (`emp256_m0.5_2k`)

- **Date:** 2026-12-03
- **Phase:** B (spec 6: the bake-off, Gate B)
- **Status:** **Accepted (Connor, 4 Dec 2026): flex emp256_m0.5_2k is the training cloth; amended on 5 Dec 2026 to emp256_m0.5_2k_mu_mem256 (decision [037](037-connor-answers-fold-rate.md)).** Decision [036](036-connor-answers-gate-b.md) records his decision, his four amendments to Gate B and Gate B's status under them as of 4 Dec (open on parity and the data budget); XPBD was not adopted (decision [030](030-xpbd-cloth-backend.md)). The rest of this status is the 3 Dec record, as it was run and read. It was **Proposed** then: flex's result was this decision's first evidence, and XPBD's Gate B was to finalize it. **Gate B on flex `emp256_m0.5_2k`: FAIL on three checks: the depth render, throughput and the browser.** Read under Connor's answers of 3 Dec 2026 (below):
  - stability passes: 2,000 of 2,000 episodes with no numerical failure; one dropped shirt left the table, which is reported apart and is not a failure;
  - the vertex layering bar passes on the mean over episodes: 0.26% / 0.34% / 0.82% after the three folds;
  - the depth render fails under the reading made in Connor's place on his answer 3, the order of heights: 46.0% of scored pixels against 90%;
  - throughput fails as Connor's answer 1 allows it to be measured: 423.8 episodes per hour on 14 processes against 500;
  - the browser bar is out of reach: the upper bound is 0.25× real time against 0.5×.

  Parity cannot be measured: Simulo has no flex cloth (*Since 5 Dec 2026:* parity was measured with Simulo's headless runner flex-run (the worker's flex code under Node) at robot-sim `de51b86`, on nominal material: 40 of 50 agree against 45, FAIL (decision 040).) Full arms were not run: no full-arm cloth runner exists. The real fit belongs to the hardware phase. **The bake-off continues with candidate 2, XPBD**, whose fold driver and episode server come first (Connor's answer 5). Its Gate B runs under the same readings, on flex's 2,000 seeds.

  **Superseded in part by Connor's decision of 4 Dec 2026 (decision 036):** flex `emp256_m0.5_2k` is the training cloth, with four spec amendments, and XPBD work has stopped. This record keeps candidate 1's Gate B as it was run and read on 3 Dec.
- **Connor's answers (3 Dec 2026), his own:** to the five questions of the Gate B stop (section "Connor's answers" below). Verbatim: "1. Yes / 2. Whatever is easiest to pass / 3. Your decision / 4. No / 5. Sounds good".
- **Connor's answer (5 Dec 2026), his own:** option (a) on the seed tests, "I recommend a as well" (Protocol, Seeds).
- **Made in Connor's place:** yes, for these:
  - **Before the runs, by the Gate B item:** the protocol. That covers the seeds, the episode mix and its randomization, no grasp noise in the fold episodes, throughput on the memory rule's 10 processes (since replaced by Connor's answer 1), and floating grippers for every episode. It also covers the depth render's layer count and its first rule, D = E on 90% of pixels (since replaced by the reading below). The protocol read the layering bar on the mean over episodes, which Connor's answer 2 confirms.
  - **After flex's runs, by the run's orchestrator (3 Dec 2026):**
    - continue the bake-off with XPBD instead of stopping (Connor's answer 5 agrees on the order);
    - the depth reading, from the order of the heights (Connor's answer 3: "Your decision");
    - 14 processes for the throughput measurement (answer 1 lifts the cap; it does not name a number);
    - the browser upper bound for a backend Simulo does not have.
  - **By this record:**
    - the exact off-table test and the fall test that carry out answer 4 ("Stability and the off-table test", below);
    - the rule that XPBD is not calibrated, tuned or debugged on the 2,000 paired seeds before its Gate B (a test now enforces it);
    - (5 Dec 2026) how far Connor's option (a) reaches. His words exempt runs that only re-render logged Gate B states. The tests apply that more narrowly: only Gate B's episode runs count as sources, and no phase-B run is exempt (Protocol, Seeds). This can only make the tests fail more often, never less. *(7 Dec 2026, after PR #17's post-approval review: narrower still. Only phase-E runs are exempt, and a Gate B run is told by its anchored run_id and its phase field; Protocol, Seeds.)*

  Not made in Connor's place: any reading that loosens a bar. Each reading that does is his own answer.
- **Commits / runs:** PR `records/gate-b` (bimanual-fold #17). Code: `training/cloth/gate_b.py` (the runs, the throughput stage, the readings and the `score` command), `training/cloth/gate_b_depth.py` (the depth render and both readings), `training/cloth/gate_b_browser.py` with `training/cloth/wasm_step_bench.mjs` (the browser bound), `training/cloth/gate_b_render.py` (the clips); tests `tests/test_gate_b.py`, `tests/test_gate_b_depth.py`, `tests/test_gate_b_browser.py`, `tests/test_gate_b_render.py`, `tests/test_gate_b_figure.py`; figures from `figures/gate_b.py`. robot-sim pinned at `6ff624c` (`feat/bimanual-fold` after PR #55; `robot_sim.lock.json`) when these runs were made. *Since 5 Dec 2026:* the lock pins `de51b86` (PR #28, decision 040), a descendant of `6ff624c`; each registry line records the robot-sim commit its run used. Runs (clean trees, each tagged `run/<run_id>` on its code commit; each timed run's registry line records its power state at start and end):
  - `20261203-094338-B-gate-fold`: 1,000 fold episodes on 10 processes (stability, layering);
  - `20261203-120606-B-gate-stress`: 500 pick-and-place and 500 drop episodes (stability);
  - `20261203-131112-B-gate-depth`: the depth render of 50 folded shirts under the protocol's rule;
  - `20261203-141839-B-gate-throughput`: the fold episodes again on 14 processes (throughput, Connor's answer 1);
  - `20261203-164016-B-gate-depth`: the same 50 shirts re-rendered, read by the order of heights;
  - `20261203-164259-B-gate-browser`: the browser upper bound;
  - `20261203-164950-B-gate-score`: the 2,000 episodes and the throughput run read under Connor's answers (it re-reads the runs and simulates nothing).

  The clips are `20261203-131441-B-gate-render` (fold seed 20004), `20261203-131612-B-gate-render` (drop 21857), `20261203-131658-B-gate-render` (pick-and-place 21000) and `20261203-131759-B-gate-render` (drop 21744, the one that left the table). Each was re-run from its seed and is identical to its Gate B record on the compared fields (worst rest stretch, peak stretch, physics steps and the layering after each step).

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
3. **XPBD in WGSL** (robot-sim PR #56, `bf/xpbd-cloth`, open at `b800f45` when flex's Gate B ran): a batched XPBD solver with self-collision, attachment grasping and a headless settle command, held to a strict-f32 oracle by frozen parity envelopes. By its own account it had no fold driver or episode server, its compliances were uncalibrated (decision 026's fit tests not done), and no fold was simulated. Its measurements were a flat garment settle (0% inside another layer at a 1.5 mm collision thickness, 1.02% at 2.0 mm) and settle speed (5.5×, 1.6× and 0.5× real time per instance at batch 1, 16 and 64). **No Gate B check could run on it at that pin.** It is the bake-off's second candidate, and Gate B runs on it once it has a fold driver and an episode server.
4. **OGC.** Excluded by spec 6 ("Leave OGC alone"; it stays the viewer).
5. **Stop and ask** (spec 6's fallback) if neither candidate passes.

## Protocol

The episode protocol was written before any Gate B episode ran, in `training/cloth/gate_b.py`'s docstring at `93fbfe4`, the code commit of the fold and stress runs; the depth render's protocol was written before any folded shirt was rendered (its bullet below):

- **Seeds.** Fresh training-range seeds that no earlier run used (a test checks the registry): 1,000 fold episodes (20000–20999) and 1,000 stress episodes (21000–21499 pick-and-place, 21500–21999 drops). The reserved range is refused.
  - **Later re-renders (Connor, 5 Dec 2026, option (a)).** After Gate B ran, E1 (decision 034) re-rendered shirts that Gate B's fold run had logged: `20261204-093848-E-depth-tune` (seeds 20100–20115), `20261204-095418-E-depth-eval` (20600–20649) and `20261204-100311-E-depth-time` (20600–20603). The camera-service bench `20261204-163048-E-camera-latency` replays one of those renders (20600). None of them draws a new start from these seeds. Connor chose option (a), exempting runs that only re-render logged Gate B states, in his words: "I recommend a as well". Both registry tests on these seeds (`test_gate_seeds_are_fresh_training_seeds` and `test_paired_gate_seeds_are_used_only_by_gate_b_runs`) exempt a run only if all three hold (`tests/test_gate_b.py`, `_rerender_runs`):
    - the source its registry line names (`config.cloth_source`, or `config.source`; the first space-separated token) is one of Gate B's episode runs, the only runs that log cloth states for these seeds (`-B-gate-fold`, `-B-gate-stress`), or a run that is itself exempt. The score reading, the throughput run and the browser bound are not sources;
    - every seed it uses is one of that source's seeds;
    - it is not a phase-B run.

    The tests trust the source a run's registry line declares: they cannot tell a re-render from a re-simulation that names the same source. That is why a phase-B run is never exempt: cloth work on these seeds is what this rule forbids, and there a re-simulation is the likely use. Exactly the four runs above are exempt (`test_rerender_exemption_is_narrow` and `test_rerender_exemption_takes_only_logged_episode_runs_as_sources_and_no_cloth_phase_run` cover the rule).

    *Narrowed on 7 Dec 2026 (PR #17's post-approval review; made in Connor's place, stricter only).* Every re-render of logged Gate B states on record is an E1 run, so the seed tests now exempt **phase-E runs only**: run_id `YYYYMMDD-HHMMSS-E-…` and phase field E (`_exempt_rerenders`). A run of any other phase that names a Gate B source fails both tests, and no chain of re-renders passes through one. A Gate B run, which both tests skip and which is the root of every source chain (an exempt phase-E re-render can be a source in turn), is now told by its run_id's start, `YYYYMMDD-HHMMSS-B-gate-`, and its phase field B (`_is_gate_b_run`), not by "-B-gate-" anywhere in the id. The same four runs are exempt. `test_seed_checks_exempt_only_phase_e_rerenders` and `test_seed_checks_anchor_the_gate_b_run_id` run both seed tests on synthetic registries; on the earlier rule a D-, C- or A-phase re-render, an E id with phase B, a `…-D-B-gate-fold` run and a `-B-gate-` id with phase D all passed both tests. The other options were (b), redoing E1's tuning and evaluation on other seeds, which could move the frozen depth pipeline, and (c), removing the test.
- **Randomized per seed.** The garment (decision 027: size ×0.9–1.1, proportions, wrinkles, at most one tuck) at the 2,000-vertex budget; its Tier-1 start (decision 020's zone); its material from decision 026's ranges with their own laws (areal density and Poisson ratio uniform, bending rigidity and cloth-on-table friction log-uniform). The shell thickness is a free knob in this bend-only mode and cloth–cloth contacts carry no friction in this configuration, so neither is drawn.
- **Fold episodes:** decision 028's scripted three-step fold (left side, right side, hem up with both grippers), without grasp noise, so that each fold is executed and the layering after it is the cloth's. **Pick-and-place:** one to three random primitives, each with one gripper or both, and grasp noise (miss and slip rates each U(0, 0.3) per episode). **Drops:** one gripper lifts a random keypoint 0.15–0.35 m above the table and lets go; the cloth falls and settles for 2 s; grasp noise as above.
- **Stability:** an episode is stable if it runs to its end with finite state, no explosion (the runner's test: any vertex velocity component above 20 m/s or position coordinate beyond ±3 m), no MuJoCo warning and no error, and its worst edge stretch at rest (after the start settle, every primitive or fold, and the final settle) is below 1.3×: decision 028's definition, unchanged. Connor's answer 4 adds that a shirt that leaves the table is not a stability failure (next section).
- **Layering:** `training/cloth/layering.py` at decision 026's 0.8345 mm, unchanged. The bar is read on the mean over the 1,000 fold episodes after each fold below 1% (as decision 028 read the pre-check), with the episodes at or over 1% reported next to it. Connor's answer 2 confirms this reading.
- **Depth render** (`training/cloth/gate_b_depth.py`). The folded shirts are those of the first 50 fold episodes in seed order (their logged final states). MuJoCo's depth buffer renders them from the rig's ZED Mini left camera (models/rig/camera.json: 0.94 m, straight down, HD2K, prior intrinsics). The expected count E(p) at a pixel is the number of mesh triangles whose projection contains it. Pixels are scored inside the footprint away from changes in E (E constant over a 17 × 17 pixel window, about 1.1 cm).
  - **Protocol rule, made in Connor's place before any folded render:** the count read from depth is D(p) = 1 + round((h(p) − offset − z1) / pitch). The first layer's height z1, the layer pitch and the renderer's offset are calibrated on each episode's own flat two-layer start state, never on a folded one. The check passed if D = E on at least 90% of the scored pixels, pooled. An unregistered smoke on two episodes, run to check the render's alignment, showed the folded stacks standing well above resting layers. Only then was a descriptive measure added (the rendered height minus the height E resting layers would show). Both went into commit `d95b856`, the registered run's code, and the rule did not change.
  - **The reading that decides since 3 Dec (made in Connor's place on his answer 3):** see "Readings", below.
- **Throughput:** the measured rate, episodes per hour of run wall time, of the fold stage's 1,000 episodes. The protocol measured it on 10 processes, the memory rule's cap; Connor's answer 1 lets it be measured on more, under the memory guard. It is never extrapolated to a process count that was not run.
- **Modes.** Every episode is a floating-gripper episode: decision 028's scene carries two mocap grippers and no arms, and no full-arm cloth runner exists.

## Readings (Connor's answers, 3 Dec 2026)

These readings apply to flex and to XPBD alike. They were set after flex's runs and before any XPBD Gate B episode. They change none of flex's measured numbers. They replace the strict readings the orchestrator had fixed earlier that day ("History", below).

| Check | Reading | Whose | Flex under it |
| --- | --- | --- | --- |
| Stability | No NaN, explosion or solver halt (a MuJoCo warning or error), and worst edge stretch < 1.3× at rest, in each of the 2,000 episodes. A shirt that leaves the table is not an explosion and not a stability failure; it is reported apart as an off-table outcome. The exact tests are below | Connor (answer 4); the tests made in Connor's place | **PASS**: 2,000 of 2,000, 0 numerical failures. Off the table: 1 shirt left it (drop 21744), 180 ended partly off |
| Layering, vertices | The mean over the fold episodes after each fold is below 1%. The episodes at or over 1% are reported too | Connor (answer 2) | **PASS**: 0.26% / 0.34% / 0.82%. Per episode 58 / 77 / 230 of 1,000 were at or over 1%, and 244 after at least one fold |
| Layering, depth render | The count is read from the order of the heights. On each scored folded shirt, the scored pixels are grouped by the mesh's count E. A pixel matches if its rendered height is closer to its own group's median than to any other group's median. The check passes if at least 90% of scored pixels match, pooled, and the group medians rise with the count in every shirt. The heights per count are reported too, for the hardware phase to check against a real folded shirt | made in Connor's place (answer 3: "Your decision") | **FAIL**: 46.0% of scored pixels match, pooled over 50 shirts, and the medians rise with the count in 1 of 50 shirts |
| Headless throughput | Episodes per hour of the 1,000 fold episodes, measured on the process count the run used. More than 10 processes are allowed for this measurement only, under the memory guard. Never extrapolated | Connor (answer 1); 14 processes made in Connor's place | **FAIL**: 423.8 per hour on 14 processes |
| Browser | Spec 6's check: the two-arm fold scene at ≥ 0.5× real time in Chrome. For a backend that is not in Simulo, an upper bound decides whether the bar is in reach. That bound is the larger of two real-time factors: native single-process whole episodes, and the WASM step Simulo's worker runs. If both are below 0.5×, the bar is out of reach: Chrome runs the same single-threaded WASM step plus rendering | made in Connor's place | **FAIL**, out of reach: the bound is 0.25× (native whole episodes 0.22×, the WASM step 0.25×) |
| Parity | Spec 6's check | — | **cannot be measured**: no Simulo flex cloth to compare with |
| Episode set | The same Gate B episodes and seeds for every candidate, so that the backends pair seed by seed: 1,000 folds on 20000–20999, 500 pick-and-place on 21000–21499 and 500 drops on 21500–21999. Drops stay as they are (answer 4: "No") | Connor (answer 4) for the drops; the pairing made in Connor's place | the set flex ran |

Every other check stays as spec 6 writes it: full arms, and the real fit in the hardware phase.

**What a registry line decides** (from the fourth review, 4 Dec). A reading decides a check only over that check's whole episode set, as the runner already did for its own smoke runs:
- `gate_b score` decides stability and layering only over exactly seeds 20000–21999, each record of its seed's kind. It decides throughput only when its throughput run is exactly the fold seeds 20000–20999. Its `episode_set` metrics show the count of missing, extra, duplicate and wrong-kind records.
- `gate_b_depth` decides the depth check only over the protocol's 50 shirts, fold seeds 20000–20049, each scored.
- `gate_b_browser` decides the browser check only when its bound is below 0.5×, since a bound can rule the bar out but never pass it. At or above 0.5× its line has no gate and `"decides": "nothing"`.

A reading's gate also rests on its source runs (from the fifth review, 4 Dec). `gate_b score` and `gate_b_depth` simulate nothing, so a dirty run, or a `--no-record` run with no registry line and no tag, must not decide a gate through them. They decide a check only when every source run (the fold, stress and throughput runs; the depth run's `--source-run`) meets all three conditions:
- it has a line in `experiments/registry.jsonl`, and every line of it is from a clean tree;
- it ran at the reading's own robot-sim commit;
- it records the candidate exactly as the reading reads it (`candidate_record`: the table bounds and check interval the reading uses).

Otherwise the reading's gate is None, and its notes name the run and the reason, for example "decides nothing (source run X dirty)" (`gate_b.source_provenance`). `gate_b score` also decides throughput only when the throughput run reproduces the fold run's records: none differ on the compared fields, and none is unpaired.

Each of flex's registered lines covers its full set and rests on runs registered clean at robot-sim `6ff624c`, so each keeps its gate.

Two registry lines decide B-layering-depth: `20261203-131112-B-gate-depth`, under the protocol's D = E rule, and `20261203-164016-B-gate-depth`, under the order reading. Neither supersedes the other. They read the same 50 renders under two rules, and both FAIL. The second carries the reading made in Connor's place on his answer 3. Connor's 4 Dec decision (decision 036) takes the depth render out of Gate B.

The seeds are training-range seeds (`experiments/heldout_seeds.json`). They are reused on purpose, so that the two backends pair seed by seed; flex's fresh-seed rule covered flex's own runs. Flex's outcome on each of these seeds is now known, so XPBD must not be calibrated, tuned or debugged on them before its Gate B. This keeps the pairing a test rather than a fit. `tests/test_gate_b.py::test_paired_gate_seeds_are_used_only_by_gate_b_runs` fails if any registry run other than a Gate B run (`-B-gate-` in its run ID) uses one of them, whether as a range or as an explicit list.

### Stability and the off-table test

Connor's answer 4 takes a shirt that leaves the table out of the stability bar. So the stability check needs two tests: which episodes ended off the table, and which of the runner's stops were a falling shirt rather than a numerical explosion. Both tests are written in `training/cloth/gate_b.py` (`off_table_record`, `is_fall`, `readings`) and tested in `tests/test_gate_b.py`.

**The off-table test.**
- *Which vertices:* every vertex of the cloth (the garment mesh's flex vertices, 1,921–2,005 per Gate B garment).
- *At which state:* the episode's last state, where it ended or where the runner stopped it. This count is the record's `metric.vertices_off_table`, which the runner computes on that state with `training/eval/fold_metric.py`.
- *Against what:* spec 1's on-table test, as that metric counts it. A vertex is off the table if its x or y lies outside the table top's footprint, or it lies more than 1 cm below the top. Here the footprint is the placeholder 1.0 × 0.8 m table of decision 028 section 12, with its top at z = 0.
- *Outcomes:*
  - **on the table:** no vertex off;
  - **partly off:** some but not all vertices off;
  - **left the table:** every vertex off.

  None of the three is a stability failure. All are counted and reported, per kind.
- *Also reported:* episodes with any vertex off at the last state or at any logged step boundary (the trajectory log holds step boundaries, not every physics step).

**The fall test.** Flex's scene has no floor, so a shirt that leaves the table falls until the runner's position bound (a vertex beyond ±3 m) stops it, and the runner flags that stop as an explosion. A runner stop counts as a fall, and the episode as stable, only if every condition below holds. Anything else stays a numerical explosion and a stability failure.
1. The runner's explosion test stopped it, and its state stayed finite, with no MuJoCo warning and no error.
2. Every vertex was off the table at the stop. A shirt still partly on the table cannot reach the bound without tearing apart.
3. Its largest vertex velocity component stayed within free fall from where it was let go. The limit is √(2g(h + 3 m)) + g·Δt, with h the height above the table top to which the gripper carried the held point before letting go, and Δt the runner's 20 ms check interval. The limit stays below the runner's own 20 m/s speed test, so the position bound, not the speed test, stopped it. An episode with no logged release point (anything but a drop) cannot show this and stays an explosion.
4. Its peak edge stretch stayed within the largest that the run's stable, on-table episodes of the same kind reached: the shirt kept its shape while it fell.
   *Caveat: this condition can read a real fall as an explosion.* A shirt dragged over the table's edge stretches more than one that stays on the table. In the physics test's reduced scene (`tests/test_gate_b.py::test_a_real_fall_off_the_table_stops_on_the_bound_in_free_fall`: decision 027's mesh, no collision patches, the gate's 5 ms step), a real fall over the far edge peaked at 1.72× stretch, against 1.19× for its on-table twin (test outputs, not registry runs). That test failed on its first try for this reason. Drop 21744 passes condition 4 only because Gate B's stable on-table drops reached 2.55×. In a run whose stable drops stretch less, a genuine fall would be read as a numerical explosion and fail stability. The error is strict, never loose, but it matters for XPBD: if its runner has no floor and stops falling shirts on a bound, its stability failures that rest on this condition must be visible. The `score` reading lists every runner stop it read as an explosion, per kind, with the fall test's numbers (`runner_stops_read_as_explosions`: peak stretch next to the reference, speed next to the free-fall limit); flex has none.
5. Every rest state it measured stayed below the 1.3× bar.

A runner whose scene has a floor (XPBD's may) never needs the fall test for a fallen shirt. The shirt lands on the floor, its episode ends, and the off-table test reports it as left the table; it stays a stability failure only if it fails a numerical criterion. A runner with its own position or speed bound has its stops read by the same test, with its own bound in the free-fall limit.

**Flex under these tests** (run `20261203-164950-B-gate-score`, from the records and trajectory logs of `20261203-094338-B-gate-fold` and `20261203-120606-B-gate-stress`):
- 0 numerical failures: no NaN, MuJoCo warning, error or solver halt in any of the 2,000 episodes, and no rest stretch at or over 1.3× (worst 1.287×).
- **Drop 21744** is the one runner stop. It passes the fall test: finite state, no warning or error, 1,974 of 1,974 vertices off the table, largest vertex speed 7.95 m/s against a free-fall limit of 8.28 m/s from its 0.328 m lift point, peak stretch 1.40× against the stable on-table drops' 2.55×, and rest stretch 1.004× after its start settle. So it is stable, with the outcome "left the table".
- Off the table at the last state:
  - 1 left the table (21744);
  - 180 partly off: 91 pick-and-place (up to 464 vertices) and 89 drops (up to 756 vertices);
  - 1,819 on the table, all 1,000 fold episodes among them.
- With some vertex off at the last state or a logged step boundary: 192 (4 folds, 98 pick-and-place, 90 drops). The 4 folds (seeds 20208, 20213, 20823, 20939) each had 1–2 vertices pressed 1.5–1.8 cm into the 3 cm table top after the start settle (seed 20208 also after its first fold), inside its footprint. All of those vertices were back on top by the episode's end.

**Why this does not loosen the bar.** Under Connor's answer 4 no off-table outcome is a stability failure, so the choice of off-table test cannot move the stability bar. Counting the 180 partly-off episodes as off-table outcomes, or the 192 with a vertex off at any logged state, changes only what is reported. The one way to loosen the bar would be to read a numerical explosion as a fall, and the fall test is strict: every condition must hold. Under it, flex's stability result rests on one reclassified stop, 21744, whose numbers are above.

## Evidence

**Gate B on flex `emp256_m0.5_2k`, robot-sim `6ff624c`, MuJoCo 3.7.0, M5 Pro** (figures `docs/studies/gate-b/gate-b.png`, `depth-layers.png` and `depth-order.png`, from `figures/gate_b.py`). Power:
- the fold and stress runs: mains at 100%;
- the throughput run: mains until its last 8 minutes;
- the depth re-render and the browser bound: battery, in the automatic power mode.

| Check | Pass bar, as read (above) | Measured | Verdict | Runs |
| --- | --- | --- | --- | --- |
| Stability | 2,000 randomized episodes with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest; a shirt off the table reported apart | **2,000 of 2,000 stable**: folds 1,000 / 1,000, pick-and-place 500 / 500, drops 500 / 500. No NaN, MuJoCo warning or error in any episode. Worst edge stretch at rest 1.287× (fold seed 20939, after its start settle; 99th percentile 1.196×), pick-and-place 1.223×, drops 1.152×. One shirt left the table: drop seed 21744. One gripper lifted a corner to 31.7 cm near the table's far edge (y = 0.347 m of the placeholder table's 0.40 m) and let go. The whole shirt (1,974 vertices) slid off and fell, and the runner stopped it when a vertex passed −3 m. It passes the fall test (above). 180 more episodes ended partly off the table | **PASS** | `20261203-094338-B-gate-fold`, `20261203-120606-B-gate-stress`; read in `20261203-164950-B-gate-score` |
| Layering, vertices | after each fold, < 1% of vertices inside another layer, on the mean over the fold episodes | Mean over the 1,000 fold episodes after folds 1 / 2 / 3: **0.26% / 0.34% / 0.82%** (95% bootstrap intervals 0.22–0.30%, 0.31–0.39%, 0.75–0.90%). Per episode, 58, 77 and 230 of the 1,000 are at or over 1% after the three folds (the hem fold's median 0.51%, 90th percentile 1.57%, worst 15.6%); 756 are under 1% after all three, so 244 are at or over 1% after at least one fold | **PASS** | `20261203-094338-B-gate-fold`; read in `20261203-164950-B-gate-score` |
| Layering, depth render | the order of heights: ≥ 90% of scored pixels closest to their own count's median height, and the medians rise with the count in every shirt | The same 50 folded shirts re-rendered from their logged states (ZED Mini left, HD2K). Of 3,343,082 scored pixels, **46.0%** are closest to their own count's median height. All 50 shirts fall below 90% (median 44.6%, lowest 22.8%), and the medians rise with the count in **1 of 50** shirts. Heights above the table per mesh count (median, 10th–90th percentile): 2 layers 9.3 mm (4.8–28.8), 4 layers 26.3 mm (12.8–45.8), 6 layers 31.3 mm (17.3–50.3), 8 layers 40.8 mm (25.8–57.3), 10 layers 41.8 mm (30.8–58.8). Each count spreads 24–33 mm between its 10th and 90th percentiles, while the medians of neighbouring even counts are 1–17 mm apart, so a height does not say which count it belongs to. The re-render reproduces the first run's numbers: the protocol's D = E share (17.6% against 90%), the median 13.5 mm above resting layers, and the figure still, byte for byte. So `media/manifest.csv` keeps one row for the still, the first run's, and its caption names the re-run | **FAIL** | `20261203-164016-B-gate-depth` (and `20261203-131112-B-gate-depth`) |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores, measured *(7 Dec 2026: spec 6's words end at "cores"; "measured" and "never extrapolated" are this decision's reading, the Throughput bullet above, with the process count from Connor's answer 1)* | The fold stage's 1,000 episodes (seeds 20000–20999) on **14 processes**, 14 of the 15 cores, under memguard and heavylock: 8,494.6 s, **423.8 episodes per hour**. The 10-process run measured 421.2. On 14 processes each episode took 1.39× as long (mean 118.4 s against 85.1 s), so the rate barely rose; the cause was not measured. Every one of the 1,000 records is identical to the 10-process run's on the compared fields (stability, stretch, speed, physics steps, spec 1's metric and the layering after each fold; 0 of 1,000 differ). Memory peaked at 9.0 GB in all. Power: mains, until the laptop was unplugged at 16:32 (`pmset` log), 8 minutes before the end; the rest ran on battery in the automatic power mode, not Low Power Mode. The completion rate stayed at 61–66 episodes per 9 minutes throughout, and was 62 in the interval that spans the switch. Never extrapolated | **FAIL** | `20261203-141839-B-gate-throughput` (and `20261203-094338-B-gate-fold`) |
| Browser | the two-arm fold scene at ≥ 0.5× real time in Chrome; for flex, an upper bound | Simulo has no flex cloth, so this is an upper bound, not the check. **Native, one process, whole fold episodes** (seeds 20000–20004, Python driver included): **0.22×** real time (58.0 s simulated in 260.4 s; 0.21–0.23× per episode). **The same model, stepped from the same states.** The scene is exported with its repaired `flex_bending` and stepped from 21 states of fold seed 20000, captured every 100 steps through the three folds, with the attachments released; each state is run for 5 steps, 10 times. Native MuJoCo 3.7.0 `mj_step` runs at 0.31×. npm `@mujoco/mujoco` 3.6.1, the WASM build Simulo's worker runs, under Node v24.14.1, runs at **0.25×**: 1.19–1.31× native's time per step (mean 1.24×), with the same contact count on the first step in all 21 states. The bound, the larger of 0.22× and 0.25×, is **0.25×**, half the bar. Chrome runs the same WASM build in the same JavaScript engine (V8), and adds rendering, the worker's messages and the two arms the fold scene needs; so it cannot be faster. Even native `mj_step` alone (0.31×) is below the bar. Power: battery (95% to 92%, automatic power mode); the 1-minute load average was 2.8 at the start and 2.0 after the native episodes | **FAIL**: out of reach | `20261203-164259-B-gate-browser` |
| Parity | Simulo and headless agree on ≥ 90% of 50 episodes | Cannot be measured: Simulo has no flex cloth at `6ff624c`, so there is no Simulo episode to compare with. *Since 5 Dec 2026:* parity was measured with Simulo's headless runner flex-run (the worker's flex code under Node) at robot-sim `de51b86`, on nominal material: 40 of 50 agree against 45, FAIL (decision 040). | **cannot be measured** | — |
| Real fit | hardware phase | Not run: hardware phase | hardware phase | — |
| Full arms | spec 6: "full arms for every gate" | Every one of the 2,000 episodes used floating grippers; the flex runner has no full-arm mode | **not run** | — |

Also measured (reported, not gated):
- The scripted fold succeeds under spec 1's metric in 350 of 1,000 fold episodes: 35.0%, Wilson 95% 32.1–38.0%. That is 125 of 495 tucked starts and 225 of 505 untucked.
- With the material randomized over decision 026's ranges, the hem fold's mean layering (0.82%) sits above the pre-checks on nominal material (0.62% and 0.65%).
- Grasp noise worked as drawn: 255 missed and 185 slipped grasps in the pick-and-place episodes, and 65 and 62 in the drops. 501 of the 998 pick-and-place primitives used both grippers.

**XPBD** (robot-sim PR #56, open at `b800f45` when flex's Gate B ran, not merged into `feat/bimanual-fold`): no Gate B check could run on it. Its own PR records:
- no fold driver or episode server, no fold simulated, and uncalibrated compliances;
- measurements on a flat settle and stacked squares only: 0% inside another layer at a 1.5 mm collision thickness, and 1.02% at 2.0 mm from a missed contact in the settle's initial drop;
- 5.5×, 1.6× and 0.5× real time per instance at batches of 1, 16 and 64 on this Mac's GPU.

These are its PR's test outputs, not registry runs.

**Pre-checks** (decision 028 addendum): `emp256_m0.5_2k` held 0.19% / 0.30% / 0.62% and 0.18% / 0.28% / 0.65% on two 50-seed sets at nominal material, every episode stable, at 417 and 420 episodes per hour on 10 processes (runs `20261203-040747-B-flex-layer-grid`, `20261203-051216-B-flex-layer-replicate`). Gate B's 1,000 randomized fold episodes reproduce the 10-process throughput (421) and keep the mean under 1%.

## Decision

**Gate B on flex `emp256_m0.5_2k`: FAIL. The bake-off continues with candidate 2, XPBD.**

*Superseded in part by Connor's decision of 4 Dec 2026 (decision 036): flex `emp256_m0.5_2k` is the training cloth, and XPBD work has stopped. The verdict below is the 3 Dec record.*

Flex fails three of the checks that can be measured.
- **Throughput** fails as Connor's answer 1 allows it to be measured: 423.8 episodes per hour on 14 processes, against 421.2 on 10. More processes made each episode slower, not the gate faster.
- **The browser bar is out of reach**: flex's step runs at 0.25× real time in the WASM engine Simulo uses, half the bar, before any rendering or arms.
- **The depth render** fails under the reading made in Connor's place on his answer 3: 46.0% of scored pixels against 90%. The folded shirt's heights overlap from one layer count to the next.

The verdict does not rest on that reading. Throughput alone, measured under Connor's own answer, fails flex, and the browser bound fails it again. Stability and the vertex layering pass under his answers 4 and 2. Parity cannot be measured.

Spec 3 stops the run when "a gate still fails after its phase's fallback", and spec 6's fallback for Gate B is the second candidate. XPBD has not been measured, so the run does not stop here. Its fold driver and episode server come first (Connor's answer 5). Its Gate B then runs on flex's 2,000 seeds under the readings above.

This decision stays **Proposed** until XPBD's Gate B:
- If XPBD passes, it is the training cloth (spec 6: "take the first that passes Gate B").
- If XPBD falls short too, the run stops and asks, with both candidates' paired numbers.

Until then, flex `emp256_m0.5_2k` stays the working training-cloth configuration for anything that does not need the gate. It is the only measured candidate. No training starts on it.

## Connor's answers

The Gate B stop asked five questions (PR #17, first round). On 3 Dec 2026 Connor answered: "1. Yes / 2. Whatever is easiest to pass / 3. Your decision / 4. No / 5. Sounds good".

| Question | His answer | What it means here |
| --- | --- | --- |
| 1. May throughput be measured on more than 10 processes (12 would be needed at flex's 10-process rate)? | "Yes" | Gate B's throughput may be measured on more than 10 processes, under the memory guard and the heavy lock. This lifts the 10-process cap for the throughput measurement only; every other job keeps it. The run used 14 of the 15 cores (that number made in Connor's place). |
| 2. Is the layering bar a mean over episodes or a bound on every episode? | "Whatever is easiest to pass" | The mean over the fold episodes after each fold. The per-episode counts are reported too. |
| 3. How should "the depth render shows the expected layer count" be read for lofted folds? | "Your decision" | The orchestrator's reading, made in Connor's place: the order of heights (Readings, above). Real folded shirts loft too, so a count read from height over a resting layer's pitch would fail on lofting alone. The heights per count are reported, and the hardware phase's captures of a real folded shirt check them (open item). |
| 4. Should drops keep the shirt over the table, or does losing it count as an explosion? | "No" | Drops stay as they are, and a shirt that leaves the table is not an explosion and not a stability failure; it is reported separately as an off-table outcome. NaN, explosion, solver halt and a rest stretch of 1.3× or more stay failures. The runner's explosion test flagged a falling shirt, so a test now tells a fall from an explosion (above). |
| 5. Which robot-sim work comes first: flex in Simulo with a cloth episode server and a full-arm runner, or XPBD's fold and episode server? | "Sounds good" (to XPBD first, the orchestrator's answer in his place) | XPBD's fold driver and episode server come first. Flex in Simulo's worker (streaming flex vertices, the bending repairs, about 200 collision patches per garment), a flex cloth episode server and a full-arm flex runner wait. They are needed only if the bake-off comes back to flex. |

`docs/SPEC.md`'s Amendments block lists these answers, as it lists decision 020's.

## History

- **First round (3 Dec, before the answers):** flex's runs, read under the protocol. Stability 1,999 of 2,000: drop 21744 was counted as the explosion the runner flagged. Layering passed on the mean. The depth rule D = E reached 17.6% against 90%, and throughput was 421.2 per hour on 10 processes. The run stopped and asked the five questions.
- **Second round (3 Dec, the orchestrator's ruling in Connor's place):** the bake-off continued with XPBD instead of stopping. Strict readings were fixed for the rest of the bake-off: every episode under 1% after each fold, the 90% D = E rule, a shirt off the table counted as a stability failure, and at most 10 processes. Flex failed all four checks that ran under them. A review then found that "leaves the table" had no exact test.
- **Third round (3 Dec, Connor's answers):** his answers replaced the strict readings. Flex was re-read from its saved runs, and only what the new readings needed was re-run: the throughput on 14 processes, the depth render read by the order of heights, and the browser bound. The off-table and fall tests above were written. No bar, seed, metric or layering definition changed.
- **Review of the third round (3 Dec):** the `score` reading built its overall failure and stable counts from each kind's list of failing seeds, which the record cuts at 200. A kind with more than 200 failures would have been undercounted. The counts now come from each kind's count (a test with 250 failures in one kind). The reading also lists every runner stop it read as an explosion (`runner_stops_read_as_explosions`, condition 4's caveat), and it counts an episode of no Gate B kind as unread, not stable. A re-read of flex's runs with the fix reproduced every number of `20261203-164950-B-gate-score`: flex has no failure, no such stop and no such episode. That run stands and was not re-registered.
- **Review of the fourth round (4 Dec):** `gate_b score` gave a gate-deciding line to any set of runs. Read over smoke runs, it would have claimed three gates, and a test expected exactly that from 7 episodes. It now decides only over Gate B's episode sets ("What a registry line decides", above). The same rule now covers the depth run and the browser bound, which wrote their gate for any run on a clean tree. The per-kind lists of falls and of runner stops read as explosions stop at 50 entries, so a count of each now sits beside them (`fell_count`, `runner_stops_read_as_explosions_count`). The 8 manifest captions of drop 21744's clips said it "failed the stability check"; they now say it is an off-table outcome under answer 4. A re-read of flex's runs with the fix (`--no-record`) changed no field of `20261203-164950-B-gate-score`. It only added the new counts (0 falls in the folds and pick-and-place, 1 in the drops; 0 stops read as explosions) and the episode sets, both complete. The registered depth runs score exactly seeds 20000–20049, and the browser bound is 0.25×, so every registered line keeps its gate and none was re-registered.
- **Review of the fifth round (4 Dec):** a reading took `dirty` only from the tree it ran on, never from its source runs. Run on a clean tree, `gate_b score` over dirty or `--no-record` runs with Gate B's full seed sets decided all three gates, and `gate_b_depth` had the same hole through `--source-run`. Both now decide only from source runs that are registered clean, at the reading's robot-sim commit, with the candidate as read now ("What a registry line decides", above). `gate_b score` decides throughput only when the throughput run reproduces the fold run's records, and `gate_b_depth` prints its gate under `--no-record`. A `--no-record` re-read of flex's runs on a clean tree at robot-sim `6ff624c` changed no field of `20261203-164950-B-gate-score`. It only added the new `source_runs` record, with all three runs clean, and the fields added in the fourth round. It decided the same three gates, and the throughput run pairs with all 1,000 fold records, none differing. Both registered depth lines keep B-layering-depth under the new rule; their source run is the registered fold run. No line was re-registered.
- **Rebase and the seed tests (5 Dec):** rebased onto main, both registry tests on 20000–21999 failed on E1's re-renders of Gate B's logged shirts and on the camera-service bench that replays one of them. Connor chose option (a), "I recommend a as well": runs that only re-render logged Gate B states are exempt (Seeds, above). On review the exemption was narrowed to Gate B's episode runs as sources and to runs outside phase B, and this record now says that the tests trust the source a registry line declares. Dated pointers mark where this record's 3 Dec text is overtaken: the robot-sim pin (`de51b86` since PR #28, under Commits / runs) and parity, measured on 5 Dec (decision 040; in the Status and in the results table). No run or number of this record changed.
- **Post-approval follow-ups (7 Dec, PR `records/followups`):** from PR #17's last review, the seed tests' exemption is narrowed to phase-E runs and a Gate B run is told by its anchored run_id and phase field (Seeds, above; two new tests, written first); the index row points to parity (decision 040, and decision 044 for the training cloth); a "Not verified" section says that a re-read at a later robot-sim lock decides nothing. No run or number of this record changed.

## Open item for Connor

*Since 4 Dec 2026 (decision [036](036-connor-answers-gate-b.md)): Connor took the depth render out of Gate B, so this condition no longer decides a gate. The heights per layer count are still reported. The item is kept as it was written.*

- **The depth reading's rise condition** (from the fourth review; not changed). The reading needs the count groups' median heights to rise with the count in every shirt. A tiny group can break that on its own: in seed 20000, the 1-layer group is 46 pixels at 34.1 mm and the 7-layer group 47 pixels at 34.9 mm (run `20261203-164016-B-gate-depth`). The large groups break it there too, though: the 6-layer group (13,293 pixels) sits at 36.5 mm and the 8-layer group (24,743 pixels) at 26.9 mm. A minimum group size, or weighting by pixels, would make the condition less strict. It was not changed, because a reading is not changed after a candidate has been scored on it. Flex fails the depth reading on the pooled share alone (46.0% against 90%), so the change would not move its verdict. Connor's decision of 4 Dec 2026 (decision 036) takes the depth render out of Gate B, so the condition decides nothing now. The question returns only if a depth count is read as a check again; that is Connor's call.

## Not verified

- *(Added 7 Dec 2026, after PR #17's post-approval review.)* **A re-read of these runs today decides nothing.** `gate_b score` and `gate_b_depth --source-run` keep a gate only if every source run is registered clean at the robot-sim commit of the checkout they run with (`gate_b.source_provenance`, "What a registry line decides" above). Every run of this record was registered at robot-sim `6ff624c`, and `robot_sim.lock.json` has pinned later commits since 5 Dec (`de51b86`; `7ef1a21` since PR #31). A re-read with robot-sim at the lock reports each source run "at robot-sim 6ff624c, not de51b86" (at `7ef1a21`: "not 7ef1a21") and gives no gate. That fails closed, as intended: the registered readings keep their gates, and a re-read that should decide needs robot-sim checked out at `6ff624c`. Checked on 7 Dec by calling `source_provenance` on the fold, stress and throughput runs (`20261203-094338-B-gate-fold`, `20261203-120606-B-gate-stress`, `20261203-141839-B-gate-throughput`) at `de51b86`, `7ef1a21` and `6ff624c`: it passes only at `6ff624c`. `gate_b score` itself was not re-run.

## What would reverse it

*Since 4 Dec 2026: Connor decided the bake-off (decision [036](036-connor-answers-gate-b.md)). Flex `emp256_m0.5_2k` is the training cloth, amended on 5 Dec 2026 to `emp256_m0.5_2k_mu_mem256` (decision [037](037-connor-answers-fold-rate.md)), and XPBD was not adopted (decision [030](030-xpbd-cloth-backend.md)). The list below is the 3 Dec record.*

- **XPBD passes Gate B under the readings above.** It becomes the training cloth, and this decision is accepted with XPBD's runs. Flex's FAIL stands.
- **XPBD falls short.** The run stops and asks, with both candidates' paired numbers.
- **A flex configuration that passes the three checks it fails here**, with stability and layering still passing. It would need at least 500 episodes per hour measured, a step at least twice as fast in WASM (0.5× against 0.25×), and folded shirts whose heights order their layer counts; for example, a lighter collision set or a flatter fold. Flex would then need Simulo integration (worker streaming, the bending repairs, the patches) before the browser and parity checks could be measured, and that is Connor's call.
- **The task package's work surface replaces the placeholder table.** The drops that left it, or ended partly off, would be re-run on it, for both backends.
- **The hardware phase's folded-shirt captures** show heights per layer count unlike the simulated ones. The depth reading's absolute heights would then need a closer look before Phase D trains on depth.
