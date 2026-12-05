# 040 — Gate B parity protocol on the flex training cloth: nominal material, the fold episode, outcome agreement

- **Date:** 2026-12-05
- **Phase:** B
- **Status:** Proposed. Written with the harness, before the gate run; the result is added below once the run is in.
- **Made in Connor's place:** yes. This record chooses: nominal material instead of decision 026's randomized draw, the scripted fold as the only episode kind, what "outcomes agree" means, how the frozen seeds reach a bundle, how Simulo's held vertices are read, and the informational run on training seeds 1000–1049. Connor's own parts are spec 6's check and bar and his amendment 4 ("Parity stays", recorded as his decision 036 of 4 Dec 2026).
- **Commits / runs:** branch `training/flex-parity`; robot-sim `feat/bimanual-fold` at `de51b86` (flex in Simulo's worker, robot-sim decision 038, PR #60), pinned in `robot_sim.lock.json`. Runs: see [the study](../studies/flex-parity.md).

## Context

Spec 6, Gate B: "Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes". Decision 029 recorded parity as "cannot be measured" (Simulo had no flex cloth) and gave it no protocol beyond "spec 6's check". Connor's amendment 4 keeps parity in Gate B and asks for flex to be built into Simulo's worker and measured. Robot-sim now has it: `flex-run` runs the worker's own flex code headless in Node (MuJoCo WASM) on a bundle written by `scripts/bimanual-flex/flex_scene.py`, which also runs the same bundle natively.

The held-out file reserves a set for this check: `gateB_parity`, 50 seeds, "Gate B Simulo vs headless parity episodes." Spec 3 stops the run if "native and Simulo success differ by more than 10 points".

Gate B's own episodes (decision 029, `training/cloth/gate_b.py` on the unmerged `records/gate-b`) draw each episode's material from decision 026's ranges (areal density, bending rigidity, Poisson ratio, cloth-on-table friction).

## Options

**Material.**
1. *Decision 026's randomized draw, as Gate B's fold episodes.* Not possible at `de51b86` without a robot-sim change: flex_scene.py's `episode` and `score` load the bundle with `sweep.candidate("emp256_m0.5_2k")`, the nominal scene, and refuse a bundle whose scene hash differs (`load_bundle`). The draw itself (`gate_b.sample_material`) is not on `main` either.
2. *Nominal material (decision 026's nominal values), as every flex_scene.py bundle.* Chosen.

**Episode kinds.**
1. *Gate B's mix: folds, pick-and-place and drops.* flex_scene.py's `episode` runs only the scripted fold, and flex-run's floating action list (`simulo-flex-actions/1`) has pick-and-place steps with given grasp outcomes but no drop. A robot-sim change on both sides.
2. *The scripted Tier-1 fold, floating grippers, no grasp noise (flex_scene.py's episode).* Chosen.

**What "outcomes agree" means.**
1. *Spec 1's success (IoU, area, on the table, step count) and the episode ran to its end, on each side, scored by the same native scorer (`flex_scene.score`, `training/eval/fold_metric.py`).* Chosen: spec 6 says "outcomes", and spec 1's success is the outcome every other gate counts.
2. *The final states within a distance.* Not what spec 6 asks; reported per episode instead (largest, mean and 95th-percentile vertex distance, also at every step boundary).

**Frozen seeds to bundles.** flex_scene.py's `bundle` refuses reserved seeds by design. A narrow evaluation-only sampler (`training/eval/heldout_sampler.py`) accepts a seed only if it is in the named frozen set and builds the same start the training construction builds (`scripted_fold.seeded_garment`); the training samplers cannot reach it. The bundle is written by flex_scene.py's own `write_bundle`, imported from the pinned robot-sim checkout. A test checks that this path writes byte-identical bundles to `flex_scene.py bundle --seed N` for training seeds 1000 and 1001.

**Which vertices each grasp holds.** flex-run records held counts per step, not vertex ids. The native side records ids with an observer on `AttachmentGrasp.close`. The Simulo side re-runs each job through `tools/flex_parity/grasps.ts`, built from the pinned checkout's own modules (flex-run's floating path, `runFlexEpisode`), with an observer on the grasp's `close`; its final state must equal flex-run's byte for byte, or the episode's ids are not reported.

**Informational run.** The whole pipeline is built and debugged on training seeds 1000–1049 (decision 028's grid seeds; they pair with the fold-rate study) and registered; it decides nothing.

**Once, enforced.** The gate stage refuses to start when a gate run's registry line or run folder exists, unless `--rerun-after-infrastructure-failure '<what failed>'` names the failure; the new line records it. A re-run is never allowed because of a result.

**Descriptive numbers next to the bar.** Most episodes on this cloth fail on both sides (8 of 50 fold on seeds 1000–1049 in the fold-rate study), so raw agreement is high by chance alone. The agreement expected by chance from the two success rates and Cohen's kappa are reported next to the bar; they do not change it. So is whether flex-run executed exactly the native picks, yaws and places.

**Engines.** Native: MuJoCo 3.7.0 (Python). Simulo: npm `@mujoco/mujoco` 3.6.1, the package robot-sim's worker and flex-run load, whose WASM reports engine version 3.7.0 (`mj_versionString`, recorded in each run's config). The comparison is the same MuJoCo version, native against WebAssembly.

## Evidence

- flex_scene.py at `de51b86`: `load_bundle` (`cfg.hash() != manifest["sceneHash"]` → refuse) and `episode` (`sweep.candidate(CANDIDATE)`).
- Smoke on training seed 1000 (scratch, not registered): native and Simulo held the same vertex ids at all three steps; the grasp tool's final state was byte-identical to flex-run's; flex-run's and the native final states were byte-identical to robot-sim PR #60's review run.
- Results: below, once the gate run is in.

## Decision

Measure parity on nominal material with the scripted fold, as flex_scene.py defines its bundle and episode, on the 50 `gateB_parity` seeds, once, from a harness committed before the run. Agreement is spec 1's success (and an episode that ran to its end) on both sides by the same native scorer. A line decides the check (`gate: "B-parity"`) only from clean trees at the pinned commit, on exactly the 50 seeds, with every episode run on both sides. Bar 45/50 (spec 6). If the two sides' success rates differ by more than 10 points, the records are finished and the run stops and asks (spec 3).

## What would reverse it

- **robot-sim's flex_scene.py takes the bundle's own scene configuration** (episode and score), and Gate B's material sampler is merged. Parity would then be re-measured on the randomized draw, a new frozen run on the same set, with this one kept.
- **A native full-arm runner** for flex. flex-run has an `arms` mode (joint commands), but flex_scene.py has no full-arm episode, so there is nothing native to compare it with. Spec 6 asks for full arms in every gate; this measurement uses floating grippers only.
- **Stress episodes in flex-run** (drops, pick-and-place with grasp noise): parity on Gate B's whole mix.
