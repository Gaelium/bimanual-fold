# 040 — Gate B parity on the flex training cloth: nominal material, the scripted fold, outcome agreement (result: FAIL, 40 of 50)

- **Date:** 2026-12-05
- **Phase:** B
- **Status:** Accepted for this measurement (made in Connor's place). The protocol below was committed with the harness at `dd1fbac` before any gate seed ran. **Result: Gate B parity FAILS on nominal material: 40 of 50 `gateB_parity` episodes agree, against 45** (run `20261205-130047-B-gate-parity`). Both sides fold 21 of 50, so spec 3's stop at more than 10 points apart is not reached.
- **Made in Connor's place:** yes. This record chooses nominal material instead of decision 026's per-seed draw, the scripted fold as the only episode kind, what "outcomes agree" means, how the frozen seeds reach a bundle, how Simulo's held vertices are read, and the informational run on training seeds 1000–1049. Connor's own parts are spec 6's check and bar, and his amendment 4 ("Parity stays", recorded as his decision 036 of 4 Dec 2026). Not made here: any reading of the bar after the result. Section "What could close it" lists the options for Connor; none was applied.
- **Commits / runs:** branch `training/flex-parity`; robot-sim `feat/bimanual-fold` at `de51b86` (flex in Simulo's worker, robot-sim decision 038, PR #60), pinned in `robot_sim.lock.json`. Harness `training/eval/flex_parity.py`, sampler `training/eval/heldout_sampler.py`, grasp tool `tools/flex_parity/grasps.ts`, tests `tests/test_flex_parity.py` and `tests/test_heldout_sampler.py`, all at `dd1fbac`. Runs (clean trees, each tagged `run/<run_id>`): `20261205-123038-B-flex-parity` (training seeds, informational), `20261205-130047-B-gate-parity` (the gate, run once), and the throughput benches `20261205-133051-B-parity-bench-simulo`, `20261205-133729-B-parity-bench-simulo`, `20261205-134449-B-parity-bench-native` and `20261205-134925-B-parity-bench-native` (1 and 4 processes on each side). Study: [flex-parity](../studies/flex-parity.md).

## Context

Spec 6, Gate B: "Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes". Decision 029 (PR #17, on hold) recorded parity as "cannot be measured" (Simulo had no flex cloth at `6ff624c`) and gave it no protocol beyond "Spec 6's check". Connor's amendment 4 keeps parity in Gate B and asks for flex to be built into Simulo's worker and measured. Robot-sim now has it: `flex-run` runs the worker's own flex code headless in Node (MuJoCo WASM) on a bundle written by `scripts/bimanual-flex/flex_scene.py`, which also runs the same bundle natively.

The held-out file reserves a set for this check: `gateB_parity`, 50 seeds, "Gate B Simulo vs headless parity episodes." Spec 3 stops the run if "native and Simulo success differ by more than 10 points".

Gate B's own episodes (decision 029, `training/cloth/gate_b.py` on the unmerged `records/gate-b`) draw each episode's material from decision 026's ranges (areal density, bending rigidity, Poisson ratio, cloth-on-table friction).

## Options

**Material.**
1. *Decision 026's randomized draw, as Gate B's fold episodes.* Not possible at `de51b86` without a robot-sim change: flex_scene.py's `episode` and `score` load the bundle with `sweep.candidate("emp256_m0.5_2k")`, the nominal scene, and refuse a bundle whose scene hash differs (`load_bundle`). The draw itself (`gate_b.sample_material`) is not on `main` either.
2. *Nominal material (decision 026's nominal values), as every flex_scene.py bundle.* **Chosen.**

**Episode kinds.**
1. *Gate B's mix: folds, pick-and-place and drops.* flex_scene.py's `episode` runs only the scripted fold, and flex-run's floating action list (`simulo-flex-actions/1`) has pick-and-place steps with given grasp outcomes but no drop. A robot-sim change on both sides.
2. *The scripted Tier-1 fold, floating grippers, no grasp noise (flex_scene.py's episode).* **Chosen.**

**What "outcomes agree" means.**
1. *Spec 1's success (IoU, area, on the table, step count) and the episode ran to its end, on each side, scored by the same native scorer (`flex_scene.score`, `training/eval/fold_metric.py`).* **Chosen**: spec 6 says "outcomes", and spec 1's success is the outcome every other gate counts.
2. *The final states within a distance.* Not what spec 6 asks; reported per episode instead (largest, mean and 95th-percentile vertex distance, also at every step boundary).

**Frozen seeds to bundles.** flex_scene.py's `bundle` refuses reserved seeds by design. A narrow evaluation-only sampler (`training/eval/heldout_sampler.py`) accepts a seed only if it is in the named frozen set and builds the same start the training construction builds (`scripted_fold.seeded_garment`); the training samplers cannot reach it. The bundle is written by flex_scene.py's own `write_bundle`, imported from the pinned robot-sim checkout. Tests check that this path writes byte-identical bundles to `flex_scene.py bundle --seed N` for training seeds 1000 and 1001.

**Which vertices each grasp holds.** flex-run records held counts per step, not vertex ids. The native side records ids with an observer on `AttachmentGrasp.close`. The Simulo side re-runs each job through `tools/flex_parity/grasps.ts`, built from the pinned checkout's own modules (flex-run's floating path, `runFlexEpisode`), with an observer on the grasp's `close`; its final state must equal flex-run's byte for byte, or the episode's ids are not reported.

**Informational run.** The whole pipeline is built and debugged on training seeds 1000–1049 (decision 028's grid seeds; they pair with the fold-rate study) and registered; it decides nothing.

**Once, enforced.** The gate stage refuses to start when a gate run's registry line or run folder exists, unless `--rerun-after-infrastructure-failure '<what failed>'` names the failure; the new line records it. A re-run is never allowed because of a result.

**Descriptive numbers next to the bar.** Most episodes on this cloth fail on both sides (8 of 50 fold on seeds 1000–1049 in the fold-rate study), so raw agreement is high by chance alone. The agreement expected by chance from the two success rates and Cohen's kappa are reported next to the bar; they do not change it. So is whether flex-run executed exactly the native picks, yaws and places.

**Engines.** Native: MuJoCo 3.7.0 (Python). Simulo: npm `@mujoco/mujoco` 3.6.1, the package robot-sim's worker and flex-run load, whose WASM reports engine version 3.7.0 (`mj_versionString`, recorded in each run's config). The comparison is the same MuJoCo version, native against WebAssembly.

## Evidence

- flex_scene.py at `de51b86`: `load_bundle` (`cfg.hash() != manifest["sceneHash"]` → refuse) and `episode` (`sweep.candidate(CANDIDATE)`); flex-run checks only that a job's seed is its bundle's (`training/cloth-headless/src/flexRun/run.ts`), so gate-seed bundles needed no robot-sim change.
- **Gate, `20261205-130047-B-gate-parity`** (once, code commit `494501a`, harness unchanged since `dd1fbac`): native folds 21 of 50, Simulo 21 of 50; **agree 40 of 50** (Wilson 95% 67–89%): 16 fold on both, 24 fail on both, 5 fold on native only, 5 on Simulo only (exact p = 1.0). Chance agreement 25.6 of 50, Cohen's kappa 0.59. Every failure on either side is the IoU condition; all 10 disagreements have an IoU within 0.05 of 0.70 on at least one side.
- **Training seeds, `20261205-123038-B-flex-parity`** (informational): native 8, Simulo 11, agree 39 of 50 (kappa 0.29). The native side reproduces the fold-rate study's run of the same starts exactly (`20261204-195549-B-flex-fold-rate`: the same success and IoU on 50 of 50).
- **Where they split** (gate set): the start settle leaves the two sides a median 0.02 mm apart (16 starts over 1 mm, 14 of them tucked; at most 17.4 mm); the first grasp holds the same vertex ids in 49 of 50; after the first fold step 48 of 50 are more than 1 cm apart (median worst vertex 7.1 cm); the same ids are held in 29 of 50 at the second step and 1 of 50 at the hem fold; the final states are a median 11.8 cm apart at the worst vertex.
- Smoke on training seed 1000 before the harness was frozen (scratch, not registered): native and Simulo held the same vertex ids at all three steps; the grasp tool's final state was byte-identical to flex-run's; flex-run's and the native final states were byte-identical to robot-sim PR #60's review run.
- **The measurement's own checks** (both runs, 100 episodes): flex-run executed exactly the native actions in 100; the grasp tool's final state equals flex-run's in 100; the native re-score equals the native record in 100.
- **Throughput** (amendment 2): flex-run on 10 processes ran each 50-episode batch in 630 s and 646 s (286 and 279 episodes per hour), stepping at 0.12× real time per process (compile excluded) and 0.09× with compile and the batch's tail; native 432 and 405 per hour. On 1 and 4 processes flex-run runs 45 and 164 episodes per hour (stepping at 0.184× and 0.170× real time), native 65 and 239 (0.220× and 0.210×); every bench episode's final state is byte-identical to the training run's, on both sides (25 of 25 each).

## Decision

Measure parity on nominal material with the scripted fold, as flex_scene.py defines its bundle and episode, on the 50 `gateB_parity` seeds, once, from a harness committed before the run. Agreement is spec 1's success (and an episode that ran to its end) on both sides by the same native scorer. A line decides the check (`gate: "B-parity"`) only from clean trees at the pinned commit, on exactly the 50 seeds, with every episode run on both sides. Bar 45/50 (spec 6). If the two sides' success rates differ by more than 10 points, the records are finished and the run stops and asks (spec 3).

**Read under that protocol, parity FAILS: 40 of 50.** Nothing was tuned toward the bar and no reading changed after the result.

## What could close it (Connor's options; none applied)

1. **The same arithmetic on both sides**: train headless on flex-run itself (the worker's code under Node; 286 against native's 432 episodes per hour on 10 processes), or build native MuJoCo with the WASM build's floating-point behaviour (bit-identity UNVERIFIED). Either is a robot-sim or build change, and the first changes spec 1's "headless native" S2.
2. **Read parity on rates**, as spec 1 reads S1 against S2 ("within 10 points"): 21 against 21 here. A change to how a frozen gate is read.
3. **Episodes that land far from the IoU bar**: Phase D's expert, or the training-cloth question pending with Connor (cloth–cloth friction, PR #26: 38 of 50 folds on seeds 1000–1049 with a 256 MB arena). Not measured for parity.

## What would reverse it

- **robot-sim's flex_scene.py takes the bundle's own scene configuration** (episode and score), and Gate B's material sampler is merged. Parity would then be re-measured on the randomized draw, with this run kept. The protocol drafted before the run said "on the same set"; since `gateB_parity` is now spent, reusing it is Connor's call, and a new frozen set is the alternative.
- **A native full-arm runner** for flex. flex-run has an `arms` mode (joint commands), but flex_scene.py has no full-arm episode, so there is nothing native to compare it with. Spec 6 asks for full arms in every gate; this measurement uses floating grippers only.
- **Stress episodes in flex-run** (drops, pick-and-place with grasp noise): parity on Gate B's whole mix.
- **Connor's reading of parity** (options 1–2 above), or a change of the training cloth (option 3): parity measured again under it.
