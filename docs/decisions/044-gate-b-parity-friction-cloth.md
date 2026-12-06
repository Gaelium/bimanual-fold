# 044 — Gate B parity on the training cloth `emp256_m0.5_2k_mu_mem256`: decision 040's protocol, the frozen set run once per cloth

- **Date:** 2026-12-06
- **Phase:** B
- **Status:** Accepted for this measurement. The rule below was committed with the harness before any gate seed ran on this cloth. **Result:** pending (filled in after the run, below).
- **Made in Connor's place:** partly. Connor's own: the training cloth (decision 037), that Gate B's parity result comes from it, and that the `gateB_parity` seeds may be reused ("Reusing the gateB_parity seeds is fine; nothing is tuned on them"). Made here: how the harness admits that one reuse (once per cloth, keyed by the cloth's recorded name), that a run whose cloth cannot be read blocks every cloth, and keeping decision 040's other choices (nominal material, the scripted fold, the agreement rule, the bar) unchanged.
- **Commits / runs:** branch `training/parity-friction`; robot-sim `feat/bimanual-fold` at `7ef1a21` (PR #63, the friction cloth in Simulo's flex path, and PR #62, the single-arm E-STOP fix), pinned in `robot_sim.lock.json`. Harness `training/eval/flex_parity.py` (decision 040's, with `--candidate`), tests `tests/test_flex_parity_friction.py`. Runs: filled in below. Study: [flex-parity](../studies/flex-parity.md), section 8.

## Context

Spec 6, Gate B: "Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes". Decision 040 measured it on the earlier training cloth `emp256_m0.5_2k`: 40 of 50, FAIL (run `20261205-130047-B-gate-parity`). Connor then changed the training cloth (5 Dec 2026, decision 037, his words):

> Gate B's parity result must come from this cloth. Reusing the
> gateB_parity seeds is fine; nothing is tuned on them. If the old-cloth
> parity run finishes first, keep it as a check of the port.

Decision 040's harness runs the frozen set once, enforced in code: the gate stage refused to start while any `*-B-gate-parity` line or folder existed. So the reuse Connor allowed needs a code change. robot-sim `7ef1a21` writes both cloths (`scripts/bimanual-flex/flex_scene.py --candidate`; a bundle's manifest names its cloth, and `episode` and `score` take it from there); decision 040's harness refused any flex_scene.py whose `CANDIDATE` was not `emp256_m0.5_2k`.

## Options

**How the frozen set may run again.**
1. *Once per cloth, keyed by the cloth's recorded name.* Each gate line and run folder records its cloth (`config.candidate_name`; `run.json`, written before anything else in a new run folder; `summary.json`). The gate stage counts only earlier gate runs of the same cloth; a line or folder that records no cloth counts for every cloth. **Chosen**: it is the narrowest change that admits Connor's one reuse. The old cloth keeps exactly its one run (a test reads the registry), and a second run on either cloth is refused as before.
2. *A flag that names Connor's permission and allows one more run of any cloth.* Wider than his words (a third run on the old cloth would pass) and it hangs on a flag, not on what the run measured.
3. *A new frozen set for the new cloth.* Not needed: Connor allowed reusing `gateB_parity`, and new held-out sets are generated once at setup.

**Everything else** is decision 040's, unchanged: nominal material, the scripted Tier-1 fold with floating grippers and no grasp noise, agreement = spec 1's success on both sides by the same native scorer, bar 45 of 50, spec 3's stop at more than 10 points apart, the evaluation-only sampler, the descriptive kappa and chance agreement.

**Gate B's per-seed material draw as a second number.** Not possible at `7ef1a21` without a robot-sim change: flex_scene.py's `write_bundle` accepts only a candidate's exact scene (`candidate_of`), and `load_bundle` refuses a manifest whose scene hash is not the candidate's, so a scene with drawn material is refused on both sides (`tests/test_flex_parity_friction.py`). The draw itself (`gate_b.sample_material`) also refuses `gateB_parity`'s seeds by range (`training_seed`). So, as in decision 040, parity is measured on nominal material only.

**The default cloth.** `--candidate` defaults to `emp256_m0.5_2k`, decision 040's cloth, so its recorded commands mean what they meant. Run ids keep decision 040's form for it; the training cloth's add `-friction` (`-B-gate-parity-friction`, `-B-flex-parity-friction`, `-B-parity-bench-<side>-friction`).

## Evidence

- At `7ef1a21`, decision 040's cloth still bundles byte for byte as at `de51b86`: `floating.xml`, `cloth.xml` and `garment.json` for training seeds 1000 and 1001 equal those of run `20261205-123038-B-flex-parity` (a scratch check, not registered).
- For each cloth, the harness's three bundle paths write what `flex_scene.py bundle --candidate C --seed 1000` writes (`tests/test_flex_parity_friction.py`); the training cloth's manifest has cloth–cloth contact dimension 3 and a 256 MB arena.
- Results: below, after the run.

## Decision

Gate B's parity on the training cloth `emp256_m0.5_2k_mu_mem256` is measured with decision 040's protocol and harness, chosen by `--candidate`, on the 50 `gateB_parity` seeds, once for this cloth. The harness counts earlier gate runs by the cloth they record, so decision 040's run stays the old cloth's only one and is kept as a check of the port (Connor's words); a second run on the same cloth is refused unless an infrastructure failure is named, as in decision 040. Robot-sim is pinned at `7ef1a21`.

## What would reverse it

- **A robot-sim change that lets flex_scene.py carry a drawn material**, and an evaluation-only path for the draw on frozen seeds: parity would then be measured on Gate B's material draw too, with this run kept.
- **Another change of the training cloth**: one more gate run, on that cloth's name, under this rule.
- **Connor's reading of parity** (decision 040's options), if he chooses one.
