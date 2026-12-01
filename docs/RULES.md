# Working rules

These are the working rules of the bimanual T-shirt folding project, taken verbatim from section 3 of [`SPEC.md`](SPEC.md), followed by the constraints restated in the design-phase prompt (spec section 13). If anything here and the spec disagree, the spec wins; record the conflict in the journal and stop and ask.

## 3. Repos, branches and working rules

Rig designs, project code, training, hardware code and records go in [`bimanual-fold`](https://github.com/Gaelium/bimanual-fold); Simulo changes go in `robot-sim` on the dedicated branch `feat/bimanual-fold`. Connor merges that branch into `main`; the agent never does.

**Branches and layout**

- **`bimanual-fold` (primary; empty today and public).** Each work item gets its own branch and a PR into `main`; a fresh reviewer subagent reads it, then the agent merges it. Commit no secrets, keys, pairing codes or personal data.
- **`robot-sim`.** Work in a separate worktree. Each item goes on `bf/<item>` with a PR into `feat/bimanual-fold`, read by a fresh reviewer subagent (`cloth-reviewer` for cloth changes) before it merges there. One draft PR from `feat/bimanual-fold` into `main` stays open for Connor with a running summary.
- **Pinning.** `bimanual-fold` records the `robot-sim` commit behind every result, so results reproduce before Connor merges.
- **What goes where.** `robot-sim` gets general Simulo capabilities only: several robots per project, the training cloth backend, step-level image policies, the two-arm real-robot stack, a real-camera observation source and the ZED Mini camera model. Everything specific to this rig goes in `bimanual-fold`.
- **Bridge.** Edit it in `robot-sim/packages/robot-sim-bridge/` only. The public `robot-sim-bridge` and `ogc-cloth` repos are generated from `robot-sim`; never edit them or run the snapshot scripts.
- **`bimanual-fold` layout:** `hardware/` (gripper, camera platform, BOMs), `models/` (rig URDF/MJCF, servo profiles, task package), `training/` (expert, data, training, evaluation), `real/` (camera service, calibration, trial runner), `docs/` (spec, rules, journal, decisions, hardware procedures, reports, `paper/`, `video/`), `figures/`, `experiments/registry.jsonl`, `media/`.

**Working rules** (save as `docs/RULES.md` in `bimanual-fold` and point its `CLAUDE.md` to it; `robot-sim` work also follows that repo's own `CLAUDE.md`)

- **This spec is the approved plan.** It satisfies the `robot-sim` rule to plan first and wait for approval. Write a decision record for each real choice and keep going.
- **Repo rules still hold:** the code and testing standards in `robot-sim`'s `CLAUDE.md`, the invariants in `src/cloth/CLAUDE.md` for any OGC change, pnpm only, pinned versions, no new dependency without a stated reason.
- **Single-robot behaviour does not change.** Every existing `robot-sim` test passes unchanged and every frozen `*.mujoco.test.ts` number stays.
- **Test before fix.** A failing test exists before any fix or tuning change.
- **Never weaken a gate.** Thresholds, held-out seeds, randomization ranges, the depth pipeline and the success metric are frozen once set. The one planned change is the hardware-phase refit, which replaces priors with measurements, gets a decision record, and re-runs every sim gate. Never special-case evaluation seeds.
- **No privileged state at test time.** The deployed policy and executor see only what the real robot has: the ZED Mini capture, joint readings and gripper feedback. Simulator ground truth is for the expert, labels and metrics.
- **No invented numbers.** Specs, masses and prices come from fetched pages or measurements, cited. Priors used before a measurement exists are cited and labelled as priors. Unknowns are marked UNVERIFIED.
- **Hardware last.** Nothing waits on hardware mid-run. Build real-robot software against mock hardware and replayed camera frames.
- **Real hardware only with Connor present.** Never command the real arms outside a hardware session Connor has started. Keep the bridge's torque cap (0.6), 700 ms dead-man and slew limits at their defaults or stricter.
- **Record for the video and the paper as you go** (section 10). Nothing is reconstructed afterwards.
- **Say what was not verified.** Every session ends with a journal entry: what was done, what passed, what was not checked.

**Stop and ask** when:

- a gate still fails after its phase's fallback (report the numbers and what was tried);
- anything needs money: parts beyond the stated budgets, cloud compute, paid services;
- a change would alter single-robot behaviour or a frozen test number;
- native and Simulo success differ by more than 10 points;
- this spec conflicts with the code or `CLAUDE.md` in a way it does not settle.

Physical steps are never stops mid-run; they all wait for the hardware phase. When everything that can be done without hardware is done, stop with the hardware kit ready (section 11).

## From the design-phase prompt (spec section 13)

- **Hardware:** two AM-ARM200 arms and one ZED Mini. Only the grippers change; the camera sits on a fixed platform or a gripper, never on an added actuator. Gripper sensors only if Phase C shows a gain of at least 5 points, at $200 or less in total.
- **No spending:** never purchase anything, place orders, add items to a cart, create vendor accounts or request quotes. Never spend money on cloud compute, storage or any paid service.
- **Sim-only training:** the policy trains only on simulated data. Real data only calibrates the cameras, arms, servos, cloth material and depth pipeline.
- **Frozen evaluation:** no privileged simulator state at test time. Gates, held-out seeds, randomization ranges and the depth pipeline are frozen once set; the one planned change is the hardware-phase refit. Never special-case evaluation seeds.
- **robot-sim stays safe:** single-robot behaviour and every frozen `robot-sim` test number stay unchanged.
- **Nothing waits on hardware:** use cited priors where measurements come later, and build the real-robot software against mock hardware. Do not touch the one built arm.
- **Record as you go** for the video and the paper; nothing is reconstructed afterwards.
- **Order of work:** setup and scaffolding; Phase A; Phase B; Phase C; Phase D; Phase E software and its readiness gate; the hardware kit (section 11). Then stop.

## Repo conventions added at setup

These conventions were added at setup in decision [001](decisions/001-scaffolding-conventions.md). They make the rules above concrete without changing them.

- **Run IDs:** `YYYYMMDD-HHMMSS-<phase>-<slug>`, for example `20261201-210000-B-flex-stability`. Every training or evaluation run appends one line to `experiments/registry.jsonl` (schema in `experiments/README.md`).
- **Pinning `robot-sim`:** every registry line carries `robot_sim_commit` (full SHA of the `robot-sim` commit the run used) and `bimanual_fold_commit`. A run made from a dirty tree records `"dirty": true` and is not used for any gate.
- **Held-out seeds:** `experiments/heldout_seeds.json` is frozen at setup. Training, expert tuning and DAgger draw seeds only from the training range it declares. Code that samples training seeds must reject every reserved-range seed by range, including derived seeds, and keep seeds as integers.
- **Media:** curated clips go in `media/clips/` (Git LFS); raw footage stays in `../bimanual-fold-raw/`, a sibling folder of the checkout that the manifest names. Every file is a row in `media/manifest.csv`.
- **Commit identity:** commits in this public repo use the GitHub noreply address, not a personal email.
- **Branch hygiene for records:** rebase work branches onto `main`; never merge `main` into a work branch (no GitHub "Update branch" merge). After a parent branch is squash-merged, rebase a stacked branch with `git rebase --onto main <old-parent>`. Run `pytest experiments` before every merge; it checks the registry and manifest.
