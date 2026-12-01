# bimanual-fold

Two AM-ARM200 arms and one ZED Mini fold a T-shirt with a policy trained only in simulation. This repo holds the rig designs, models, training, real-robot code and every record. General Simulo changes live in `robot-sim` on branch `feat/bimanual-fold`, never here.

Read these first; they are binding:

- [`docs/SPEC.md`](docs/SPEC.md) — the approved plan (goal, gates, phases A–E, hardware phase). It satisfies the `robot-sim` rule to plan first and wait for approval.
- [`docs/RULES.md`](docs/RULES.md) — working rules, stop-and-ask conditions, branch and repo conventions.

## Records (spec section 10) — update as you go, never afterwards

- `docs/journal/YYYY-MM-DD.md` — one entry per session: goal, hypothesis, what changed, results with numbers, surprises, dead ends, what was not verified, next step. Link commits, run IDs and clips.
- `docs/decisions/NNN-title.md` — one per real choice: options, evidence, decision, what would reverse it. Index in `docs/decisions/README.md`.
- `experiments/registry.jsonl` — append-only, one line per training or evaluation run (schema in `experiments/README.md`). Every line pins the `robot-sim` commit.
- `experiments/heldout_seeds.json` — frozen. Never train or tune on reserved-range seeds.
- `media/manifest.csv` — every media file. Curated clips in `media/clips/` (Git LFS), raw footage in `../bimanual-fold-raw/`.
- `docs/paper/`, `docs/video/` — fill sections and shot lists as each phase finishes.

## Layout

`hardware/` (gripper, camera platform, BOMs) · `models/` (rig URDF/MJCF, servo profiles, task package) · `training/` (expert, data, training, evaluation) · `real/` (camera service, calibration, trial runner) · `docs/` · `figures/` (scripts that regenerate every figure from raw logs) · `experiments/` · `media/`.

## Working agreement

- One branch and one PR into `main` per work item; a fresh reviewer subagent reads the PR before merge.
- Commit no secrets, keys, pairing codes or personal data. Commits use the GitHub noreply address.
- No invented numbers: cite fetched pages or measurements; label priors as priors; mark unknowns UNVERIFIED.
- Test before fix. Never weaken a gate, held-out seed set, randomization range, the depth pipeline or the success metric once set.
- Never command real hardware outside a hardware session Connor has started.
