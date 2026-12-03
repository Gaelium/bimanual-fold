# 023 — TypeScript kinematics twin and its parity gate

- **Date:** 2026-12-02 (robot-sim PR #52, merged 2026-12-02 17:18 UTC; this repo's PR #8, merged 2026-12-02); recorded 2026-12-03
- **Phase:** A (spec 5.6: "It must run headless and in Simulo: one implementation, or two with a parity test")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #52](https://github.com/Gaelium/robot-sim/pull/52) (`bf/kinematics`), merge `c73d807a42d2b1daba9b6ecedb6cd42979ba0c13`, head `95f9974` (commits `df23f4a`, `9ea99f1`, `95f9974`); this repo's [PR #8](https://github.com/Gaelium/bimanual-fold/pull/8) (merge `1ca914c`), the fixture's generator and lock; run `20261202-083250-A-kinematics-parity-fixture` (tag at `ef6f6dd`, robot-sim `6b328d6`).

## Context

[Decision 006](006-ik-and-collision-algorithm.md) specifies per-arm IK (DLS, Halton restarts, planning limits), grasp frames and exact arm–arm / arm–table checks, implemented in Python (`training/kinematics`). Simulo runs TypeScript in a browser worker and cannot call Python. Gate A's e2e ([decision 024](024-simulo-planning-and-hooks.md)) needs the check inside Simulo.

## Options

1. **One Python implementation.** Simulo cannot run it.
2. **One TypeScript implementation, called from Python through Node.** A process boundary on every solve of the training loop.
3. **Pure-TypeScript forward kinematics from the URDF chain.** Not the engine the simulation steps; parity would rest on two kinematics codes.
4. **A TypeScript twin calling MuJoCo WASM's own `mj_kinematics`, `mj_comPos` and `mj_jac` on a scratch `MjData`, held to the Python reference by a frozen parity gate.** **Chosen.**

Sub-choices: box–box distance in closed form (vertex–box and edge–edge; the minimum is unique, so it must equal the reference's BVLS) instead of a BVLS port; the parity model is one MJCF text stored in the fixture and compiled by both sides; every call starts from a reference configuration and sets every arm, so no result depends on an earlier call and the live simulation is never touched; everything rig-specific (joints, tool body and point, limits, grasp axes, colliders, margins, table height) is data.

## Evidence

From the parity gate (`src/physics/kinematics/kinematicsParity.mujoco.test.ts`) against the fixture of run `20261202-083250-A-kinematics-parity-fixture` (two stock AM-ARM200s at yawed bases; 240 IK targets, 140 two-arm configurations, 6 trajectories; native MuJoCo 3.7.0 against `@mujoco/mujoco` 3.6.1, which reports 3.7.0):

| Compared | Measured | Frozen at |
| --- | --- | --- |
| IK verdicts | 240/240 identical | exact |
| Each start's stop reason and iteration count | 7,680/7,680 identical | exact |
| Each solve's iteration totals | 240/240 identical | exact |
| Converged joint values | 2.655e-13 rad | 1e-11 rad |
| Distances (5,750 pairs and the table) | 3.140e-16 m | 1e-12 m |
| Collision verdicts and trajectories | 140/140 and 6/6 identical | exact |
| Simulo's composed rig against the fixture's rig | 2.454e-7 m (tool point), 5.556e-7 rad, 3.154e-7 m (8,830 distances geom by geom) | 1e-5 |

- **Geom ids and body names do not transfer.** Simulo's composer folds the URDF's fixed `camera` link into `<side>_Fixed_Jaw` and has a floor where the fixture has a table box, so geoms are ordered differently (24 mapped one to one, 6 renumbered). Anything handed from Python to Simulo (for example a scoop fingertip) must be mapped by body (or nearest ancestor present), type and size. Joint names and the tool body transfer.
- A 1e-6 relative change to the damping, or 1e-10 to distances, fails the gate (hand check in the PR, reverted).
- robot-sim `pnpm test:run` at `95f9974`: 147 files, 1878 passed, 6 expected-fail, 0 skipped (+8 files, +50 tests on `6b328d6`). No existing file changed: no loader, protocol or `simulation.ts` change.

## Decision

Simulo gets a TypeScript twin of decision 006 on MuJoCo WASM's own kinematics, as a general capability in `src/physics/kinematics/`, held to this repo's Python reference by a frozen parity gate on a fixture this repo generates and pins by hash. Python stays the reference for headless work; the twin serves Simulo's planner ([decision 024](024-simulo-planning-and-hooks.md)).

## What would reverse it

- A parity failure on another model or a new MuJoCo build (whether npm 3.6.1 and native 3.7.0 come from one source is UNVERIFIED).
- Non-box colliders (Phase C's jaws, if meshes): their table distances have unit tests only and no parity.
- Self-collision within one arm, which neither side checks (decision 006).
