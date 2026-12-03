# 024 — Simulo planning request and N-robot lockstep hooks

- **Date:** 2026-12-02 (robot-sim PR #53, merged 2026-12-03 00:39 UTC); recorded 2026-12-03
- **Phase:** A (spec 5, Gate A bullet 3: "An e2e test shows both arms tracking scripted trajectories in Simulo, and the collision check rejects a planned arm–arm collision")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #53](https://github.com/Gaelium/robot-sim/pull/53) (`bf/plan-and-e2e`), merge `96c3535b7760b6a3985ebdc0df6942aaccb39db2`, head `e87163b` (commits `ec2d76b`, `9996730`, `0035700`, `9aa4a52`, `55ebd32`, `e87163b`). Registered at the pin `4d71bb4`: `20261203-011017-A-e2e-bimanual-plan` (the Gate A e2e, with video).

## Context

The kinematics twin ([decision 023](023-typescript-kinematics-twin.md)) can check a configuration, but nothing in Simulo planned a motion, checked it and ran it. Gate A needs the check to reject a planned arm–arm collision in the app, and Phases D and E need the same request for the step executor.

## Options and choices

1. **Which path is checked.** robot-sim's `TrajectoryRunner` moves every value of a command toward its key pose at one speed, so a joint with less to travel arrives first and the commanded path is piecewise linear in joint space, not the straight segment between key poses.
   - (a) Check one straight segment per goal: not what runs.
   - (b) A new interpolating runner: changes the path the single-robot fold and shirt demos use.
   - (c) The runner's own piecewise-linear path in closed form (`commandPolyline`), merged across robots on one time axis, with every moving robot started in the same tick. **Chosen**: `TrajectoryRunner` and `trajectory-run` are untouched, and every command written lay on the checked path to 6.7e-15.
2. **Where plans live.** In the worker, tied to the composed scene they were planned on (a load or recompile drops them), at most 32. `run-plan` re-checks the start: every qpos value and held command within 1e-3 of planning (about 0.5 mm of margin left in the worst case worked through in the PR), no controller deployed, no held robot busy or moving faster than 0.05 rad/s (measured settled jitter 0.0275 rad/s). Each refusal is a value with a code (`world-changed`, `robot-busy`, `held-not-at-rest`, …).
3. **Robots that do not move** are one fixed obstacle at their live joints. Goals are checked against them and the table; the merged path covers moving robots against each other.
4. **Rejections are values** naming the pair, the signed distance, the margin and where (start, path sample and time, end, or a grasp goal whose every IK solution collides).
5. **Caps.** At most 20,000 path samples per plan (about 46× the Gate A plan), counted before sampling.
6. **Types and hooks.** Plan types copied verbatim into both package copies of `simulation.ts` (additive; the bridge's public types grow, no wire message changes); worker messages stay app-only. Additive robot-addressed lockstep hooks (`loadScene`, `robotState`, `planTrajectory`, `runPlan`, `captureFrame`, …); `createLockstepHooks(client, store)` builds exactly the old hooks. Because the bridge package re-exports `types/simulation`, the plan types become public bridge API, later copied to the public bridge repo: additive, no bridge message changes, flagged for Connor in PR #53 and not yet answered.
7. **The e2e goes through the app** (new project, the store's scene load), with two stock AM-ARM200s at the parity fixture's bases (0.58 m apart) and an upright park as each profile's home, set in memory: at the stock home the two arms' jaws overlap (−15.6 mm).

## Evidence

- WASM gate `plan.mujoco.test.ts` (19 tests) and the e2e at PR #53's head, re-measured at the pin in run `20261203-011017-A-e2e-bimanual-plan`:

| | WASM gate (Node, PR #53) | e2e at the pin (`20261203-011017-A-e2e-bimanual-plan`) |
| --- | --- | --- |
| Both arms at once: duration / samples / plan min arm–arm | 4.443 s / 435 / 63.3 mm | 4.438 s / 452 / 63.3 mm |
| Both arms: max lag behind the command / final error | 0.212 / 0.0182 rad | 0.206 / 0.0182 rad |
| Grasp into the held arm | rejected, −58.5 mm | rejected, −58.6 mm (all 25 IK solutions collide) |
| Path through the held arm | rejected at t = 0.869 s, 7.5 mm (10 mm margin) | rejected at t = 0.869 s, 7.3 mm |
| Near miss | accepted, plan min 17.4 mm | accepted, plan min 17.2 mm |

- The stock arm's own collision boxes touch in every pose (12 contacts with both arms parked); the wrist roll lags most. The planner does not check self-collision (decision 006).
- robot-sim `pnpm test:run` at `e87163b`: 154 files, 1936 passed, 6 expected-fail, 0 skipped; e2e (chromium) 15 passed. No existing test changed.

## Decision

Simulo plans multi-robot trajectories with the kinematics twin and checks exactly the path its trajectory runners will command, merged across robots and started in one tick; `run-plan` refuses any run the check did not cover. This is a general capability: every rig-specific value is data.

## What would reverse it

- An executor that needs to plan while the simulation runs (all plans so far start from paused states).
- Starts already inside the 10 mm margin (the two-arm hem fold can end closer): the executor may need an escape rule.
- Self-collision or cloth contact making the 0.05 rad/s rest test or the 1e-3 start tolerance too tight.
- Connor preferring the plan types out of the public bridge package's exports.
