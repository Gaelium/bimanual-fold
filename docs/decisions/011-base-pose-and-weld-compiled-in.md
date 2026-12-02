# 011 — Base poses and fixed-base welds compiled into the scene, welds anchored at the base

- **Date:** 2026-12-01 (robot-sim PR #46, including its review fixes); recorded 2026-12-02
- **Phase:** A (spec 5.2; consequences for 5.3 and 5.4)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`. The contact settings for yawed rig bases are **left open** for the rig item (see the last section).
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #46](https://github.com/Gaelium/robot-sim/pull/46), merge `5072e12640da06cf0b497885c2b25a37446d0974` (review-fix commits `4135288`, `d65a1f6`, `c0950b4`). Gates in `src/physics/multiRobotPipeline.mujoco.test.ts`. No registry run.

## Context

Each arm in the rig sits at its own base pose (spec 5.4), usually fixed to the table. Gate A needs a two-arm motion to replay identically after save, reload, export and native replay. So the pose and the fixed-base state must survive `mj_resetData` and a native load, and an arm's dynamics must not depend on where it stands.

## Options

1. **Load each robot at the origin and set its base pose at runtime**, as the single-robot path does: write qpos, and set the fixed-base weld's relative pose with `MuJoCoEngine.setWeldRelpose`.
2. **Compile the pose into the scene XML.** The robot's `<frame pos quat>` becomes its qpos0. The fixed-base weld moves from the robot file into the scene file, with an `active` flag and an `anchor`. MuJoCo's compiler derives the weld's relative pose.

## Evidence

- **Option 1 is wrong off the origin today (pre-existing, single path, left unchanged).** `setWeldRelpose` writes the requested pose, but MuJoCo's weld relpose is the inverse (body2, the world, relative to body1). Measured: a single AM-ARM loaded with `applyFixedBase(true, [0.3, 0, 0])` ends at x = −0.3000 after 2,000 steps. The single path's weld is also anchored at the world origin. Both are harmless at the origin, where every current test and example sits. They are listed for Connor in [`docs/robot-sim-baseline.md`](../robot-sim-baseline.md).
- **With option 2, `mj_resetData` and a native runner reproduce the pose**, and nothing is written to qpos at runtime. The dump of a yawed base reads, for example, `anchor="0.1 0.35 0" relpose="0 0 0 0.707107 0 0 -0.707107"`.
- **The anchor matters.** The first version left the anchor at the world origin, so an arm placed off the origin was held through a lever arm as long as its distance from the origin. A reviewer found it. With both arms at (0, ±0.35, 0), compared over 600 ticks with each arm loaded alone at the origin:
  - without the anchor: max |Δqpos| **3.914e-3 rad** (the new gate fails);
  - with `anchor` = base position: **3.331e-16 rad** (scripted trajectories) and **1.554e-15 rad** (direct control); |Δqvel| 1.077e-14 and 7.216e-14. The envelope is 1e-12 / 1e-10.
  - native replay of the composed dump improved from 9.999e-7 to 3.098e-8 rad (one scratch measurement, not a gate).
- **The first explanation was wrong.** Before the review, PR #46 put the off-origin difference down to chaotic ground-contact switching. The measured cause was the anchor: the effect is systematic, present from the first tick and linear in the offset.
- **Cost.** A pose, fixed-base or environment change recompiles the scene: about 20–90 ms per composition for two AM-ARMs under Node. Not measured in a browser.

### Yawed bases and MuJoCo's contact model

Turning an arm about the vertical axis should not change its motion relative to its base. Measured over 600 ticks, an arm yawed against the same arm unyawed:

- **With contacts disabled**, the difference is at most 2.2e-16 rad at every yaw, with or without ground. All of it comes from contacts.
- **Pyramidal friction cone** (MuJoCo's default): the pyramid's facets follow each contact's tangent frame, which MuJoCo builds from the contact normal in world coordinates. Turning an arm therefore turns the pyramid relative to the arm's own self-contacts (the AM-ARM is in self-contact during the scripted motion). Without ground, a yaw of 1e-9, 1e-6, 1e-3 and 0.6 rad gives 2.0e-12, 2.0e-9, 2.0e-6 and 1.7e-3 rad. A half turn stays at round-off. With an **elliptic cone** every yaw tried stays at or below 5.3e-15.
- **The base box rests exactly on the ground** (contact distance −6.9e-18 m), so whether a step generates the base's four ground contacts depends on round-off, which the yaw changes. Raising the base 1 mm with an elliptic cone gives 4.2e-15. Translations do not trigger this, because they leave z exact.
- **Gated:** the yawed rig (left 0.6 rad, right −90°) with an elliptic cone and no ground, against the origin run: hinge 5.329e-15, base 1.776e-15, qvel 7.684e-14. **Printed, not gated:** default cone on the ground, 1.515e-3 rad.

## Decision

Base poses and fixed-base state are compiled into the scene XML (option 2): the base pose is the robot's qpos0, and each fixed-base weld lives in the scene file with its `active` flag and `anchor` at the robot's base position. With that, an arm placed anywhere moves like the arm alone at the origin, to round-off. The single path's runtime weld behaviour is left as is, because changing it would change single-robot behaviour; the scene path does not use it.

## Open for the rig item (not decided here)

Under MuJoCo's default contact settings, two placements that differ only in yaw do not reproduce each other exactly (1.5e-3 rad at a 0.6 rad yaw). Native replay of the same model is not affected, because both sides use the same contact model. The provisional placement in [PR #5](https://github.com/Gaelium/bimanual-fold/pull/5) yaws both bases. The rig item (spec 5.3) should choose, with a decision record:
- the friction cone (`cone="elliptic"` is isotropic about the contact normal; whether it changes cloth or grasp behaviour is UNVERIFIED);
- whether the base collision box sits exactly on the table or slightly above it.

## What would reverse it

- Pose edits in the browser feeling slow, because every change recompiles the scene (browser latency was not measured).
- A MuJoCo change to how welds store their anchor and relative pose.
