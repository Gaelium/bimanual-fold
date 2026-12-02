# 018 — Renderer and inspector per robot; the two-arm app e2e runs on GPU WebGL

- **Date:** 2026-12-02 (robot-sim PR #49); recorded 2026-12-02
- **Phase:** A (spec 5.2: "renderer, inspector … address robots by id")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #49](https://github.com/Gaelium/robot-sim/pull/49), merge `5d13e11eab6663218c45fb180a4b4ed400ab4a40` (`89addd7`; `47dbf1b` moved the e2e to the GPU). Tests: `src/rendering/sceneRobotVisuals.test.ts`, `SceneManager.multiRobot.test.ts`, `src/hooks/useInspectedRobot.test.ts`, the `*.multiRobot.test.tsx` panel tests, `e2e/two-arm-app.spec.ts`. Stills: `media/clips/simulo-two-arm-viewport.png`, `media/clips/simulo-two-arm-left-policy-reach.png`. No registry run.

## Context

After PRs #46 and #48 the worker simulated both arms, but the viewport drew only the first robot and the inspector showed only the first robot. Spec section 10 also wants Simulo screen captures of the first two-arm motion.

## Options and choices

1. **Meshes.** Each robot in a scene gets its own mesh set, built from **its own XML and its own mesh files**, keyed by its body ids in the composed model, and limited to the bodies inside its `slice.bodyRange`. Simulo looks meshes up by file basename ([decision 002](002-right-arm-model.md), Evidence), so a shared lookup could resolve one robot's `Base.STL` to another robot's file. Each robot registers and, on rebuild or removal, releases only its own bodies. The single-robot renderer is unchanged, moved under a dispatcher.
2. **Cameras and lidar.** In a scene, camera markers, the camera gizmo, point clouds and the telemetry camera list come from the composed model's descriptor. The lidar view matches `<robotId>/lidar_NNN`; with one robot the test is still exactly `startsWith('lidar_')`.
3. **Which robot the inspector shows.** (a) Reuse the existing robot selection. (b) A new `uiStore.inspectedRobotId`. Chosen: (b). Setting the robot selection switches the Scene panel and arms the Delete key, which removes the whole scene ([decision 012](012-robot-addressing-in-worker.md)). A stale id falls back to the first robot.
4. **Hardware panel.** The real-robot store holds the first robot's profile ([decision 014](014-multi-robot-project-persistence.md)), so the first robot keeps the profile editor and calibration buttons. Another robot shows its stored profile read-only until Phase E2.
5. **e2e rendering.** Headless Chromium's software WebGL drew two AM-ARM200s (about 1.7 M triangles, drawn twice per frame for shadows) at about 1.5 s per frame, so every Playwright action took 1.5–3 s and the spec timed out in the full run. The spec now asks for the GPU (ANGLE on Metal, as the cloth-gpu project does) and takes 5.3 s. Without a GPU it falls back to software WebGL: about 2.2 min when run alone, inside its 240 s timeout. That fallback was not re-run after the change.

## Evidence

- e2e (`two-arm-app`, real worker, GPU WebGL): the viewport registers 8 bodies per arm from each arm's own meshes, and the root bodies render at (0, ±0.35, 0), measured 0.0000 / ±0.3500. The selector switches the Robots and Telemetry panels, and Telemetry shows per-actuator forces.
- With one robot there is no selector and every changed panel renders today's UI; a one-robot test in each panel file pins it.
- Not checked: a desktop browser by hand; dragging the pose gizmo on the second robot (the store path is unit-tested); MJCF robots rendered in a scene (the body-range filter is unit-tested).

## Decision

In a scene, each robot is rendered from its own model and meshes, filtered to its own bodies, and the inspector follows a separate "inspected robot" id rather than the selection. The two-arm app e2e requests GPU WebGL. One robot renders exactly as before.

## What would reverse it

- An e2e environment without a GPU that needs this spec to run fast. Then the scene would need lighter meshes or the spec a smaller viewport.
- An MJCF robot that renders wrong in a scene. This path has not been e2e-tested.
