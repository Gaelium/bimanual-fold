# 002 — Right arm model: a renamed copy of the left arm, placed by base pose

- **Date:** 2026-12-01
- **Phase:** A
- **Status:** Accepted
- **Made in Connor's place:** yes. Spec 5.1 says "otherwise mirror the left URDF"; the evidence below shows the second arm is an identical build, so the model is a renamed copy, not a mirror.
- **Commits / runs:** PR `models/arms`; check output [`models/am-arm200-right/joint-check.txt`](../../models/am-arm200-right/joint-check.txt)

## Context

Spec 5.1: "Use a right-arm AM-ARM200 model from the upstream AM-ARM repo if one exists; otherwise mirror the left URDF. Names become `right_*`, and mirrored meshes, axes and signs are checked joint by joint." Spec section 2 keeps the arms stock: links, servos, wiring, boards and bases do not change, and Connor builds the second arm from the same upstream kit in the hardware phase. The spec does not say whether that kit is mirrored. So the model has to match what can be built.

## Options

1. **Mirror (chiral) model.** Reflect the meshes (new STLs with flipped winding), joint origins and axes (axes are pseudo-vectors), and inertia products, then re-derive the profile signs. This describes a left-right mirrored arm, which the upstream parts cannot build: there is one follower part set and the meshes are chiral. The sim's right arm would then differ from the real one by about 1 cm at the tool (see Evidence).
2. **Renamed identical copy, placed by base pose (chosen).** Copy the left URDF, rename every `left_` link, joint and mesh to `right_`, copy the STL bytes to `right_*.STL`, and copy the profile with the new names. Place the arm with a base pose (rotation and translation). This is what the upstream author does for their own two-arm robot.
3. **One model file loaded twice with runtime prefixes.** This has no `right_` files, but it depends on a composer that does not exist yet. Simulo also looks meshes up by basename, so two arms with the same `left_*.STL` basenames would collide. The spec also asks for `right_*` names and a right-arm profile in this repo.

## Evidence

- **Upstream has no right arm.** The `liyiteng/AM-ARM` tree at `5b03af1ef6c80595bd988e0137cf8e7c35811eb6` (pushed 2026-06-18; GitHub tree API, fetched 2026-12-01) has two URDFs, `am-arm200/urdf/urdf/am-arm200.urdf` and `am-arm200-pro/urdf/urdf/am-arm200pro.urdf`. Both are `left_*` only. There is one follower print set, `am-arm200/stl/follower/` (14 parts), with no left or right variants, and the assembly photos cover one follower arm (`am-arm200/media/assembly/follower/01-30`).
- **The bundled meshes are upstream's.** All nine `left_*.STL` in robot-sim `public/models/am-arm200/assets/` at `00447662` have the same git blob SHA as upstream's `am-arm200/urdf/am-arm200-meshes/`. The URDF differs from upstream only in the explicit jaw collision boxes and comments.
- **The author's own two-arm asset is a renamed copy.** `liyiteng/lerobot_alohamini` at `d78dd5c0ee563566266d118538f77ba5bbe5c7c9` (2026-11-19), `alohamini_sim/video2sim/assets/am2pro_parallel/meshes/`: every `right_*.STL` is a Git LFS pointer identical to its `left_*.STL` (same git blob SHA for all nine pairs; for example `left_Base.STL` and `right_Base.STL` both have oid `sha256:e434f4998e44…` and `left_/right_Fixed_Jaw.STL` both have `sha256:de4af3b62e96…`). This covers the AM-ARM200 Pro only, and the scene is a binary USD. Whether that USD places the right arm with a rotation or a negative scale is UNVERIFIED (the crate file was not parsed).
- **Simulo needs distinct basenames and real (not negatively scaled) meshes.** The worker keeps one mesh-bounds map per load, keyed by file name (`src/physics/SimWorker.worker.ts:176, 676, 751` at `00447662`). `preprocessURDF` looks bounds up by basename (`packages/mujoco-web-loader/src/physics/episodePipeline.ts:247-252`) and would turn a negative `<mesh scale>` into negative box sizes (`:260-263`). The renderer looks STLs up by basename (`src/rendering/URDFVisualLoader.ts:257-265, 327-329`) and ignores `scale`. Copying the bytes costs nothing in git, which stores identical content as one blob.
- **Joint-by-joint check** (`python -m tools.check_arm_pair --write`, output committed as `models/am-arm200-right/joint-check.txt`, re-checked by `tests/test_arm_models.py`): the nine STL pairs are byte-identical; every URDF joint's type, parent, child, origin, axis and limits is identical after the prefix swap, and so is every link's inertial and geometry; the native MuJoCo 3.7.0 compile has identical joint axes and anchors, body frames, masses, inertias and geoms (max difference 0); FK of every body at 1,000 random joint vectors is identical; and the two profiles are identical apart from names.
- **What a mirror would have differed by.** For the arm's own sagittal plane (base-frame x = 0), the joint-sign map that mirrors a motion is S = (pan −1, lift +1, elbow +1, wrist_flex +1, wrist_yaw −1, wrist_roll −1, gripper −1), from the joint axes at q = 0. Even with S, the tool point lands 9.76 mm (median) and 13.62 mm (max) away from the reflected tool point over 1,000 samples (`joint-check.txt`, section 6). Joint anchors sit up to 3.8 mm off that plane, the tool point is 3 mm off-axis, and the meshes are chiral. A mirrored model would therefore be a different robot from the one Connor can build.
- **Signs.** The left arm's servo signs (lift and elbow −1, the rest +1) were set on the built arm (robot-sim `packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md:20-23`). An identical build should have the same signs. For the second arm they are a prior until its calibration in the hardware phase.

## Decision

The right arm is `models/am-arm200-right/am-arm200-right.urdf`, generated by `tools/build_arm_models.py` from the same robot-sim source as the left. Every `left_` link, joint and mesh name is renamed `right_`, including `right_wrist_yaw_joint` and `right_camera_joint8`. The STL bytes are copied to `right_*.STL`. Its profile `models/profiles/am-arm200-right.profile.json` uses servo IDs 1–7 on the right arm's own bus, with the same models, signs and tick scale as the left, and placeholder zero offsets (2048, `calibrated: false`). The arm is placed by a base pose chosen in the placement study (spec 5.4). It is never reflected. Code that wants mirror-symmetric motions applies S and corrects the roughly 1 cm residual with IK, because the two arms are not exact mirror images.

## What would reverse it

- Connor builds the second arm from mirrored parts, or upstream publishes a right-hand AM-ARM200 model. Either would mean mirroring the model and re-running the joint check with reflected expectations.
- The hardware-phase calibration finds a joint on the second arm that turns the other way. That changes only that profile sign, not the model.
