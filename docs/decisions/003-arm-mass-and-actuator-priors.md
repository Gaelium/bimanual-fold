# 003 — Arm mass and actuator priors for the rig models

- **Date:** 2026-12-01
- **Phase:** A
- **Status:** Accepted (priors; the hardware-phase refit replaces them)
- **Made in Connor's place:** yes
- **Commits / runs:** PR `models/arms`; runs `20261201-185608-A-arm-actuator-priors` (actuator study; supersedes `20261201-184055-A-arm-actuator-priors`, same numbers, see below) and `20261201-184009-A-joint-limit-sweep` (planning limits used by the study)

## Context

The rig copies of the AM-ARM200 (`models/am-arm200-{left,right}/`, decision 002) carry two problems from robot-sim's bundled model. The bundled files stay untouched because they feed frozen robot-sim tests.

1. **A phantom mass.** The `left_camera` link has 1.27133656756438 kg with its centre of mass about 0.21 m outside a 36 × 37 × 19 mm camera mesh. MuJoCo fuses it into `left_Fixed_Jaw`, which then weighs 1.346 kg and dominates the wrist and shoulder loads.
2. **Force ranges far above the servos.** The bundled profile gives ±30 N·m (pan), ±40 N·m (lift, elbow) and ±20 N·m (wrist and gripper). That is 3.2–4.3× the STS3095 stall prior and 6.8× the STS3215 datasheet stall, and 5.4–11.3× what the servos can give under the bridge's torque cap.

Gates C and S3 bound servo torque at 60% of stall (spec sections 1 and 7), and the bridge caps the real servos at 0.6 of full scale (spec section 3). So the sim's masses and actuator limits have to be physical enough that "the arm can hold this pose" in sim means the same on the real arm. Spec section 2 keeps the arms stock, so no link changes.

## Options

- **Camera link:** (a) keep the exported 1.271 kg; (b) remove the link; (c) keep the link and give it a cited prior for a small USB camera (chosen).
- **Other link masses:** (a) keep the CAD values as labelled priors (chosen); (b) re-estimate them from print settings and servo masses. Option (b) needs a per-part breakdown and infill model that the upstream files do not give, and would still be a guess until the parts are weighed.
- **Force ranges:** (a) keep the bundled 20–40 N·m; (b) datasheet stall; (c) datasheet stall × the bridge cap 0.6 (chosen), which is the torque the real servo can deliver at the default cap.
- **Gains:** (a) keep the bundled kp, damping ratio, armature and friction (chosen); (b) retune them now. There is no measurement to tune against before the hardware-phase servo fit (spec E3).

## Evidence

**The exported camera inertial is the whole arm's mass properties.**
- The camera link's mass (1.27133657 kg) equals the sum of the other eight link masses (1.27133576 kg) to within 0.8 mg.
- Its centre of mass, expressed in the base frame at q = 0, is (−1.814, −37.218, 125.962) mm. The whole assembly's centre of mass is (−1.818, −37.213, 125.964) mm, within 0.006 mm.
- Its inertia tensor matches the assembly's inertia about that point to within 3% on the diagonal.
- So the SolidWorks-to-URDF exporter wrote the assembly's mass properties into the camera link. This was computed from the URDF with a script during this work (see `tests/test_arm_models.py::test_phantom_camera_mass_equals_the_rest_of_the_arm`). Upstream has the same artifact (1271.3 g; the Pro URDF has 1150.6 g).

**The real part is an optional small camera.**
- Upstream's BOM lists "USB camera | 720p, 36×36 mm form factor" under Optional (`am-arm200/bom.md` line 44 at `5b03af1`).
- The follower assembly photos 23–26 show a camera mount, and the printed `OB_F_Camera` part is in the follower set.
- The URDF camera mesh is 36.0 × 37.0 × 19.1 mm, 18.9 cm³.
- Prior: a 38 × 38 mm 720p USB board camera is listed at "Weight – ~30g" ([Little Bird Electronics](https://littlebirdelectronics.com.au/products/megapixel-720p-usb-wide-angle-camera-for-raspberry-pi-and-nvidia-jetson-nano), fetched 2026-12-01). The camera's cable is not modelled.
- Whether Connor's built arm carries the camera is UNVERIFIED.

**The rest of the CAD masses are rough.**
- They are mesh volume × 1.0 g/cm³, the SolidWorks no-material default. For the single-shell meshes (`Wrist_Pitch_Roll`, `Moving_Jaw`) the mesh integration reproduces both the mass and the inertia within 0.5% (`tests/test_arm_models.py`).
- For `Fixed_Jaw` and `wrist_yaw`, the exported inertia differs from the mesh-integrated one by up to a factor of 2, so those inertias are not reliable either.
- Real parts are printed at 4–6 walls and 15–20% infill (upstream `am-arm200/3d-print.md`), so they are lighter than solid parts of the same plastic. Their real density is UNVERIFIED.
- The servos are denser than 1 g/cm³: 194.5 g in a 30 × 65 × 48 mm STS3095 envelope is 2.1 g/cm³, and 55 g in a 45.2 × 24.7 × 35 mm STS3215 envelope is 1.4 g/cm³ (`models/servos.json`). Whether the CAD links include the servo bodies is UNVERIFIED.
- Net: the moving mass of 0.981 kg (compiled rig model, base excluded) is a prior to replace by weighing in the hardware phase.

**Servo torques** (`models/servos.json`, every number cited):
- STS3215 12 V 1:345 (Feetech ST-3215-C047 datasheet; DFRobot product 2962): stall 30 kgf·cm = 2.942 N·m, rated 10 kgf·cm, 0.222 s/60°, 55 g.
- STS3095: 95 kgf·cm = 9.316 N·m stall and 22.5 kgf·cm rated, from Feetech's 7.4 V (C001) datasheet. Upstream's 12 V BOM entry links a "STS3095-12V-95KG" listing. The 12 V values are UNVERIFIED.
- The STS3095 gear ratio is 1/399 in upstream's README and the C001 datasheet, and 1/345 in upstream's BOM. Both are recorded and neither is used: the profile's tick scale is per output radian.
- The bridge's default torque cap is 0.6 (robot-sim `packages/robot-sim-bridge/bridge/drivers/base.py:96`). It is written to the Feetech torque-limit register, "0-1000 = 0-100% of max" (`feetech.py:31`, `:150-154`).

**Study, run `20261201-185608-A-arm-actuator-priors`** (`python -m tools.actuator_study`; full numbers in `models/actuator-study.json`). Three native MuJoCo 3.7.0 models use Simulo's actuator recipe; the recipe reproduces the kv values of robot-sim's compiled `reach-v1` fixture to 1e-5 (`tests/test_actuator_study.py`). Joint vectors are drawn uniformly inside the planning limits (`models/joint-limits.json`), seed 0, with no collision filter.

| Worst gravity torque / datasheet stall (20,000 poses) | lift | elbow | wrist_flex | wrist_yaw | wrist_roll |
| --- | --- | --- | --- | --- | --- |
| bundled (1.271 kg phantom) | **0.815** | 0.547 | **0.698** | **0.682** | 0.535 |
| rig (30 g camera prior) | 0.202 | 0.105 | 0.077 | 0.052 | 0.010 |

- The bundled arm would need more than the 0.6 cap on lift, wrist_flex and wrist_yaw to hold some poses, and its wrist would break C5's 60%-of-stall bound there. The rig arm needs at most 20% of stall anywhere inside the limits.
- Tracking: 50 random minimum-jerk moves at ≤ 2.0 rad/s peak (the profile's default mirror slew cap), then a 1 s hold.
  - The rig model's peak actuator forces are 2.00 N·m (lift) and 0.92 N·m (wrist_flex), below the 5.59 and 1.765 N·m caps. No joint saturated during any move or hold.
  - Tracking is identical with the capped and the bundled force ranges (the `rig` and `rig_mass` rows match).
  - Worst hold error is 0.0145 rad (lift) for the rig model, against 0.0536 rad for the bundled model. Every joint's worst tracking and hold error is no larger than the bundled model's.
  - The first run (`20261201-184055-A-arm-actuator-priors`) had the same numbers. Its "tracks" flag used an absolute 0.01 rad hold bar, which has no source and which the bundled model misses by more than five times. `20261201-185608-A-arm-actuator-priors` judges against the bundled model instead and supersedes it.

## Decision

1. **Camera link:** kept, with mass 0.030 kg (prior) at the camera mesh's centroid and a uniform-density inertia over the mesh. Each URDF carries a comment citing the source. If the built arm has no camera, removing 30 g at the wrist is a small change that the hardware phase can make.
2. **Other link masses and inertias:** kept exactly as exported, labelled as CAD priors (volume × 1 g/cm³). The hardware phase replaces them by weighing.
3. **Force ranges** (rig profiles, both arms): ±(stall × 0.6). That is **±5.59 N·m** for the STS3095 joints (pan, lift, elbow) and **±1.765 N·m** for the STS3215 joints (wrist_flex, wrist_yaw, wrist_roll, gripper). `tools/build_arm_models.py` computes them from `models/servos.json`.
4. **Gains unchanged:**
   - kp stays at the bundled values: 100, 120, 120, 90, 80, 80, 80.
   - Damping ratio stays 1, so MuJoCo re-derives kv from the lighter arm. For example, lift kv goes from 8.30 to 7.29; all values are in `models/actuator-study.json`.
   - Armature 0.1 and friction loss 0.1 stay. They are bundled tuning, not physical values.
   - The study shows the arms track at least as well as today's single-arm model. The hardware-phase servo fit (spec E3: gain, speed cap, deadband) sets them for real.
5. **For Gates C and S3:** with the force range at the cap, a sim actuator can never exceed 60% of stall. So a sample at the clamp, |actuator force| ≥ 0.999 × range, must count as a violation of "servo torque ≤ 60% of stall", because the demanded torque was at least the cap. Measure load as |actuator force| / datasheet stall (2.942 or 9.316 N·m).

## What would reverse it

- Weighing the built arm's links or camera, or finding no camera on it, in the hardware phase.
- A 12 V STS3095 datasheet with a different stall torque. That changes the 5.59 N·m range.
- The E3 servo-response fit showing different stiffness, damping or saturation behaviour.
- A Phase C gripper that changes the wrist mass. Its CAD gives the new inertia.
- Connor lowering the bridge cap below 0.6. The force ranges then scale with it.
