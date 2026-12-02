# 003 — Arm mass and actuator priors for the rig models

- **Date:** 2026-12-01
- **Phase:** A
- **Status:** Accepted (priors; the hardware-phase refit replaces them)
- **Made in Connor's place:** yes
- **Commits / runs:** PR `models/arms`; runs:
  - `20261201-193403-A-arm-actuator-priors`, the actuator study. It supersedes `20261201-193243-A-arm-actuator-priors`, which supersedes `20261201-185608-…`, which supersedes `20261201-184055-…`; see below.
  - `20261201-193201-A-joint-limit-sweep`, the planning limits the study uses. It supersedes `20261201-184009-A-joint-limit-sweep`.

## Context

The rig copies of the AM-ARM200 (`models/am-arm200-{left,right}/`, decision 002) carry three problems from robot-sim's bundled model. The bundled files stay untouched because they feed frozen robot-sim tests.

1. **A phantom mass.** The `left_camera` link has 1.27133656756438 kg with its centre of mass about 0.21 m outside a 36 × 37 × 19 mm camera mesh. MuJoCo fuses it into `left_Fixed_Jaw`, which then weighs 1.346 kg and dominates the wrist and shoulder loads.
2. **Servos at plastic density.** The CAD link masses count each servo as its case shells at 1 g/cm³, 15–16% of its datasheet mass.
3. **Force ranges far above the servos.** The bundled profile gives ±30 N·m (pan), ±40 N·m (lift, elbow) and ±20 N·m (wrist and gripper). That is 3.2–4.3× the STS3095 stall prior and 6.8× the STS3215 datasheet stall, and 5.4–11.3× what the servos can give under the bridge's torque cap.

Gates C and S3 bound servo torque at 60% of stall (spec sections 1 and 7), and the bridge caps the real servos at 0.6 of full scale (spec section 3). So the sim's masses and actuator limits have to be physical enough that "the arm can hold this pose" in sim means the same on the real arm. Spec section 2 keeps the arms stock, so no link changes.

## Options

- **Camera link:** (a) keep the exported 1.271 kg; (b) remove the link; (c) keep the link and give it a cited prior for a small USB camera (chosen).
- **Servo masses:**
  - (a) keep the CAD values, document the shortfall and state the load bound with it;
  - (b) add each servo's datasheet mass minus its CAD case-shell mass to the link the CAD puts it in, spread over the case shells (chosen);
  - (c) as (b), and also move the gripper servo to `Fixed_Jaw`, where it rides on the arm. That needs the `wrist_yaw` and `Fixed_Jaw` meshes split, so they would no longer be the upstream files.
- **Other link masses:** (a) keep the CAD values as labelled priors (chosen); (b) re-estimate them from print settings. Option (b) needs a per-part infill model that the upstream files do not give, and would still be a guess until the parts are weighed.
- **Force ranges:** (a) keep the bundled 20–40 N·m; (b) datasheet stall; (c) datasheet stall × the bridge cap 0.6 (chosen), which is the torque the real servo can deliver at the default cap.
- **Gains:** (a) keep the bundled kp, damping ratio, armature and friction (chosen); (b) retune them now. There is no measurement to tune against before the hardware-phase servo fit (spec E3).

## Evidence

**The exported camera inertial is the whole arm's mass properties.**
- The camera link's mass (1.27133657 kg) equals the sum of the other eight link masses (1.27133576 kg) to within 0.8 mg.
- Its centre of mass, expressed in the base frame at q = 0, is (−1.814, −37.218, 125.962) mm. The whole assembly's centre of mass is (−1.818, −37.213, 125.964) mm, within 0.006 mm.
- Its inertia tensor matches the assembly's inertia about that point to within 3% on the diagonal.
- So the SolidWorks-to-URDF exporter wrote the assembly's mass properties into the camera link. `tests/test_arm_models.py` checks all three against the bundled URDF:
  - `test_phantom_camera_mass_equals_the_rest_of_the_arm` checks the mass;
  - `test_phantom_camera_com_and_inertia_equal_the_rest_of_the_arm` checks the CoM to 0.01 mm and the inertia to 3%, in a compile with `fusestatic="false"`.
- Upstream has the same artifact (1271.3 g; the Pro URDF has 1150.6 g).

**The real part is an optional small camera.**
- Upstream's BOM lists "USB camera | 720p, 36×36 mm form factor" under Optional (`am-arm200/bom.md` line 44 at `5b03af1`).
- The follower assembly photos 23–26 show a camera mount, and the printed `OB_F_Camera` part is in the follower set.
- The URDF camera mesh is 36.0 × 37.0 × 19.1 mm, 18.9 cm³.
- Prior: a 38 × 38 mm 720p USB board camera is listed at "Weight – ~30g" ([Little Bird Electronics](https://littlebirdelectronics.com.au/products/megapixel-720p-usb-wide-angle-camera-for-raspberry-pi-and-nvidia-jetson-nano), fetched 2026-12-01). The camera's cable is not modelled.
- Whether Connor's built arm carries the camera is UNVERIFIED.

**The CAD masses are mesh volume at 1 g/cm³.**
- That is the SolidWorks no-material default. For the links without servos (`Wrist_Pitch_Roll`, `Fixed_Jaw`, `Moving_Jaw`) the CAD mass equals the mesh volume at 1 g/cm³ to within 0.15 g. For the single-shell meshes the mesh integration also reproduces the inertia within 0.5% (`tests/test_arm_models.py`).
- For `Fixed_Jaw` and `wrist_yaw`, the exported inertia differs from the mesh-integrated one by up to a factor of 2, so those inertias are not reliable either.
- Real parts are printed at 4–6 walls and 15–20% infill in PLA, PETG or ABS (upstream `am-arm200/3d-print.md`). So they are lighter than solid parts of the same plastic. Their real density is UNVERIFIED.

**The meshes contain the servo cases, as light shells** (`tools/servo_shells.py`, report `models/servo-shells.txt`).
- Each servo case is one or more closed shells whose bounding box has the datasheet case footprint (`models/servos.json` `size_mm`: STS3095 30 × 65 × 48 mm, STS3215 45.2 × 24.7 × 35 mm, datasheet item 6-1):
  - each STS3095 is one 65 × 53.3 × 30 mm shell of 29.2 cm³, in `Base`, `Rotation_Pitch` and `Upper_Arm`;
  - each STS3215 is three stacked shells of 8.7 cm³ in all, one servo in `Lower_Arm` and three in `wrist_yaw`.
- That is 3 STS3095 and 4 STS3215, the BOM's counts. Each servo's shaft shell lies on the axis of the joint it drives, within 0.02 mm and 0.01°. The servo model at each joint matches `servos.json` `joint_servo_models`.
- At 1 g/cm³ the cases weigh 29.2 g (STS3095) and 8.7 g (STS3215), against 194.5 g and 55 g in the datasheets.
- The shortfall is 165.2–165.4 g per STS3095 and 46.3 g per STS3215: 515.8 g on the moving links and 165.2 g in the fixed base. The CAD's moving mass of 0.981 kg becomes 1.497 kg.
- The CAD link mass is less than its mesh volume at 1 g/cm³ in every servo link: by 18.2–18.5 g in each STS3095 link, 3.5 g in `Lower_Arm` and 40.5 g in `wrist_yaw` (`test_cad_link_mass_is_at_most_the_mesh_volume`). So the exported masses count the servos at their case-shell volume at most. The shortfall above is a lower bound, by up to about 18 g per STS3095.

**The CAD export puts the gripper servo in the wrong link.**
- The gripper servo's case is in the `wrist_yaw` link, but its shaft is the gripper axis. `wrist_yaw` is not a body of the gripper joint, so in the model the shaft leaves the gripper axis as soon as `wrist_roll` turns. On the arm the servo must ride on `Fixed_Jaw`.
- The first joint sweep saw this as overlap between the still servo and the rolling `Fixed_Jaw`; see the joint-limit section below.
- For mass, leaving it in `wrist_yaw` misplaces 55 g. Its case centroid is 6.9 mm from the roll axis, so the gravity torque on `wrist_roll` changes by less than 0.004 N·m, 0.13% of stall.

**Servo torques** (`models/servos.json`, every number cited):
- STS3215 12 V 1:345 (Feetech ST-3215-C047 datasheet; DFRobot product 2962): stall 30 kgf·cm = 2.942 N·m, rated 10 kgf·cm, 0.222 s/60°, 55 g.
- STS3095: 95 kgf·cm = 9.316 N·m stall and 22.5 kgf·cm rated, from Feetech's 7.4 V (C001) datasheet. Upstream's 12 V BOM entry links a "STS3095-12V-95KG" listing. The 12 V values are UNVERIFIED.
- The STS3095 gear ratio is 1/399 in upstream's README and the C001 datasheet, and 1/345 in upstream's BOM. Both are recorded and neither is used: the profile's tick scale is per output radian.
- The bridge's default torque cap is 0.6 (robot-sim `packages/robot-sim-bridge/bridge/drivers/base.py:96`). It is written to the Feetech torque-limit register, "0-1000 = 0-100% of max" (`feetech.py:31`, `:150-154`).

**Study, run `20261201-193403-A-arm-actuator-priors`** (`python -m tools.actuator_study`; full numbers in `models/actuator-study.json`).
- Four native MuJoCo 3.7.0 models use Simulo's actuator recipe. The recipe reproduces the kv values of robot-sim's compiled `reach-v1` fixture to 1e-5 (`tests/test_actuator_study.py`).
- Joint vectors are drawn uniformly inside the planning limits (`models/joint-limits.json`), seed 0, with no collision filter.

| Worst gravity torque / datasheet stall (20,000 poses) | moving mass | lift | elbow | wrist_flex | wrist_yaw | wrist_roll |
| --- | --- | --- | --- | --- | --- | --- |
| bundled (1.271 kg phantom) | 2.223 kg | **0.815** | 0.547 | **0.698** | **0.682** | 0.535 |
| rig_cad_mass (30 g camera, CAD servo shells) | 0.981 kg | 0.202 | 0.105 | 0.077 | 0.052 | 0.010 |
| rig (30 g camera, datasheet servo masses) | 1.497 kg | **0.299** | 0.153 | 0.111 | 0.073 | 0.010 |

- The bundled arm would need more than the 0.6 cap on lift, wrist_flex and wrist_yaw to hold some poses, and its wrist would break C5's 60%-of-stall bound there.
- With the CAD servo shells the rig arm would need at most 20% of stall. That number is optimistic: with datasheet servo masses the lift needs up to 30% of stall, the elbow 15% and the wrist 7–11%. For the lift that is 48% more than 0.202.
  - The review of this PR estimated 0.337 for the lift with point masses at the servo-shell centroids. A point-mass check at the case centroids on the same 20,000 poses (scratch script, not in the registry) gives 0.299, the same as the model.
  - Gravity torque depends only on mass and centre of mass, so spreading the shortfall over the case shells instead of a point does not change it.
- Tracking: 50 random minimum-jerk moves at ≤ 2.0 rad/s peak, then a 1 s hold. 2.0 rad/s is the profile's default mirror slew cap (robot-sim `src/types/robotProfile.ts:90-91`; the value is at `packages/robot-sim-bridge/src/realrobot/profileDefaults.ts:46`).
  - The rig model's peak actuator forces are 2.88 N·m (lift) and 0.99 N·m (wrist_flex), below the 5.59 and 1.765 N·m caps. No joint saturated during any move or hold.
  - Tracking is identical with the capped and the bundled force ranges: the `rig` and `rig_mass` rows match.
  - The worst hold error is 0.0216 rad (lift) for the rig model, against 0.0145 rad with the CAD servo shells and 0.0536 rad for the bundled model. Every joint's worst tracking and hold error is no larger than the bundled model's, compared at one encoder step (2π/4096 rad).
- **Superseded runs.**
  - `20261201-184055` and `20261201-185608` had no servo masses. The first used an absolute 0.01 rad hold bar, which has no source and which the bundled model misses by more than five times; the second judged against the bundled model instead.
  - `20261201-193243` added the servo masses. Its `tracks` flag was false only because the gripper, identical in every model, tracked 7e-7 rad worse than the bundled one through coupling with the arm.
  - `20261201-193403` has the same numbers, with the comparison made at one encoder step, which is below what the servo can measure.

**Joint-limit sweep, run `20261201-193201-A-joint-limit-sweep`** (planning limits for the study).
- The first sweep (`20261201-184009`) rejected 256 and 275 `wrist_roll` onsets with its growth test, and recorded none of them. They came from two CAD artifacts:
  - the gripper servo staying in `wrist_yaw` while the `Fixed_Jaw` that holds it rolled;
  - a 4 × 10 × 10 mm inward-facing void shell in `wrist_yaw` that the voxeliser filled as a solid, which the camera then crossed.
- The new sweep leaves void shells empty and moves the gripper servo onto `Fixed_Jaw` (`tools/joint_limit_sweep.py`). It records every rejected onset, and rejects none. `tests/test_joint_limits.py` reproduces both artifacts and their absence.
- Planning limits are unchanged within 0.001 rad, except the gripper's lower limit, −1.794 → −1.986 rad. Fewer samples are blocked by the servo against `Moving_Jaw`: the free fraction goes from 26% to 41%.

## Decision

1. **Camera link:** kept, with mass 0.030 kg (prior) at the camera mesh's centroid and a uniform-density inertia over the mesh. Each URDF carries a comment citing the source. If the built arm has no camera, removing 30 g at the wrist is a small change that the hardware phase can make.
2. **Servo masses:** each link that holds a servo case in the CAD gets that servo's datasheet mass minus its case shells' CAD mass. The added mass is spread over the case shells at uniform density (`tools/build_arm_models.py` with `tools/servo_shells.py`). That is +165 g in `Base`, `Rotation_Pitch` and `Upper_Arm`, +46 g in `Lower_Arm` and +139 g in `wrist_yaw`. Each URDF inertial carries a comment with the CAD values.
   - Datasheet masses are cited facts and the case shells are known to be light, so the corrected arm is the better prior for the gate loads.
   - The plastic stays at 1 g/cm³, which probably overstates printed parts. So the rig model errs heavy, which is the conservative side for Gates C and S3.
   - The gripper servo stays in `wrist_yaw`, where the CAD and the mesh put it, because the effect is under 0.2% of stall (option (c) is not worth splitting the upstream meshes). The joint-limit sweep moves its geometry for collision checks only.
3. **Other link masses and inertias:** kept as exported, labelled as CAD priors (volume × 1 g/cm³). The hardware phase replaces them by weighing.
4. **Force ranges** (rig profiles, both arms): ±(stall × 0.6). That is **±5.59 N·m** for the STS3095 joints (pan, lift, elbow) and **±1.765 N·m** for the STS3215 joints (wrist_flex, wrist_yaw, wrist_roll, gripper). `tools/build_arm_models.py` computes them from `models/servos.json`.
5. **Gains unchanged:**
   - kp stays at the bundled values: 100, 120, 120, 90, 80, 80, 80.
   - Damping ratio stays 1, so MuJoCo re-derives kv from the rig arm's mass. For example, lift kv goes from 8.30 to 7.50; all values are in `models/actuator-study.json`.
   - Armature 0.1 and friction loss 0.1 stay. They are bundled tuning, not physical values.
   - The study shows the arms track at least as well as today's single-arm model. The hardware-phase servo fit (spec E3: gain, speed cap, deadband) sets them for real.
6. **For Gates C and S3:**
   - With the force range at the cap, a sim actuator can never exceed 60% of stall. So a sample at the clamp, |actuator force| ≥ 0.999 × range, must count as a violation of "servo torque ≤ 60% of stall", because the demanded torque was at least the cap.
   - Measure load as |actuator force| / datasheet stall (2.942 or 9.316 N·m).
   - The static gravity load inside the planning limits is up to 0.30 of stall on the lift, not 0.20. Its real value depends on the UNVERIFIED plastic density and on whether the camera is fitted.

## What would reverse it

- Weighing the built arm's links, servos or camera, or finding no camera on it, in the hardware phase.
- A 12 V STS3095 datasheet with a different mass or stall torque. That changes the shortfall or the 5.59 N·m range.
- The E3 servo-response fit showing different stiffness, damping or saturation behaviour.
- A Phase C gripper that changes the wrist mass. Its CAD gives the new inertia, and it should carry its own servo in the right link.
- Connor lowering the bridge cap below 0.6. The force ranges then scale with it.
