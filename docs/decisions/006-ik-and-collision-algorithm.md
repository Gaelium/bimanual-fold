# 006 — Per-arm IK, grasp frames and the arm–arm / arm–table check

- **Date:** 2026-12-01
- **Phase:** A (spec 5.6, IK and executor groundwork)
- **Status:** Accepted
- **Made in Connor's place:** yes. Spec 5.6 asks for per-arm IK for top-down and scoop grasps at a commanded yaw, joint limits, and an arm–arm collision check that runs headless and in Simulo ("one implementation, or two with a parity test"). The algorithm, constants and collision rule are chosen here.
- **Commits / runs:** PR `training/shirt-ik`; code in `training/kinematics/` (`ik.py`, `grasp.py`, `collision.py`, `rig.py`, `ik_study.py`); tests `tests/test_ik.py`, `tests/test_grasp_frames.py`, `tests/test_collision.py`. Runs: `20261201-201909-A-ik-round-trip` (code at `513cc4e`, tag `run/20261201-201909-A-ik-round-trip`) and `20261201-202217-A-ik-reach-profile` (code at `fb8569e`, tag `run/20261201-202217-A-ik-reach-profile`).

## Context

The executor (spec 8) turns pick and place points, grasp yaw and grasp mode into joint trajectories with collision checks. Gate A requires the check to reject a planned arm–arm collision in Simulo (e2e). Gate S3 requires no arm–arm contact, and no arm–table contact except the lower fingertip during a scoop. Python (this repo, headless training) implements it first. A TypeScript twin in robot-sim must reproduce it under a parity test, so the algorithm is specified to the constant.

The AM-ARM200 wrist is not spherical (the yaw and roll axes are 65 mm apart), so there is no closed-form IK. robot-sim already has two Python DLS variants (`training/rl/grasp_lab.py:207` and `measure_workspace.py:106` at `0044766`). They hard-code `left_`, fixed λ = 1e-4 and step 0.5, a cross-product orientation error, and ±3.14 limits.

## Options

1. **Reuse grasp_lab's DLS.** Its cross-product orientation error (½ Σ r_k × r*_k) loses rank near 180°, it has no restarts, and it uses the URDF's ±3.14 placeholder limits.
2. **General optimizer** (scipy `least_squares` with bounds). Robust, but its internals (trust region, scaling) are hard to reproduce bit-for-bit in TS.
3. **Specified DLS with a log-map error, step clamp, planning limits and fixed restarts (chosen).** Every step is closed-form linear algebra on MuJoCo's own Jacobian, so a TS twin can call the same MuJoCo functions (`mj_kinematics`, `mj_comPos`, `mj_jac`, all in the WASM typings) and match.

For the collision check:

1. **`mj_collision` contacts** filtered to cross-arm pairs. MuJoCo skips pairs by contype/conaffinity, parent–child and static bodies. It reports separation only within a geom margin, and positive separations from the box–box collider are separating-axis gaps, not distances.
2. **`mj_geomDistance` for every pair.** This is the clearance API added in 3.5. In 3.7.0 its default native CCD sometimes returns 0.0 for clearly separated boxes (Evidence).
3. **Exact box–box distance, exact plane distance for the table, and `mj_geomDistance` only for non-box geoms (chosen).** The current rig geometry is all boxes in Simulo's URDF path (mesh → AABB, plus the explicit gripper boxes), and C8 asks for primitive colliders. An exact distance is unique, so any correct implementation, Python or TS, gives the same number.

## Decision: the IK algorithm (frozen constants, `IKConfig`)

**Arm and tool.**
- Joints J are `<prefix>{shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw_joint, wrist_roll}`, in that order; the gripper is not used.
- Bounds [lo, hi] are the planning limits in `models/joint-limits.json` (B1, decision 003), not the URDF ±3.14.
- The tool body b is `<prefix>Fixed_Jaw`. The tool frame is the body frame F (no rotation offset), with TCP c = (−0.003, 0, 0.093) m in F.

**Target.** A TCP position p\* (world) and a rotation R\* whose columns are x_F, y_F and z_F in world.

**Errors.**
- e_p = p\* − p.
- e_r = rotvec(R\* Rᵀ), the world-frame rotation vector with angle in [0, π]. It is computed from R\* Rᵀ through the quaternion by Shepperd's method (branch on the largest of trace, r00, r11, r22), with the sign flipped so w ≥ 0, then angle = 2 atan2(|v|, w) and e_r = v · angle / |v| (0 if |v| < 1e-15). `rotvec_from_matrix` is the reference; the tests check it against scipy, including near π.

**Iteration** for one start q0, with q ← clip(q0, lo, hi), for k = 0 … MAX_ITERS:
1. Set qpos[J] = q; run `mj_kinematics` and then `mj_comPos`.
2. R = xmat[b]; p = xpos[b] + R c.
3. Compute e_p and e_r. If |e_p| ≤ POS_TOL and |e_r| ≤ ROT_TOL, the start has **converged**. Otherwise, if k = MAX_ITERS, it **fails**.
4. `mj_jac(m, d, Jp, Jr, p, b)`; keep the columns `jnt_dofadr[J]`.
5. A = [Jp; W·Jr] (6×6); e = [e_p; W·e_r].
6. dq = Aᵀ (A Aᵀ + λ² I₆)⁻¹ e (`numpy.linalg.solve`).
7. If max|dq| > MAX_STEP, scale dq by MAX_STEP / max|dq|. The direction is preserved.
8. q_new = clip(q + dq, lo, hi). If max|q_new − q| < STALL_TOL, the start fails. Otherwise q ← q_new.

**Constants.**

| Constant | Value | Why |
| --- | --- | --- |
| POS_TOL | 5e-4 m | Below a cloth grasp's sensitivity, and the same as robot-sim's grasp_lab tolerance |
| ROT_TOL | 5e-3 rad (0.29°) | Weighted by W, it equals POS_TOL |
| W (rotation weight) | 0.1 m/rad | About the wrist-to-TCP lever: 1 rad of tool rotation is worth 10 cm |
| λ (damping) | 1e-2 (in weighted-error units, m) | Gain σ²/(σ²+λ²) ≥ 0.96 for σ ≥ 0.05; bounded steps near singularities |
| MAX_STEP | 0.2 rad | Smooth, monotone progress. Measured: 0.1 lost 0.6 points of success, 0.4 gained none |
| MAX_ITERS | 100 per start | 200 gave the same success on the tuning sample |
| N_RESTARTS | 31 | Success 98.4% at 15 → 99.6% at 31 → 99.7% at 63 restarts on 1,000 tuning targets |
| STALL_TOL | 1e-9 rad | Stops a start that is pinned at a limit |

The tuning used training-range seeds 12345 and 777, and the joint-vector targets described under Evidence. The values are now frozen; changing any one needs a new record and the TS twin updated with it.

**Restarts (deterministic, no RNG).**
- Start 0 is clip(q_init, lo, hi), or (lo + hi)/2 when there is no q_init.
- Starts 1…31 are lo + h_k ⊙ (hi − lo), where h_k is the k-th Halton point, k = 1…31, in bases (2, 3, 5, 7, 11, 13) per joint (`radical_inverse`).
- The first start that converges and that the optional `accept(q)` predicate approves is returned. If none does, the result is a failure carrying start 0's final iterate and every start's final error.

**Behaviour to expect.** ψ and ψ + π are different grasps: they swap which side the fixed finger is on. A top-down grasp reaches a yaw only through wrist_roll (axis z_F), and the roll planning limit ±3.04 leaves a 0.2 rad window of unreachable yaws at each position (tested: `test_top_down_yaw_window_closed_by_the_wrist_roll_limit`).

## Decision: grasp frames (`grasp.py`)

Derived from the URDF and checked on the compiled model (`test_gripper_axes_derived_from_the_model`, both arms):
- **Jaw hinge.** The `gripper` joint turns about −y_F, through (0.0202, 0.0020, 0.0216) m in F. A positive angle closes.
- **Approach axis +z_F.** The fixed finger (the fin box) ends at z_F = 0.104.
- **Closing axis +x_F.** It points from the fixed finger toward the moving finger. The fin's grip face is at x_F = −0.0099. A positive gripper angle moves the moving jaw toward −x_F. The collision boxes meet the grip-face plane at 0.835 rad; robot-sim reports mesh contact at about 1.11 rad (`src/cloth/foldPreset.ts:188-192`).
- **TCP** (−0.003, 0, 0.093) in F: robot-sim's closed-gap midpoint for its baked fold poses (`src/cloth/foldPreset.ts:14-17, 197`). It sits 11 mm behind the fingertip plane.

One family covers both modes, with u = (cos ψ, sin ψ, 0), tilt θ ∈ (0, π/2]:
- z_F = cos θ u − sin θ e_z, x_F = sin θ u + cos θ e_z, y_F = z_F × x_F = (sin ψ, −cos ψ, 0).
- **Top-down** is θ = π/2: z_F = −e_z, x_F = u, so ψ is the closing-axis direction.
- **Scoop** is 0 < θ < π/2: the approach heads along u, tilted θ below the table plane. x_F has a positive z component, so the fixed finger is below and slides under the cloth while the moving finger pinches down. The tests check that the fin is the lowest gripper geom for θ = 10–45° and gripper angles 0–0.8.

The scoop tilt is the caller's parameter: Phase C's lower-finger wedge sets it. Phase C replaces the TCP, the axes and the fin with the new gripper's.

## Decision: collision checks (`collision.py`, frozen constants)

**Distances** (signed; negative = penetration depth):
- **Box–box:** exact. Separated boxes give the Euclidean distance between the solids, min |c₁ + R₁u₁ − c₂ − R₂u₂| over |u₁| ≤ s₁, |u₂| ≤ s₂. This minimum value is unique; the reference solves it with scipy BVLS, tol 1e-14. Overlapping boxes (distance ≤ 1e-9) give minus the smallest projection overlap over the 15 SAT axes: 3 + 3 face normals and the 9 edge cross products with norm > 1e-9. This equals the penetration depth for boxes.
- **Geom–table:** exact against the plane z = 0: the lowest point of the geom (box corners, mesh vertices, or the analytic sphere/capsule/cylinder support) minus 0.
- **Any pair with a non-box geom** (the "hull" analysis mode): `mj_geomDistance` with distmax 1.0 m.
- **Screening:** pairs are evaluated in ascending order of the bounding-sphere lower bound |x₁ − x₂| − rbound₁ − rbound₂, and the scan stops once that bound is ≥ ARM_ARM_MARGIN and ≥ the smallest distance found. The reported minimum and the violation list equal a brute-force scan (tested).

**Rules.**

| Check | Rule | Constant |
| --- | --- | --- |
| Arm–arm | Pass iff the smallest signed distance over every (geom of arm A, geom of arm B) pair, bases included, is ≥ ARM_ARM_MARGIN; below 0 is a contact | ARM_ARM_MARGIN = 0.010 m |
| Arm–table | Pass iff every non-base geom of each arm is ≥ ARM_TABLE_MARGIN from the table plane, except geoms the caller allows (the lower fingertip during a scoop, S3) | ARM_TABLE_MARGIN = 0.005 m |
| Trajectory | Straight joint-space segments between waypoints, n = max(1, ⌈max\|Δq\| / TRAJ_MAX_STEP⌉) steps per segment over all arms' joints, both ends included; every sample must pass both rules; reports the first failing sample | TRAJ_MAX_STEP = 0.02 rad (≈ 1 cm at 0.5 m) |

**Why these margins.**
- 10 mm arm–arm is twice spec E3's 5 mm per-arm tip-error threshold for refitting joint offsets, so two arms each just inside their calibration bound still clear by construction. The box colliders already over-cover the meshes.
- 5 mm arm–table keeps every link except an allowed fingertip off the cloth layer. The fin itself is the only geom near the table in a grasp.

**Rig for analysis (`rig.py`).** Each arm's URDF is compiled as `tools/arm_model.py` does it ("box", matching Simulo's worker; or "hull") and attached by `MjSpec.attach` at its base pose to a fresh spec (fusestatic off, so each Base stays its own body). The table is a box named `table` with its top at z = 0. This composition is for analysis only; Simulo's composer (spec 5.2) is the rig's source of truth.

## Evidence

**IK round trip** (run `20261201-201909-A-ik-round-trip`, seed 20261201, both arms in one rig, 2,000 targets each).
- Targets are FK of uniform joint vectors inside the planning limits, solved from the default restarts (never from the generating q).
- Success 1,987/2,000 = 99.35% (Wilson 95% [98.89, 99.62]) for each arm. The arms give identical results, as decision 002's identical copies should.
- For targets with the TCP above the table: 99.17% [98.58, 99.51].
- Converged errors: position p50 / p95 / max 0.127 / 0.428 / 0.500 mm; rotation 1.63 / 4.71 / 4.98 mrad.
- Mean 3.2 ms per solve, p95 16 ms; 150 iterations on average over all starts.
- The 13 failures per arm (0.65%, listed in the run's `result.json`) all have a joint within 9% of its range from a planning limit. In 11 of them shoulder_lift is in the top 12% of its range, near its 0.161 rad upper limit.
- `tests/test_ik.py` repeats this on 150 targets per arm (148/150 each) with an independent FK check.

**Reach profile** (run `20261201-202217-A-ik-reach-profile`, one arm at the origin, along base −y, 24 top-down yaws every 15°, with the table check).

| TCP height | Top-down: radii with ≥ 1 yaw passing (fraction of the 24 yaws passing) | 30° scoop (fin allowed on the table) |
| --- | --- | --- |
| 1 cm | none: the fin tip, 11 mm past the TCP, is 1 mm into the table | 0.29–0.53 m |
| 3 cm | 0.13–0.33 m (23/24 yaws from 0.15 to 0.33 m; the missing yaw is the wrist-roll window) | 0.30–0.53 m |
| 5 cm | 0.15–0.31 m (23/24 from 0.20 to 0.31 m) | 0.30–0.53 m |

The top-down limit is the wrist_flex planning limit (upper 1.461 rad, from run `20261201-193201-A-joint-limit-sweep`, decision 003). With the limits relaxed to ±3.14, the same top-down target converges at r = 0.35 m with wrist_flex = 1.56 rad (exploratory, not a registry run). This is input to the placement study (B3): each Tier-1 zone in decision 005 is 1.0–1.2 m wide, and Gate A asks for every Tier-1 keypoint to be reachable by at least one arm with a top-down grasp.

**`mj_geomDistance` in MuJoCo 3.7.0.**
- With the default native CCD it returned 0.0 for a gripper box 15 cm above the table box, with a meaningless `fromto`. With `mjDSBL_NATIVECCD` (libccd) it returned 0.146 m.
- An exploratory comparison (not a registry run) covered 21,600 cross-arm box pairs at random joint vectors, against the exact distance above:
  - native CCD matched within 1e-4 m in 99.5% of pairs and was otherwise **lower** (up to 0.60 m lower), never higher;
  - libccd differed in 84% of pairs, in both directions;
  - `mj_collision` with a 5 cm geom margin missed 73 pairs that were within the margin.
- `test_native_geom_distance_never_exceeds_the_exact_box_distance` keeps the "never higher" property under test, so a MuJoCo upgrade that changes it is noticed.

**TS twin notes.**
- robot-sim `main` at `0044766` pins `@mujoco/mujoco` **3.6.1** (`package.json:20`), not the 3.7.0 the spec states (spec 6). Its typings expose `mj_kinematics` (:3339), `mj_comPos` (:3315), `mj_jac` (:3525), `mj_collision` (:3314) and `mj_geomDistance` (:3522) (`mujoco.d.ts` lines). The twin needs no new WASM build.
- The parity test should compare Python and TS on the same model and targets: success flags, start index, and q to about 1e-9 for converged starts. Collision distances should agree to 1e-9 for box pairs, because they are exact.
- Whether 3.6.1 and 3.7.0 give bit-identical `mj_jac` and kinematics is UNVERIFIED.

**Not verified.**
- Non-adjacent self-collision of one arm is not checked here (B1's joint-limit notes say the planner must check it per configuration). The box colliders of the wrist cluster interpenetrate by design (robot-sim T2-F1).
- Collision accuracy of the "hull" mode is only as good as `mj_geomDistance`'s native CCD.
- Nothing ran in Simulo or on hardware.

## What would reverse it

- **TS parity.** The TS twin cannot match the Python results at 1e-9 with MuJoCo WASM 3.6.1. Then pin both to the same MuJoCo version, or move the FK and Jacobian into pure code shared by both.
- **IK success.** IK success on the executor's real targets (Tier-1 keypoints from the placement study) falls below the round-trip rate, or solves are too slow for the expert's planning budget. Then revisit the restarts (more, or seeded from the previous step's solution) and the step size.
- **Margins.** The hardware-phase calibration (E3) gives a base-to-base or tip error above 5 mm. Then raise ARM_ARM_MARGIN to twice the measured error. The S3 sim gate counts a contact the check missed; that would point at the box colliders not covering the meshes.
- **Rig geometry.** Phase C's gripper, or Simulo's rig, uses non-box primitives (capsules, cylinders). Then extend the exact distance to them rather than relying on `mj_geomDistance`, unless a MuJoCo version fixes the native-CCD zero.
