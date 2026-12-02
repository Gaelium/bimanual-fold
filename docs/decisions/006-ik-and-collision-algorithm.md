# 006 — Per-arm IK, grasp frames and the arm–arm / arm–table check

- **Date:** 2026-12-01
- **Phase:** A (spec 5.6, IK and executor groundwork)
- **Status:** Accepted
- **Made in Connor's place:** yes. Spec 5.6 asks for per-arm IK for top-down and scoop grasps at a commanded yaw, joint limits, and an arm–arm collision check that runs headless and in Simulo ("one implementation, or two with a parity test"). The algorithm, constants and collision rule are chosen here.
- **Commits / runs:** PR `training/shirt-ik`; code in `training/kinematics/` (`ik.py`, `grasp.py`, `collision.py`, `rig.py`, `ik_study.py`); tests `tests/test_ik.py`, `tests/test_grasp_frames.py`, `tests/test_collision.py`. Runs: `20261201-201909-A-ik-round-trip` (code at `513cc4e`, tag `run/20261201-201909-A-ik-round-trip`); `20261201-205828-A-ik-tuning` (code at `947571b`); `20261201-211006-A-ik-reach-profile` (code at `cdf8bd0`). Every run has a tag `run/<run_id>`. The first reach profile, `20261201-202217-A-ik-reach-profile` (code at `fb8569e`), is superseded by `20261201-211006-A-ik-reach-profile` through the dirty `20261201-205901-A-ik-reach-profile` (code at `947571b`).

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
| MAX_STEP | 0.2 rad | Smooth, monotone progress. Tuning run: 0.1 gave the same success (99.40%) at 3.20 ms per solve against 2.46 ms; 0.4 gave 99.30% (inside the interval) at 1.97 ms |
| MAX_ITERS | 100 per start | Tuning run: 200 gave the same success (99.40%) at 3.62 ms per solve |
| N_RESTARTS | 31 | Tuning run: 98.40% [97.75, 98.86] at 15 → 99.40% [98.95, 99.66] at 31 → 99.60% [99.21, 99.80] at 63 restarts; 63 costs 11% more time for 0.2 points inside the interval |
| STALL_TOL | 1e-9 rad | Stops a start that is pinned at a limit |

**Tuning run** `20261201-205828-A-ik-tuning` (code at `947571b`, tag `run/20261201-205828-A-ik-tuning`, `ik_study --tuning`). The frozen config and one-at-a-time variants were solved on the same 2,000 round-trip targets: 1,000 from each of training-range seeds 12345 and 777, one arm, the joint-vector targets described under Evidence. The success rates above pool both seeds (Wilson 95% in brackets); the times are means per solve on this machine.

The first version of this table quoted exploratory figures with no run behind them. On seed 777 alone the registered run reproduces their restart numbers (98.4 / 99.6 / 99.7% at 15 / 31 / 63). It does not reproduce "max_step 0.1 lost 0.6 points": 0.1 matches 0.2 on both seeds (991 and 997 against 992 and 996 of 1,000). So 0.2 is kept for speed, not for success.

The values are now frozen; changing any one needs a new record and the TS twin updated with it.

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
- **Box–box:** exact. Separated boxes give the Euclidean distance between the solids, min |c₁ + R₁u₁ − c₂ − R₂u₂| over |u₁| ≤ s₁, |u₂| ≤ s₂. This minimum value is unique; the reference solves it with scipy BVLS, tol 1e-14, and raises if BVLS reports no convergence (status < 1). The reviewer saw status 1 or 3 on all of 28,800 cross-arm pairs and agreement with an independent TRF solve to 7e-12 m (reviewer's exploratory check, not a registry run), so the raise is insurance. Overlapping boxes (distance ≤ 1e-9) give minus the smallest projection overlap over the 15 SAT axes: 3 + 3 face normals and the 9 edge cross products with norm > 1e-9. This equals the penetration depth for boxes.
- **Geom–table:** exact against the plane z = 0: the lowest point of the geom (box corners, mesh vertices, or the analytic sphere/capsule/cylinder support) minus 0.
- **Any pair with a non-box geom** (the "hull" analysis mode): `mj_geomDistance` with distmax 1.0 m.
- **Screening:** pairs are evaluated in ascending order of the bounding-sphere lower bound |x₁ − x₂| − rbound₁ − rbound₂, and the scan stops once that bound is ≥ ARM_ARM_MARGIN and ≥ the smallest distance found. The reported minimum and the violation list equal a brute-force scan (tested).

**Rules.**

| Check | Rule | Constant |
| --- | --- | --- |
| Arm–arm | Pass iff the smallest signed distance over every (geom of arm A, geom of arm B) pair, bases included, is ≥ ARM_ARM_MARGIN; below 0 is a contact | ARM_ARM_MARGIN = 0.010 m |
| Arm–table | Pass iff every non-base geom of each arm is ≥ ARM_TABLE_MARGIN from the table plane. Geoms the caller allows (only the lower fingertip during a scoop, S3) must instead be ≥ ALLOWED_TABLE_MIN: they may touch, and go at most 3 mm into the table. The reported minimum and closest geom cover every checked geom, allowed ones included | ARM_TABLE_MARGIN = 0.005 m; ALLOWED_TABLE_MIN = −0.003 m |
| Every call | Sets every arm of the rig; a call that leaves an arm out raises. An arm given 6 values has its gripper set to qpos0 (0 rad). No result depends on an earlier call | — |
| Trajectory | Straight joint-space segments between waypoints. Segment i gets n = max(1, ⌈max\|Δq\| / TRAJ_MAX_STEP⌉, ⌈Σ_arms Σ_j \|Δq_j\| L_j / TRAJ_MAX_SWEEP⌉) equal steps (max and sum over all arms' joints, the gripper included when given), both ends included. Every sample must pass both rules; the result reports the first failing sample | TRAJ_MAX_STEP = 0.02 rad; TRAJ_MAX_SWEEP = 0.010 m |

**Joint levers L_j** (`joint_levers`). For hinge j, L_j is the maximum, over the collision geoms g that j moves, of |x_g − a_k| + rbound_g + Σ |a_(i+1) − a_i|. Here a are joint anchors (`xanchor`), x_g is the geom centre (`geom_xpos`), rbound_g is `geom_rbound`, k is the nearest jointed body at or above g's body, and the sum runs over the jointed bodies on the path from j down to k. Each term joins two points fixed in one body's frame, so L_j does not depend on the configuration; the code evaluates it at qpos0. A point p moved by the joints has speed at most Σ_j |q̇_j| |p − a_j|. So along a straight joint-space move Δq, every geom point moves at most Σ_j |Δq_j| L_j (tested on 300 random moves). The values on the box rig, the same for both arms, are: shoulder_pan 0.672, shoulder_lift 0.548, elbow_flex 0.414, wrist_flex 0.215, wrist_yaw 0.187, wrist_roll 0.122 and gripper 0.092 m.

**What a passing trajectory guarantees.** Every point of a segment lies within half a step of a sample. With all samples passing, the whole segment keeps:
- arm–arm clearance ≥ ARM_ARM_MARGIN − TRAJ_MAX_SWEEP/2 = 5 mm;
- non-allowed geoms ≥ ARM_TABLE_MARGIN − TRAJ_MAX_SWEEP/2 = 0 from the table, so no contact;
- allowed geoms ≥ ALLOWED_TABLE_MIN − TRAJ_MAX_SWEEP/2 = −8 mm. This is a worst-case bound, not a typical value.

The first version bounded only the joint step (0.02 rad), which does not bound this. With every joint stepping 0.02 rad, a geom corner moved p50 11.3, p95 22.2 and at most 26.7 mm per sample, per arm, over 500 configurations (reviewer's exploratory measurement). On 50 random two-arm segments the sweep bound takes a median 3.3× (at most 5.6×) the joint-step sample count, at about 0.27 ms per sample (exploratory, not a registry run). In a second exploratory check, 100 random two-arm segments that passed at the frozen sampling (bases 0.9 m apart, facing each other) were re-checked at 20× the density. The smallest distances were 22.6 mm arm–arm and 5.2 mm to the table, both inside the guarantee.

**Options for the scoop allowance.**
1. **No depth limit** (the first version, which skipped allowed geoms). Rejected: a plan passed with the fin box 20.6 mm into the table (Evidence).
2. **Contact only (minimum 0).** Rejected: a plan that targets nominal contact then passes or fails on the IK's 0.5 mm tolerance alone.
3. **−3 mm (chosen).** Spec C2 requires the gripper to take a tip pressed 3 mm below nominal table height without stalling, so a plan may command at most that much. The current rigid fin has no such give. In sim, a plan that presses 1–3 mm meets the table's contact; on hardware it waits for Phase C's gripper.

**Why these margins.**
- 10 mm arm–arm is twice spec E3's 5 mm per-arm tip-error threshold for refitting joint offsets, so two arms each just inside their calibration bound still clear by construction. The box colliders already over-cover the meshes.
- 5 mm arm–table keeps every link except an allowed fingertip off the cloth layer. The fin itself is the only geom near the table in a grasp.

**Consequence for top-down pinches.** The fin tip is 11 mm past the TCP. A top-down grasp therefore passes the table check only with the TCP at ≥ 16 mm, or ≥ 16.5 mm to allow for the IK's 0.5 mm tolerance (`grasp.tcp_height_for_fin`; reach profile below). The fingertips then stay ≥ 5 mm above the table. A top-down pinch cannot close on a 1–2 mm layer lying flat; it can only take cloth standing ≥ 5 mm proud, such as a fold edge or a bunched corner. A flat single layer needs a scoop. Relaxing the margin for top-down fingertips would contradict S3 (no table contact except the scoop fingertip), so it needs a new record. The executor and Phase C must plan for this.

**Scoop geometry of the current gripper.**
- The fin box is the fixed finger's bounding box, 24.4 mm thick along x_F (−0.0343 to −0.0099 m).
- In a 30° scoop its lowest point (the outer edge at the tip) is 32.6 mm below the TCP, so the TCP must be about 3.2 cm up for the fin to touch the table.
- The grip face's tip edge is then 21.1 mm above the table. With these colliders the jaw gap starts about 2 cm up, so a scoop cannot get under a flat layer.
- The scoop rows of the reach profile are therefore kinematic reach, not grasp capability. Phase C's thin lower-finger wedge is what makes scoops work; it replaces the fin, the TCP and these numbers.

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

**Reach profile** (run `20261201-211006-A-ik-reach-profile`, `ik_study --reach-profile`; one arm at the origin, radii 0.10–0.60 m along base −y, 24 top-down yaws every 15°, with the table check). It supersedes `20261201-202217-A-ik-reach-profile` through `20261201-205901-A-ik-reach-profile`. That intermediate run has identical metrics but is marked dirty: the tuning run had just appended its registry line in the same tree.

| Grasp | TCP height | Radii with ≥ 1 yaw passing | Yaws passing |
| --- | --- | --- | --- |
| Top-down | 16 mm (fin tip exactly 5 mm up) | 0.12–0.34 m | only 2–9 of 24 per radius: the IK residual puts the fin at 4.58–5.37 mm, either side of the margin |
| Top-down | 16.5 mm (16 mm + POS_TOL, the lowest robust height) | 0.12–0.34 m | 23/24 from 0.13 to 0.34 m (fin 5.07–5.87 mm); 14/24 at 0.12 m |
| Top-down | 30 mm | 0.13–0.33 m | 23/24 from 0.14 to 0.33 m |
| Top-down | 50 mm | 0.15–0.31 m | 23/24 from 0.16 to 0.31 m |
| 30° scoop, fin 1 mm into the table (fin allowed, ≥ −3 mm) | 31.6 mm (`tcp_height_for_fin`) | 0.30–0.53 m | — (one heading, radial); fin at −0.93 to −1.02 mm on every passing row |

The missing top-down yaw is the wrist-roll window (above).

**Why the superseded scoop rows were wrong.** The first version skipped allowed geoms entirely, and its profile solved scoops at fixed TCP heights of 1, 3 and 5 cm. The fin's lowest point sits 32.6 mm below the TCP in a 30° scoop, so those rows had the fin at −22.6, −2.6 and +17.4 mm. The 1 cm row was 22.6 mm into the table, and the 5 cm row never touched it, so it was no scoop at all. The old "0.29–0.53 m" scoop reach is therefore withdrawn. The new 0.30–0.53 m comes from fin-touching rows checked against the −3 mm bound. With the current gripper's colliders it is still kinematic reach, not a grasp (scoop geometry, above).

The top-down limit is the wrist_flex planning limit (upper 1.461 rad, from run `20261201-193201-A-joint-limit-sweep`, decision 003). With the limits relaxed to ±3.14, the same top-down target converges at r = 0.35 m with wrist_flex = 1.56 rad (exploratory, not a registry run). This is input to the placement study (B3): each Tier-1 zone in decision 005 is 1.0–1.2 m wide, and Gate A asks for every Tier-1 keypoint to be reachable by at least one arm with a top-down grasp.

**Gate A's top-down requirement is at risk.** The reviewer confirmed the limit is real, not a solver miss. Bounded scipy least squares from 40 random starts per yaw found no top-down solution past 0.33 m under the planning limits. Its best weighted residual was 1.0–2.6 mm at 0.34 m, 6.5–10.5 mm at 0.36 m and about 20 mm at 0.40 m (reviewer's exploratory check, not a registry run). B3 should treat the requirement as at risk, and stop and ask if no placement meets it.

**`mj_geomDistance` in MuJoCo 3.7.0.**
- With the default native CCD it returned 0.0 for a gripper box 15 cm above the table box, with a meaningless `fromto`. With `mjDSBL_NATIVECCD` (libccd) it returned 0.146 m.
- An exploratory comparison (not a registry run) covered 21,600 cross-arm box pairs at random joint vectors, against the exact distance above:
  - native CCD matched within 1e-4 m in 99.5% of pairs and was otherwise **lower** (up to 0.60 m lower), never higher;
  - libccd differed in 84% of pairs, in both directions;
  - `mj_collision` with a 5 cm geom margin missed 73 pairs that were within the margin.
- `test_native_geom_distance_never_exceeds_the_exact_box_distance` keeps the "never higher" property under test, so a MuJoCo upgrade that changes it is noticed.

**TS twin notes.**
- robot-sim `main` at `0044766` pins `@mujoco/mujoco` **3.6.1** (`package.json:20` override, `:63` dependency, `pnpm-lock.yaml:12`), not the 3.7.0 the spec states (spec 6). This is an open question for Connor: the TS twin's parity test, and the Phase B claim that one MJCF serves browser and native, depend on which version is meant. Its typings expose `mj_kinematics` (:3339), `mj_comPos` (:3315), `mj_jac` (:3525), `mj_collision` (:3314) and `mj_geomDistance` (:3522) (`mujoco.d.ts` lines). The twin needs no new WASM build.
  - *Note, 2026-12-02:* the engine inside npm 3.6.1 identifies as 3.7.0 (`mj_versionString()`), but the npm registry lists the package as published on 2026-03-20, before the 3.7.0 release on 2026-04-14. Whether it is the released 3.7.0 source is UNVERIFIED, so the question stays open for Connor. Details in [`robot-sim-baseline.md`](../robot-sim-baseline.md#mujoco-version).
  - *Note, 2 Dec 2026, later:* Connor answered "keep it" (Q6): robot-sim stays on npm 3.6.1 ([decision 020](020-connor-answers-gate-a.md)). The source question stays UNVERIFIED but is no longer open for Connor.
- The parity test should compare Python and TS on the same model and targets, start by start: each start's convergence flag, and q to about 1e-9 for starts that converge with errors clear of the tolerances. A start whose error is within round-off of POS_TOL or ROT_TOL at some iteration can stop one iteration apart, or flip between success and failure, from round-off alone. That changes q by up to the tolerance, or changes the returned start index. The test should find exactly those starts (for example, an error within 1e-9 relative of a tolerance in either implementation) and tolerate them, rather than loosen the comparison for every start.
- Collision distances should agree to 1e-9 for box pairs, because they are exact. Trajectory sample counts should agree exactly, except where a ceiling's argument is within round-off of an integer.
- Whether 3.6.1 and 3.7.0 give bit-identical `mj_jac` and kinematics is UNVERIFIED.

**Not verified, and what the executor must add.**
- Non-adjacent self-collision of one arm is not checked here (B1's joint-limit notes say the planner must check it per configuration). The box colliders of the wrist cluster interpenetrate by design (robot-sim T2-F1). The executor, or B3, must add a per-arm self-collision check before anything is reported against S3.
- The executor should pass its collision checks to IK as the `accept` predicate, so a start that converges into a collision is skipped for the next one. The reviewer found this changes nothing in the reach profile, which is bound by the joint limits, but it will matter for real targets.
- Collision accuracy of the "hull" mode is only as good as `mj_geomDistance`'s native CCD.
- Nothing ran in Simulo or on hardware.

## What would reverse it

- **TS parity.** The TS twin cannot match the Python results at 1e-9 with MuJoCo WASM 3.6.1. Then pin both to the same MuJoCo version, or move the FK and Jacobian into pure code shared by both.
- **IK success.** IK success on the executor's real targets (Tier-1 keypoints from the placement study) falls below the round-trip rate, or solves are too slow for the expert's planning budget. Then revisit the restarts (more, or seeded from the previous step's solution) and the step size.
- **Margins.** The hardware-phase calibration (E3) gives a base-to-base or tip error above 5 mm. Then raise ARM_ARM_MARGIN to twice the measured error. The S3 sim gate counts a contact the check missed; that would point at the box colliders not covering the meshes.
- **Scoop allowance.** Phase C's gripper is built and its C2 test shows a give other than 3 mm. Then ALLOWED_TABLE_MIN follows the measured give, under a new record. Also reverse it if S3 episodes show the fingertip pressing hard enough to stall a servo within the −3 mm bound.
- **Top-down margin.** Phase B or C shows the executor cannot pick a flat layer at all, because top-down needs ≥ 5 mm of clearance and scoops need Phase C's wedge. Then the top-down fingertip rule needs Connor's decision, since S3 forbids table contact outside a scoop.
- **Trajectory sampling.** The sweep bound makes trajectory checks too slow for the expert's planning budget. Then use a configuration-dependent lever bound (tighter), not a looser TRAJ_MAX_SWEEP.
- **Rig geometry.** Phase C's gripper, or Simulo's rig, uses non-box primitives (capsules, cylinders). Then extend the exact distance to them rather than relying on `mj_geomDistance`, unless a MuJoCo version fixes the native-CCD zero.
