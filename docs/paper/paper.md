# Bimanual T-shirt folding with a sim-only policy on low-cost arms

*Draft. Sections are filled as each phase finishes; numbers cite registry run IDs.*

## Abstract

TODO after Phase D (sim results) and the hardware phase (real results).

## 1. Introduction

TODO. Problem: folding a T-shirt with two low-cost 6+1-DoF arms (AM-ARM200) and one stereo camera (ZED Mini), with a policy trained only in simulation. Contributions (draft): (1) a cloth simulation backend fast enough to train on, inside a browser-and-native simulator; (2) a slide-and-pinch cloth gripper for a hobby servo; (3) a stereo-rendered observation pipeline shared by sim and real; (4) a distilled vision policy evaluated on frozen held-out seeds in sim and on real arms.

## 2. Related work

TODO from the literature search in `refs.bib`. Planned threads: cloth manipulation and folding [@foldnet2025; @foldnetpp2026]; sim-to-real for deformables with depth [@simnet2021]; tactile layer sensing for cloth [@tirumala2022singulate; @anyskin2024]; cloth simulation (MuJoCo flex [@mujoco35changelog], XPBD, OGC).

## 3. System

*Draft, Phase A part 1. Settled parts only: numbers cite registry run IDs, decision records or fetched sources. Still TODO: placement (3.4) below; the gripper (Phase C); the camera service and the real-robot stack (Phase E); a redrawn pipeline diagram (spec section 4, lost on export).*

### 3.1 Arms and their models

The rig has two AM-ARM200 arms [@amarm2026] with 6+1 degrees of freedom each. STS3095 servos drive the shoulder pan, shoulder lift and elbow; 12 V STS3215 servos drive the wrist flex, wrist yaw, wrist roll and the gripper (spec section 2). Only the grippers will change (Phase C).

Both arm models are generated from Simulo's bundled AM-ARM200 model, whose meshes are the upstream ones. Upstream publishes one follower part set, and the second arm will be built from the same parts. The right arm is therefore a renamed copy of the left, placed by its base pose, not a mirror image ([decision 002](../decisions/002-right-arm-model.md)).

Masses and actuators are priors ([decision 003](../decisions/003-arm-mass-and-actuator-priors.md)):
- link masses come from the CAD at 1 g/cm³;
- a 30 g prior replaces the exported model's phantom 1.271 kg wrist camera;
- each servo carries its datasheet mass;
- actuator force ranges are clamped at 0.6 of stall, the real bridge's torque cap.

Planning joint limits come from a self-collision and ground sweep over voxelised CAD meshes (run `20261201-193201-A-joint-limit-sweep`). Within those limits the largest static gravity load is 0.299 of stall, at the shoulder lift (run `20261201-193403-A-arm-actuator-priors`). The hardware-phase refit replaces these priors with measurements.

### 3.2 Kinematics and collision checks

Each arm has a damped-least-squares IK over its six arm joints for a full tool pose, with frozen constants and 31 quasi-random restarts inside the planning limits ([decision 006](../decisions/006-ik-and-collision-algorithm.md)). It solves 99.35% of 2,000 random reachable targets per arm, with errors of at most 0.50 mm and 4.98 mrad (run `20261201-201909-A-ik-round-trip`).

Arm–arm and arm–table clearances are computed exactly on the arms' box colliders and the table plane, with margins of 10 mm and 5 mm. MuJoCo's general distance query was not used for boxes because it returned zero for some separated pairs. Only the lower fingertip of a scoop may go up to 3 mm into the table ([decision 006](../decisions/006-ik-and-collision-algorithm.md)), the give that spec C2 asks the gripper to take without stalling its servos.

Top-down grasps reach only 0.12–0.34 m from an arm's base at the lowest robust grasp height (run `20261201-211006-A-ik-reach-profile`), and this limit shapes the placement problem (3.4). Still to come: the executor's per-arm self-collision check, and a TypeScript twin of these checks for Simulo with a parity test.

### 3.3 Two arms in one browser simulator

Simulo runs MuJoCo compiled to WebAssembly in a browser worker. Its engine reports version 3.7.0, the version our native code pins, but whether it is built from the released 3.7.0 source is unverified ([`robot-sim-baseline.md`](../robot-sim-baseline.md#mujoco-version)). It used to load one robot per project. We extended it to several robots per project on robot-sim's `feat/bimanual-fold` branch (PRs #46, #48, #49 and #50):

- **Composition.** Each robot is prepared by the unchanged single-robot loading code, then attached into one MuJoCo model with MJCF `<attach>`. The composed model can be saved as flat MJCF, so native training can load the same scene ([009](../decisions/009-multi-robot-composition.md)). The native readers of the multi-robot package are not wired yet ([015](../decisions/015-multi-robot-training-package.md)).
- **Names.** Each robot keeps its own names. Only the elements Simulo injects (free base, fixed-base weld, IMU, lidar) are prefixed with the robot id, and any clash is refused ([010](../decisions/010-multi-robot-names-and-ids.md)).
- **Base poses.** Base poses and fixed-base welds are compiled into the scene, with each weld anchored at its robot's base. A scene therefore resets and replays without runtime writes, and an arm moved anywhere on the table moves as it does at the origin. A turned (yawed) arm differs slightly under MuJoCo's default contact settings, a choice left to the rig ([011](../decisions/011-base-pose-and-weld-compiled-in.md)).
- **Addressing.** The worker, the stores, the controller API and the policy runner address robots by id. A robot's part of the observation reads as if that robot were loaded alone, and a policy's target is expressed in its robot's base frame ([012](../decisions/012-robot-addressing-in-worker.md), [013](../decisions/013-controller-and-policy-addressing.md)).
- **Persistence and export.** Projects save locally, reload and export with every robot, and the share page opens every robot. The training package carries the composed scene and a per-robot index manifest ([014](../decisions/014-multi-robot-project-persistence.md), [015](../decisions/015-multi-robot-training-package.md)). Cloud save and cloud share still drop each arm's actuator config and servo profile, as they already did for one robot, so two-arm rigs stay local for now ([016](../decisions/016-cloud-persistence-and-fork-remap.md)).
- **Forces and rendering.** Per-robot actuator forces feed the torque gate ([017](../decisions/017-actuator-force-accessor.md)), and each robot is rendered and inspected on its own ([018](../decisions/018-renderer-and-inspector-per-robot.md)).

The single-robot load, physics and render path is unchanged, and so is what a one-robot client-side fork or copy stores: only a project with two or more robots has its controllers moved to the new robot ids ([016](../decisions/016-cloud-persistence-and-fork-remap.md)). No pre-existing robot-sim test, fixture or tolerance was edited, and no re-run test changed its result: the baseline's one failing bridge test and its six tests marked as expected to fail stayed as they were, and the frozen gate values print the same numbers ([ledger](../robot-sim-baseline.md)). The cloth-gpu browser tests, seven of which already failed at the baseline, were not re-run, because no cloth code changed. robot-sim tests require each arm of a composed scene to match the same arm loaded alone within 1e-12 rad in joint position. TODO: cite the measured values and the native-replay comparison once Gate A's native-replay run is registered.

### 3.4 Placement

TODO, pending Connor's answer to the question in decision 007 (merged in [PR #5](https://github.com/Gaelium/bimanual-fold/pull/5); open until he answers). The placement study (spec 5.4, run `20261201-233049-A-arm-placement`) found that Gate A's reachability check, as written, fails for every candidate shirt size at every placement its search found: top-down grasps never pass, at any size or zone tried. Which requirement to relax is Connor's call. This subsection will give the accepted base poses, the shirt size, the paper template and the reach figures once decision 007 is accepted.

### 3.5 Camera

One ZED Mini [@zedminidatasheetrev14] watches the table from a fixed platform, looking straight down from 0.94 m, at HD2K (2208 × 1242 per eye, 15 fps). Its intrinsics are priors: the typical rectified focal length for its lens, 1492 px [@stereolabsfocal; @stereolabslensrev2], until the unit's factory calibration replaces it. The pose came from a sweep of every resolution, heights of 0.70–1.20 m and pitches of 0–30°. The rule required three things: the camera box clears the arms' guaranteed reach; stereo depth covers the fold area (the placement zone grown by 20 mm) under a ±10 mm / ±1° mounting tolerance; and the expected height error, z²σd/(fB) [@realsensetuning], stays within E1's 2 mm at a pessimistic σd of 0.2 px. Only HD2K straight down at 0.94–0.96 m meets all three ([decision 008](../decisions/008-camera-placement-and-park-poses.md)).

From there, with both arms at new park poses chosen to stand out of the camera's view, depth reaches every 5 mm cell of the placement zone: Gate A's camera check, ray cast on the arms' CAD meshes (run `20261202-161451-A-camera-placement`). No fold motion comes within 90 mm of the platform's reserved volume. These clearances, and the park poses, are for the stock gripper jaws; the new jaws of Phase C re-run them. OpenCV SGBM on noise-free rendered pairs shows pixel locking. When the table sits half a pixel off a whole disparity, the plane residual reaches 2.13 mm RMS at HD2K, just over E1's bar for real captures, so the depth pipeline (Phase E1) starts with that risk known.

## 4. Method

TODO after Phases B and D: training cloth backend, garment generator, grasping by attachment, randomization, privileged expert, observation grid, action space, policies, DAgger.

Material priors (written; [026](../decisions/026-cloth-material-priors.md)). Until the hardware-phase fit, the cloth uses fetched cotton-jersey values. The areal density is 0.180 kg/m² (the blank's 5.3 oz/yd², [@gildan5000bsheet; @pencarriegd05b]). Bending rigidity comes from KES and data-driven cloth measurements [@ramaiahkes; @wang2011datadriven]; the latter's hinge coefficients become a continuum rigidity by a factor of 1/4, derived from the simulator's hinge energy [@arcsimphysics]. Stretch is constrained by the hang elongation of whole garments, and friction by garment tilt tests [@li2015folding; @dadgostar2026; @mercier1930]. Each range is the published spread widened to [0.7 × min, 1.3 × max]. In MuJoCo flex the bending rigidity is B = k μ t³ [@mujoco370usermesh]. Inside a sheet, k computed from the compiled operator is 1/8 on an equilateral mesh in every direction, where plate theory would give 1/6 at ν = 0. On MuJoCo's own grid it is 1/8 along an axis and 3/8 across the grid's diagonals. A simulated ASTM D1388 cantilever of a grid strip reads a cantilever-equivalent factor of 0.030–0.084 at 1–10 cells per bending length (0.046–0.089 with a half-mass tip, 0.0929 at 20 cells; runs `20261202-092240-B-cloth-mujoco-bending-check` and `20261202-104222-B-cloth-mujoco-bending-fine`). The discretized test makes it rise with resolution, toward the grid's free-strip value 1/10 rather than 1/8, because a narrow strip relaxes by twisting. Phase B calibrates the stiffness on its own garment mesh against the bending-length and two-point-hang fit targets.

## 5. Experiments

Defined in advance in [`experiments.md`](experiments.md).

## 6. Results

TODO. Gate table with run IDs; ablations; sim against real.

## 7. Limitations

TODO. Kept honest: what was not verified, where sim and real disagree.

- Reach (Phase A, run `20261201-233049-A-arm-placement`, decision 007): the AM-ARM200 reaches top-down only 0.12–0.34 m from its base, so two arms cannot reach every fold keypoint of the smallest candidate T-shirt over the specified Tier-1 start distribution (best worst-case keypoint coverage 9.3%). Over that distribution (±8 cm, ±20°) the hem fold with one arm per corner reaches at most 0.3% of the starts at the placements the search found (reach maps) and 0% at every verified placement, for any grasp the study allowed, and no pair of legal base poses does better than 1.9% (reach maps, run `20261202-033609-A-placement-hem2-bound`); in a ±2 cm / ±5° zone it passes with pinches tilted down to 45° (exact IK, 100%). Connor then fixed the Tier-1 zone at ±2 cm / ±7.5° (decision 020). There, two arms beside the body, 0.72 m apart, reach every fold keypoint and the hem fold with one arm per corner on all 375 sampled starts, with pinches tilted down to 45° (exact IK; run `20261202-112528-A-arm-placement`). With top-down grasps alone they still never reach the collar. The pick-and-place pairs of both side folds (hem corner and shoulder) exist together on only 82.4% of the starts.
