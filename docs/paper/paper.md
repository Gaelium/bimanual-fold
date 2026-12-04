# Bimanual T-shirt folding with a sim-only policy on low-cost arms

*Draft. Sections are filled as each phase finishes; numbers cite registry run IDs.*

## Abstract

TODO after Phase D (sim results) and the hardware phase (real results).

## 1. Introduction

TODO. Problem: folding a T-shirt with two low-cost 6+1-DoF arms (AM-ARM200) and one stereo camera (ZED Mini), with a policy trained only in simulation. Contributions (draft): (1) a cloth simulation backend fast enough to train on, inside a browser-and-native simulator; (2) a slide-and-pinch cloth gripper for a hobby servo; (3) a stereo-rendered observation pipeline shared by sim and real; (4) a distilled vision policy evaluated on frozen held-out seeds in sim and on real arms.

## 2. Related work

TODO from the literature search in `refs.bib`. Planned threads: cloth manipulation and folding [@foldnet2025; @foldnetpp2026]; sim-to-real for deformables with depth [@simnet2021]; tactile layer sensing for cloth [@tirumala2022singulate; @anyskin2024]; cloth simulation (MuJoCo flex [@mujoco35changelog], XPBD, OGC).

## 3. System

*Draft, Phase A closed (3 Dec 2026; Gate A passed, [report](../report.md)). Settled parts only: numbers cite registry run IDs, decision records or fetched sources. Still TODO: the gripper (Phase C); the camera service and the real-robot stack (Phase E); a redrawn pipeline diagram (spec section 4, lost on export).*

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

Top-down grasps reach only 0.12–0.34 m from an arm's base at the lowest robust grasp height (run `20261201-211006-A-ik-reach-profile`), and this limit shapes the placement problem (3.4).

Simulo runs a TypeScript twin of these checks, built on MuJoCo WebAssembly's own kinematics functions on a scratch copy of the simulation state ([decision 023](../decisions/023-typescript-kinematics-twin.md)). A frozen parity test holds it to the Python reference on a fixture of 240 IK targets, 140 two-arm configurations and 6 trajectories that this repo generates (run `20261202-083250-A-kinematics-parity-fixture`). In robot-sim's test, every one of 7,680 IK starts stops for the same reason after the same number of iterations, converged joint values agree to 2.655e-13 rad, and distances agree to 3.140e-16 m (robot-sim test output, quoted in decision 023). Still to come: the executor's per-arm self-collision check, which neither side has.

### 3.3 Two arms in one browser simulator

Simulo runs MuJoCo compiled to WebAssembly in a browser worker. Its engine reports version 3.7.0, the version our native code pins, but whether it is built from the released 3.7.0 source is unverified ([`robot-sim-baseline.md`](../robot-sim-baseline.md#mujoco-version)). It used to load one robot per project. We extended it to several robots per project on robot-sim's `feat/bimanual-fold` branch (PRs #46 and #48–#54):

- **Composition.** Each robot is prepared by the unchanged single-robot loading code, then attached into one MuJoCo model with MJCF `<attach>`. The composed model can be saved as flat MJCF, so native training can load the same scene ([009](../decisions/009-multi-robot-composition.md), [015](../decisions/015-multi-robot-training-package.md)).
- **Names.** Each robot keeps its own names. Only the elements Simulo injects (free base, fixed-base weld, IMU, lidar) are prefixed with the robot id, and any clash is refused ([010](../decisions/010-multi-robot-names-and-ids.md)).
- **Base poses.** Base poses and fixed-base welds are compiled into the scene, with each weld anchored at its robot's base. A scene therefore resets and replays without runtime writes, and an arm moved anywhere on the table moves as it does at the origin. A turned (yawed) arm differs slightly under MuJoCo's default contact settings, a choice left to the rig ([011](../decisions/011-base-pose-and-weld-compiled-in.md)).
- **Addressing.** The worker, the stores, the controller API and the policy runner address robots by id. A robot's part of the observation reads as if that robot were loaded alone, and a policy's target is expressed in its robot's base frame ([012](../decisions/012-robot-addressing-in-worker.md), [013](../decisions/013-controller-and-policy-addressing.md)).
- **Persistence and export.** Projects save locally, reload and export with every robot, and the share page opens every robot. The training package carries the composed scene and a per-robot index manifest ([014](../decisions/014-multi-robot-project-persistence.md), [015](../decisions/015-multi-robot-training-package.md)). Cloud save and cloud share still drop each arm's actuator config and servo profile, as they already did for one robot, so two-arm rigs stay local for now ([016](../decisions/016-cloud-persistence-and-fork-remap.md)).
- **Forces and rendering.** Per-robot actuator forces feed the torque gate ([017](../decisions/017-actuator-force-accessor.md)), and each robot is rendered and inspected on its own ([018](../decisions/018-renderer-and-inspector-per-robot.md)).
- **Native replay.** A two-robot WASM run can be replayed by the native runner from a trace that carries the engine's full integration state before the first tick (`ctrl-trace-v2`), with the composed scene file as the model ([022](../decisions/022-native-multi-robot-replay.md)). Our rig arms, recorded by robot-sim's WASM recorder while they carry the hem corners to the collar line in the air, replay natively with a largest difference in any position coordinate (\|Δqpos\|) of 1.702e-7 rad over 1,193 ticks, within the 1e-6 rad tolerance robot-sim set for one robot (run `20261203-010739-A-native-replay-rig`). The recorder does not yet carry the rig's contact settings ([3.6 below](#36-rig)), so that recording is not the rig's contact model: its wrist roll lags its command by up to 5.297 rad.
- **Planning.** Simulo plans multi-robot motions with the twin above and checks exactly the path its trajectory runners will command: every joint of a command moves toward its target at one speed, so the path is piecewise linear in joint space, and the robots' paths are merged on one time axis and started in the same tick. A run that the check did not cover is refused ([024](../decisions/024-simulo-planning-and-hooks.md)). In the browser, two arms plan and track a motion at once (63.3 mm apart at the closest, 0.206 rad largest lag), a grasp into the other arm and a path through it (7.3 mm against a 10 mm margin) are rejected before anything moves, and a near miss at 17.2 mm runs (run `20261203-011017-A-e2e-bimanual-plan`, two stock arms).
- **Rigs.** A rig manifest of this repo's format loads as one composed scene with its contact settings and cameras, and Simulo ships the rig below as an example, a pinned copy of `models/rig` ([025](../decisions/025-rig-package-loading-and-example.md)). There both arms hold park to 1.487e-3 rad after 3 s, and the ZED Mini, rendered at 320 × 180 with its prior pinhole model scaled, reads 0.94000 m of depth at its principal point (run `20261203-011104-A-e2e-bimanual-rig-example`).

The single-robot load, physics and render path is unchanged, and so is what a one-robot client-side fork or copy stores: only a project with two or more robots has its controllers moved to the new robot ids ([016](../decisions/016-cloud-persistence-and-fork-remap.md)). At the commit this repo pins (`4d71bb4`), no robot-sim test, fixture or protected file has been edited since the baseline, the Vitest, worker, training and chromium browser suites pass with nothing failed or skipped, and the frozen gate values print as they did at the baseline: Vitest 170 files with 2,013 passed and the baseline's 6 expected failures, the worker, training and chromium browser suites (24 passed), and the S4 gates' and AM-ARM200 golden run's printed values (run `20261203-011919-A-existing-tests`; [ledger](../robot-sim-baseline.md)). A saved two-robot project gives bit-identical joint trajectories after reopening and after export and import into a new project (run `20261203-010946-A-roundtrip`). The cloth-gpu browser tests, which drive the app through the same test hooks, fail only the seven tests that already failed at the baseline: four load-dependent performance budgets, the napkin double fold's speed ratio and two shirt-grasp demonstrations (run `20261203-020805-A-existing-tests-cloth-gpu`).

### 3.4 Placement

The arms stand on either side of the shirt, beside its body, 0.720 m apart: the left base at (−0.3593, −0.0550) m turned +160.796°, the right at (+0.3608, −0.0550) m turned −134.204° ([decision 007](../decisions/007-arm-placement.md)). The shirt is a youth XS T-shirt [@gildan5000bsheet], whose Tier-1 starts vary its size by ×0.9–1.1 and place it within ±2 cm and ±7.5° of the nominal pose ([decision 020](../decisions/020-connor-answers-gate-a.md)); a printed template marks the bases and the shirt (`hardware/template/`). The placement was searched on reach maps and verified with exact IK. On all 375 sampled starts, every fold keypoint and the hem fold with both arms at once are reached by grasps from above (top-down, or pinches tilted down to 45°), within 0.5 mm and 5.0 mrad, with the arms at least 13.2 mm apart at the two-arm hem fold and 5.02 mm above the table (run `20261202-112528-A-arm-placement`). Top-down grasps alone never reach the collar. The side folds are the weak spot: both side folds' pick-and-place pairs exist together on only 82.4% of the starts (left 93.3%, right 89.1%), mostly missing the largest shirt turned away from an arm; Phase D's expert must fold those starts with other picks. On the start zone first specified (±8 cm, ±20°) no placement passed: the hem fold with one arm per corner reached at most 1.1% of starts over all legal base poses with grasps from above, and 1.9% with the scoop as well (reach maps, run `20261202-033609-A-placement-hem2-bound`).

### 3.5 Camera

One ZED Mini [@zedminidatasheetrev14] watches the table from a fixed platform, looking straight down from 0.94 m, at HD2K (2208 × 1242 per eye, 15 fps). Its intrinsics are priors: the typical rectified focal length for its lens, 1492 px [@stereolabsfocal; @stereolabslensrev2], until the unit's factory calibration replaces it. The pose came from a sweep of every resolution, heights of 0.70–1.20 m and pitches of 0–30°. The rule required three things: the camera box clears the arms' guaranteed reach; stereo depth covers the fold area (the placement zone grown by 20 mm) under a ±10 mm / ±1° mounting tolerance; and the expected height error, z²σd/(fB) [@realsensetuning], stays within E1's 2 mm at a pessimistic σd of 0.2 px. Only HD2K straight down at 0.94–0.96 m meets all three ([decision 008](../decisions/008-camera-placement-and-park-poses.md)).

From there, with both arms at new park poses chosen to stand out of the camera's view, depth reaches every 5 mm cell of the placement zone: Gate A's camera check, ray cast on the arms' CAD meshes (run `20261202-161451-A-camera-placement`). No fold motion comes within 90 mm of the platform's reserved volume. These clearances, and the park poses, are for the stock gripper jaws; the new jaws of Phase C re-run them. OpenCV SGBM on noise-free rendered pairs shows pixel locking. When the table sits half a pixel off a whole disparity, the plane residual reaches 2.13 mm RMS at HD2K, just over E1's bar for real captures, so the depth pipeline (Phase E1) starts with that risk known.

### 3.6 Rig

The rig is one manifest, `models/rig/rig.json`, and a native MJCF composed from it ([decision 021](../decisions/021-rig-and-task-package.md)): both arms at their placement on static bases, the work surface (the template's printed area), a placeholder for the camera post, and the ZED Mini with its cameras. Contacts use elliptic friction cones, and every pair of an arm's own bodies and each base with the world is excluded. With the jaw pressed on the table a yawed arm then moves like the same arm at the origin to 8.9e-16 rad, against 1.6e-4 rad with MuJoCo's default pyramidal cones, and the park poses hold to 1.75e-3 rad after 3 s with no contact (test output of `tests/test_rig_model.py`, quoted in decision 021; not registered runs). The first two-arm motion lifts both hem corners, carries them to the collar line and parks again. Its plan keeps the arms at least 40.0 mm apart, and on the model's servos joint tracking stays within 0.072 rad; but the servos sag under the arms' weight, so both fixed jaws touch the table where they let go (2,600 of 2,709 step-contacts, at most 0.126 mm deep), which the safety gate S3 forbids for a pinch (run `20261202-204552-A-two-arm-motion`). The executor (Phase D) must keep a larger table margin or correct for the sag.

### 3.7 Perception

The policy sees a top-down grid of 5 mm cells over the placement zone (0.84 × 0.68 m, 168 × 136 cells) with two channels, a cloth mask and the height above the table ([decision 034](../decisions/034-depth-pipeline.md)). The real camera and the simulator share one pipeline from the stereo pair on.

**From the pair to the grid.**
- *Rectification.* The ZED Mini's raw side-by-side frames are rectified with the unit's factory calibration file, as Stereolabs' own OpenCV path does it [@stereolabscalibfile; @stereolabscalibdocs; @zedopencapture; @stereolabsbaselinesign].
- *Matching.* OpenCV's SGBM matches the grid's crop of the image. Plain SGBM is pixel-locked on our renders (section 3.5). So the frozen matcher averages four passes with the right image shifted by quarter pixels, in `MODE_HH`, OpenCV's full two-pass variant of SGBM.
- *Grid.* Depth is reprojected with the camera pose. Each cell takes the median height of its cloth pixels, and holes inside the mask are filled from neighbours and flagged.
- *Mask.* In simulation the mask comes from the render.

**Choosing the matcher.** The matcher was chosen among 20 variants by a rule fixed beforehand, on stereo pairs rendered natively from the rig: the CAD arms parked, randomized table and shirt appearance, lighting, sensor noise and a camera pose varied by ±10 mm / ±1°. The pipeline is given each rendered pose, so every result below assumes a perfect extrinsic calibration. The cloth states come from the training cloth's logged folds. It was evaluated on 50 other training seeds (run `20261204-095418-E-depth-eval`).

**Results on rendered pairs.**
- *The 10 mm step.* Every capture meets E1's ±2 mm bar.
- *The empty table.* The plane residual over the fold region meets 2 mm RMS on 41 of 50 tables, with a median of 0.61 mm. The worst misses are on nearly plain tables (up to 12.7 mm); on textured tables the misses stay under 2.5 mm.
- *Cloth heights.* The grid's error is 2.75 mm on flat shirts and 6.72 mm on folded ones (mean absolute). It grows from 2.5 mm over one layer to 6.1 mm over nine or more, and is 2.4–3.2 times larger on a perfectly solid shirt than on the most textured shirt of the range.
- *Time.* A capture takes 0.62 s on the M5 Pro (run `20261204-100311-E-depth-time`).

These are simulated pre-checks. E1's bars apply to real captures in the hardware phase, and spec 9's fallbacks remain open.

## 4. Method

TODO after Phases B and D: training cloth backend, garment generator, grasping by attachment, randomization, privileged expert, observation grid, action space, policies, DAgger.

Material priors (written; [026](../decisions/026-cloth-material-priors.md)). Until the hardware-phase fit, the cloth uses fetched cotton-jersey values. The areal density is 0.180 kg/m² (the blank's 5.3 oz/yd², [@gildan5000bsheet; @pencarriegd05b]). Bending rigidity comes from KES and data-driven cloth measurements [@ramaiahkes; @wang2011datadriven]; the latter's hinge coefficients become a continuum rigidity by a factor of 1/4, derived from the simulator's hinge energy [@arcsimphysics]. Stretch is constrained by the hang elongation of whole garments, and friction by garment tilt tests [@li2015folding; @dadgostar2026; @mercier1930]. Each range is the published spread widened to [0.7 × min, 1.3 × max]. In MuJoCo flex the bending rigidity is B = k μ t³ [@mujoco370usermesh]. Inside a sheet, k computed from the compiled operator is 1/8 on an equilateral mesh in every direction, where plate theory would give 1/6 at ν = 0. On MuJoCo's own grid it is 1/8 along an axis and 3/8 across the grid's diagonals. A simulated ASTM D1388 cantilever of a grid strip reads a cantilever-equivalent factor of 0.030–0.084 at 1–10 cells per bending length (0.046–0.089 with a half-mass tip, 0.0929 at 20 cells; runs `20261202-092240-B-cloth-mujoco-bending-check` and `20261202-104222-B-cloth-mujoco-bending-fine`). The discretized test makes it rise with resolution, toward the grid's free-strip value 1/10 rather than 1/8, because a narrow strip relaxes by twisting. Phase B calibrates the stiffness on its own garment mesh against the bending-length and two-point-hang fit targets.

Grasp check (proposed; [033](../decisions/033-gripper-sensor-candidates-and-protocol.md)). After every close and every lift, the executor asks whether the gripper holds nothing, one sheet or several. If the answer is wrong it retries 2 mm deeper or shallower, as Tirumala et al. did with a ReSkin fingertip [@tirumala2022singulatefull; @reskin2021]. The free answer comes from the gripper servo: its position and load after a force-limited close [@dfrobotst3215]. The candidates are an IR proximity sensor [@vcnl4040ds; @vcnl4040an], two time-of-flight sensors [@vl6180xds; @vl53l4cdds] and MLX90393 magnetometers [@mlx90393ds], either under a magnet in the pad (AnySkin style [@anyskin2024full]) or across the jaw gap from one. Each reading is simulated from a layer profile and from the force balance of compliant pads [@shoredurometerwiki]. Any cloth backend computes the profile from its mesh and the attachment grasp's caught vertices, at the moment the grasp chooses them: after the grasp gathers the cloth or lifts it, the simulated mesh no longer shows what lies between the pads. One consequence: with the cloth over the whole pad, a force-limited squeeze indents the pads the same for any number of layers, so only the jaw opening carries the count. Whether any sensor is bought is decided by a paired comparison of Tier-1 success, fixed before it runs (`experiments.md`, AB-sensor).

## 5. Experiments

Defined in advance in [`experiments.md`](experiments.md).

## 6. Results

TODO. Gate table with run IDs; ablations; sim against real.

## 7. Limitations

TODO. Kept honest: what was not verified, where sim and real disagree.

- Reach (Phase A, run `20261201-233049-A-arm-placement`, decision 007): the AM-ARM200 reaches top-down only 0.12–0.34 m from its base, so two arms cannot reach every fold keypoint of the smallest candidate T-shirt over the specified Tier-1 start distribution (best worst-case keypoint coverage 9.3%). Over that distribution (±8 cm, ±20°) the hem fold with one arm per corner reaches at most 0.3% of the starts at the placements the search found (reach maps) and 0% at every verified placement, for any grasp the study allowed, and no pair of legal base poses does better than 1.1% with grasps from above, or 1.9% with the scoop as well (reach maps, run `20261202-033609-A-placement-hem2-bound`); in a ±2 cm / ±5° zone it passes with pinches tilted down to 45° (exact IK, 100%). Connor then fixed the Tier-1 zone at ±2 cm / ±7.5° (decision 020). There, two arms beside the body, 0.72 m apart, reach every fold keypoint and the hem fold with one arm per corner on all 375 sampled starts, with pinches tilted down to 45° (exact IK; run `20261202-112528-A-arm-placement`). With top-down grasps alone they still never reach the collar. The pick-and-place pairs of both side folds (hem corner and shoulder) exist together on only 82.4% of the starts.
