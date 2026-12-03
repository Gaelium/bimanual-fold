# training

Expert planner, simulated data generation, policy training (PyTorch on MPS), ONNX export and evaluation. Simulation data only; real data never trains the policy.

## Modules

| Path | What |
| --- | --- |
| `seeds.py` | Training-seed guard: `training_seed()` rejects every seed outside the training range of `experiments/heldout_seeds.json` (by range, so derived seeds are covered) and anything that is not an integer; `training_rng()` returns a PCG64 generator for a guarded seed (decision 001). |
| `garment/flat_shirt.py` | Parametric flat T-shirt in the shirt frame (origin at the body centre, +y to the collar): outline, labelled keypoints, the three-step fold (pick candidates, place points, `fold_map`) and the target rectangle; size candidates from `garment/size_priors.json` (fetched, cited blank-tee size charts) with ±10% size sampling ([decision 005](../docs/decisions/005-target-shirt-and-tier1-zone.md)). |
| `garment/tier1.py` | Tier-1 start distribution (±2 cm, ±7.5°, [decision 020](../docs/decisions/020-connor-answers-gate-a.md), which replaced spec 1's ±8 cm, ±20°; collar away from the arms by default) in the zone frame, and the zone the starts sweep. |
| `garment/mesh.py` | Sewn 3-D T-shirt mesh: front and back panels laid flat and stacked (back 2 mm above the table, front 5 mm above the back), sharing vertices along the eight seams, open at the hem, sleeves and collar; about 1,500 vertices at any size; keypoint vertices named as in `flat_shirt`, with back-panel twins; topology and quality stats ([decision 027](../docs/decisions/027-garment-mesh-generator.md)). |
| `garment/perturb.py` | Initial-state perturbations as geometric pre-deformations: wrinkle ridges (near-isometric) and one sleeve or hem corner folded under. |
| `garment/randomize.py` | Seeded sampler (training-range seeds only): size ×0.9–1.1 (the same draw as `tier1`), proportions, wrinkles and a tuck from `garment/garment_randomization.json` (priors, UNVERIFIED); CLI writes one mesh's JSON and MJCF. |
| `garment/export.py` | Plain-JSON mesh format, the MuJoCo MJCF `<flexcomp>` (rest shape; append at the end of `<worldbody>`), `set_initial_state` (initial state into qpos), tiled tables, and a settle smoke check. |
| `garment/mesh_study.py` | The garment mesh study (registry line): counts, quality, strain, start contacts, 0.5 s settle smoke. |
| `cloth/scene.py` | Native MuJoCo 3.7.0 flex scene for the training cloth ([decision 028](../docs/decisions/028-flex-scene-configuration.md)): a table box, decision 027's garment as a 2-D flex shell with decision 026's priors, a sphere on every flex vertex for table and layer contacts (MuJoCo's 50-contacts-per-pair cap never binds), two floating grippers (mocap TCP frames with the stock jaw boxes, visual only) and inactive `connect` slots for attachment. `SceneConfig` holds every setting. |
| `cloth/bending.py` | Repairs to MuJoCo 3.7.0's 2-D bending on the garment: the stencil-order fix (decision 026's finding; permutes K and negates the curved-reference term) and zeroed bending on the seam edges, with a rest-force check. |
| `cloth/priors.py` | Snapshot of decision 026's material priors (`models/cloth/material_priors.json`, checked by a test), the bending-to-young mapping, and the flex's shell thickness (0.919 mm, a free knob in bend-only mode, kept at the value decision 028's runs compiled). |
| `cloth/grasp.py` | Grasping by attachment (spec 6): vertices inside the stock jaw volume at closing attach (connect equalities re-targeted at run time, or kinematic writes); closing gathers them into the gap; release detaches; miss and slip rates. |
| `cloth/scripted_fold.py` | Scripted three-step fold with two floating grippers (side folds: sleeve tip and hem corner; hem fold: both strip corners to the collar line) along fold arcs, and the seeded Tier-1 episode runner (decision 020's zone, decision 027's randomization). A precursor of Phase D's expert. |
| `cloth/layering.py` | Gate B layering test: vertices inside another layer (shell overlap below one fabric thickness, or an end of an edge that pierces a triangle). |
| `cloth/sweep.py` | The flex feasibility sweeps (screen, full, grid, final) on `--processes` worker processes (default 10, at most 10: the memory rule since the crash of 2 Dec 2026; the runs before it used 14), with registry lines; episodes per hour are estimated at the run's own process count; `--layering-also-tau` reports layering at extra thresholds next to the default. |
| `cloth/probes.py` | Single-process probes behind decision 028's contact softness, cloth–cloth friction, Newton and bending rest-force choices, with a registry line. |
| `cloth/render.py` | Native renders (top and 3/4 views, H.264) of one scripted fold: the "first simulated fold" milestone. Frames stream to disk one at a time. |
| `eval/fold_metric.py` | Spec 1's sim success metric from cloth vertices: footprint IoU with the target rectangle in the starting frame, area ratio to the flat footprint, vertices off the table, step count. |
| `kinematics/rig.py` | Native MuJoCo composition of one or two arms on a table with `MjSpec.attach` (analysis only; Simulo's composer is the rig's source of truth). |
| `kinematics/ik.py` | Deterministic damped-least-squares IK for one arm by name prefix, with frozen constants that a TypeScript twin must reproduce ([decision 006](../docs/decisions/006-ik-and-collision-algorithm.md)). |
| `kinematics/grasp.py` | Gripper axes from the URDF (approach +z, closing +x, hinge −y of `Fixed_Jaw`), TCP, the top-down and scoop grasp frames at a commanded yaw, and `tcp_height_for_fin()` (the TCP height that puts the fin's lowest point at a given height). |
| `kinematics/collision.py` | Arm–arm and arm–table checks (exact box–box and plane distances; margins 10 mm and 5 mm; an allowed scoop fingertip may go at most 3 mm into the table), and a joint-space trajectory check sampled so that no geom moves more than 10 mm between samples. Every call sets every arm. |
| `kinematics/ik_study.py` | The IK round-trip, reach-profile and tuning studies (registry lines). |
| `task_package.py` | Builds `models/task/tier1_fold.json` (the Tier-1 fold task package) from the code and files that define each value (`--check` fails if the committed file is stale) and loads it: `tier1_config()`, `metric_params()`, `table_bounds()`, `target_params()`, `heldout_seeds(name)` ([decision 021](../docs/decisions/021-rig-and-task-package.md)). |
| `studies/two_arm_motion/plan.py` | The scripted first two-arm motion on the rig (park → hem corners → collar line → park, both arms at once): liftable `from_above` grasps by decision 006's IK, Cartesian carries, a deterministic pair selection and a whole-motion check (sweep-bounded arm–arm and arm–table, CAD self-collision, camera-platform clearance) ([decision 021](../docs/decisions/021-rig-and-task-package.md)). |
| `studies/two_arm_motion/simulate.py` | Minimum-jerk timing at a 1.0 rad/s joint-speed cap and the simulation on `models/rig/rig.xml`'s position servos: tracking error per joint, TCP error, contacts by kind with force, actuator force over range, the state at 30 fps. |
| `studies/two_arm_motion/run.py` | The "first two-arm motion" milestone: plan, simulate, render the ZED Mini left camera and a 3/4 view (raw PNG frames and MP4s, curated clips and stills), manifest rows and a registry line. |
| `studies/gate_a/` | Gate A's registered runs at the robot-sim pin (records item, decisions 022–025): `native-replay` records the rig arms' scripted hem-fold-in-the-air motion with robot-sim's WASM recorder (`rigid-multi --scene`) and replays it with robot-sim's native runner (T1 tolerance 1e-6), after checking the path robot-sim's `TrajectoryRunner` commands with decision 006's sweep-bounded check; `round-trip` runs robot-sim's multi-robot save / reload / export / re-import tests; `e2e --spec bimanual-plan` or `bimanual-rig-example` runs robot-sim's Playwright spec on a port ≥ 5300 with video and stills. `existing-tests` checks Gate A bullet 1 against the baseline ledger: no existing test, fixture or protected file changed since `0044766`, the full Vitest, worker, training and chromium e2e suites pass, and the S4 gates and the AM-ARM200 golden run print their frozen values. Each writes a registry line, raw output in `../bimanual-fold-raw/runs/<run_id>/` and, for e2e, manifest rows and curated clips. |
| `studies/cloth_priors/priors.py` | Builds `models/cloth/material_priors.json` from cited cloth values (`--check` fails if the committed file is stale) ([decision 026](../docs/decisions/026-cloth-material-priors.md)). |
| `studies/cloth_priors/mujoco_bending.py` | Simulated ASTM D1388 cantilever in MuJoCo 3.7.0 flex: the cantilever-equivalent factor k in B = k μ t³ per bending length in mesh cells, with flexcomp's equal vertex masses and with a half-mass tip (registry line; `--supersedes`); `--fine` runs the 20-cells-per-bending-length strip (`FINE_CONFIG`, its own registry line). |
| `studies/cloth_priors/mujoco_flex_operator.py` | MuJoCo 3.7.0 flex bending inside a sheet: the plate bending tensor (interior factor k by direction) from the compiled `flex_bending` for flexcomp's grid, an alternating-diagonal grid and an equilateral lattice; finds and fixes the bending matrices MuJoCo 3.7.0 applies with two vertices swapped (`misordered_edges`, `fix_stencil_order`: idempotent, one 2-D flex per model); `--garment` checks decision 027's front panel ([decision 026](../docs/decisions/026-cloth-material-priors.md)). |
| `studies/cloth_priors/arcsim_hinge.py` | Derives and checks B = k/4 between Wang et al.'s / ARCSim's hinge coefficient and a continuum bending rigidity, by summing ARCSim's hinge energy over meshes wrapped on a cylinder ([decision 026](../docs/decisions/026-cloth-material-priors.md)). |

```sh
python -m pytest tests/test_flat_shirt.py tests/test_tier1_start.py tests/test_ik.py tests/test_grasp_frames.py tests/test_collision.py
python -m pytest tests/test_garment_mesh.py tests/test_garment_randomize.py tests/test_garment_export.py
python -m pytest tests/test_rig_model.py tests/test_task_package.py tests/test_two_arm_motion.py tests/test_gate_a.py
python -m pytest tests/test_cloth_scene.py tests/test_cloth_grasp.py tests/test_cloth_layering.py tests/test_cloth_episode.py tests/test_fold_metric.py tests/test_cloth_sweep.py tests/test_cloth_probes.py tests/test_cloth_render.py tests/test_flex_figures.py
python -m training.cloth.sweep screen --processes 10      # flex candidates x 4 seeds -> runs/<run_id>/, registry line (at most 10 processes)
python -m training.cloth.sweep full --processes 10 --configs base,...   # chosen candidates x 50 seeds
python -m training.cloth.sweep grid --processes 10 --configs A,B,...  # candidates on the full run's 50 seeds (default: every candidate)
python -m training.cloth.probes                           # single-process contact, friction, Newton and rest-force probes
MUJOCO_GL=cgl python -m training.cloth.render --seed N    # first simulated fold: raw frames, MP4s, media/clips
MUJOCO_GL=cgl python -m training.studies.two_arm_motion.run   # first two-arm motion on the rig: raw frames, MP4s, media/clips
ROBOT_SIM_DIR=<clean robot-sim at the pin> python -m training.studies.gate_a native-replay   # also round-trip, e2e --spec bimanual-plan, existing-tests (under heavylock)
python -m training.task_package --check                   # the task package is up to date
python -m training.garment.randomize --seed 7 --out /tmp/shirt7   # one shirt: mesh.json + flex.xml
python -m training.garment.mesh_study                     # garment mesh study -> runs/<run_id>/, registry line
python -m training.kinematics.ik_study                    # IK round trip -> runs/<run_id>/, registry line
python -m training.kinematics.ik_study --reach-profile    # top-down / scoop reach along one arm's axis
python -m training.kinematics.ik_study --tuning           # the sweep behind the frozen IK constants
```
