# training

Expert planner, simulated data generation, policy training (PyTorch on MPS), ONNX export and evaluation. Simulation data only; real data never trains the policy.

## Modules

| Path | What |
| --- | --- |
| `seeds.py` | Training-seed guard: `training_seed()` rejects every seed outside the training range of `experiments/heldout_seeds.json` (by range, so derived seeds are covered) and anything that is not an integer; `training_rng()` returns a PCG64 generator for a guarded seed (decision 001). |
| `garment/flat_shirt.py` | Parametric flat T-shirt in the shirt frame (origin at the body centre, +y to the collar): outline, labelled keypoints, the three-step fold (pick candidates, place points, `fold_map`) and the target rectangle; size candidates from `garment/size_priors.json` (fetched, cited blank-tee size charts) with ±10% size sampling ([decision 005](../docs/decisions/005-target-shirt-and-tier1-zone.md)). |
| `garment/tier1.py` | Tier-1 start distribution (±8 cm, ±20°, collar away from the arms by default) in the zone frame, and the zone the starts sweep. |
| `kinematics/rig.py` | Native MuJoCo composition of one or two arms on a table with `MjSpec.attach` (analysis only; Simulo's composer is the rig's source of truth). |
| `kinematics/ik.py` | Deterministic damped-least-squares IK for one arm by name prefix, with frozen constants that a TypeScript twin must reproduce ([decision 006](../docs/decisions/006-ik-and-collision-algorithm.md)). |
| `kinematics/grasp.py` | Gripper axes from the URDF (approach +z, closing +x, hinge −y of `Fixed_Jaw`), TCP, the top-down and scoop grasp frames at a commanded yaw, and `tcp_height_for_fin()` (the TCP height that puts the fin's lowest point at a given height). |
| `kinematics/collision.py` | Arm–arm and arm–table checks (exact box–box and plane distances; margins 10 mm and 5 mm; an allowed scoop fingertip may go at most 3 mm into the table), and a joint-space trajectory check sampled so that no geom moves more than 10 mm between samples. Every call sets every arm. |
| `kinematics/ik_study.py` | The IK round-trip, reach-profile and tuning studies (registry lines). |
| `studies/cloth_priors/priors.py` | Builds `models/cloth/material_priors.json` from cited cloth values (`--check` fails if the committed file is stale) ([decision 026](../docs/decisions/026-cloth-material-priors.md)). |
| `studies/cloth_priors/mujoco_bending.py` | Simulated ASTM D1388 cantilever in MuJoCo 3.7.0 flex: the factor k in B = k μ t³ per bending length in mesh cells (registry line). |

```sh
python -m pytest tests/test_flat_shirt.py tests/test_tier1_start.py tests/test_ik.py tests/test_grasp_frames.py tests/test_collision.py
python -m training.kinematics.ik_study                    # IK round trip -> runs/<run_id>/, registry line
python -m training.kinematics.ik_study --reach-profile    # top-down / scoop reach along one arm's axis
python -m training.kinematics.ik_study --tuning           # the sweep behind the frozen IK constants
```
