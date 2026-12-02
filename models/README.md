# models

Rig URDF/MJCF (both arms, grippers, camera platform, work surface), servo profiles (left and right, IDs 1–7 on each bus) and the task package. Loaded by the `robot-sim` branch `feat/bimanual-fold`.

## Arms

| Path | What |
| --- | --- |
| `am-arm200-left/` | Left AM-ARM200: `am-arm200-left.urdf`, `assets/left_*.STL` (metres), Apache-2.0 `LICENSE` and `NOTICE`. Inertials: CAD values, a 30 g camera prior and the servos at their datasheet masses ([decision 003](../docs/decisions/003-arm-mass-and-actuator-priors.md)). |
| `am-arm200-right/` | Right AM-ARM200: a renamed copy of the left, with `right_*` names and byte-identical `right_*.STL` ([decision 002](../docs/decisions/002-right-arm-model.md)). `joint-check.txt` is the joint-by-joint check against the left. |
| `profiles/am-arm200-{left,right}.profile.json` | Servo profiles (robot-sim schema v2): IDs 1–7 on each arm's own bus, signs from the built left arm (a prior for the second arm), placeholder zero offsets (`calibrated: false`), force ranges = datasheet stall × bridge cap 0.6 ([decision 003](../docs/decisions/003-arm-mass-and-actuator-priors.md)). |
| `servos.json` | STS3215 and STS3095 priors (stall and rated torque, speed, mass, case size, gear ratio), each with its source; the bridge torque cap. |
| `servo-shells.txt` | The servo cases found in the CAD meshes, the joint each drives and their mass shortfall against the datasheets (decision 003 evidence). |
| `joint-limits.json` | Planning joint-limit priors (rad, unprefixed joint names, both arms) from a CAD self-collision and ground sweep, with every rejected stop onset recorded. Refined in the hardware phase. |
| `actuator-study.json` | Gravity load and tracking of the rig arm against robot-sim's bundled arm (decision 003 evidence). |
| `rig/placement.json` | Arm base poses, the shirt size and nominal pose, the Tier-1 zone, the base footprint with its mounting holes, and the reachability numbers from the placement study (`python -m training.studies.placement.study`, [decision 007](../docs/decisions/007-arm-placement.md)). Feeds `hardware/template/`. |

The arm files are generated, never hand-edited. They come from robot-sim's bundled `public/models/am-arm200/` at `00447662`, which is left unchanged there because it feeds frozen tests:

```sh
python -m tools.build_arm_models          # regenerate URDFs, STLs and profiles
python -m tools.build_arm_models --check  # verify the committed files
python -m tools.check_arm_pair --write    # regenerate am-arm200-right/joint-check.txt
python -m tools.servo_shells --write      # regenerate servo-shells.txt
python -m tools.joint_limit_sweep         # joint-limits.json + registry line
python -m tools.actuator_study            # actuator-study.json + registry line
python -m tools.validate_profiles_ts      # run robot-sim's own profile parser on profiles/
python -m pytest                          # all tests (robot-sim-dependent ones skip if absent)
```

Native loading: `tools.arm_model.compile_arm(side, "box")` compiles a URDF the way Simulo's worker does (mesh → bounding box). `"hull"` keeps convex-hull meshes. MuJoCo's STL decoder refuses `wrist_yaw.STL` (252,292 faces, over its 200,000 limit), so raw `MjModel.from_xml_path` on these URDFs fails.

Note: q = 0 (the profiles' `homeQpos`) puts the elbow at its fully folded (flexion) stop: the shoulder–elbow–wrist angle is 16.8° at q = 0 and grows with q (45.5° at 0.5 rad, 171° at 3.0 rad), so positive elbow values unfold the arm. q = 0 is outside the elbow planning limit, so park poses must unfold the elbow to at least 0.093 rad.

Note: the CAD export puts the gripper servo in the `wrist_yaw` link, although it rides on `Fixed_Jaw` (`servo-shells.txt`). The URDFs keep that assignment, so in a rendered arm the servo stays still when the wrist rolls. The joint-limit sweep moves it for its collision checks; the mass effect is under 0.2% of stall (decision 003).

What the arm models do **not** settle yet (UNVERIFIED until the hardware phase):
- whether the built arm carries the optional wrist USB camera (modelled at a 30 g prior);
- real link masses: the CAD plastic is volume × 1 g/cm³ (printed parts are lighter), and the servos are at their datasheet masses added over their CAD case shells. That shortfall is a lower bound by up to about 18 g per STS3095;
- the arm's load bound: up to 0.30 of stall on the lift from gravity alone inside the planning limits with datasheet servo masses, against 0.20 with the CAD servo shells (`actuator-study.json`). Gate C and S3 work should not take 0.20 as the bound;
- the 12 V STS3095 datasheet values and gear ratio;
- the second arm's joint signs and every zero offset;
- cable-routing limits on joint travel.
