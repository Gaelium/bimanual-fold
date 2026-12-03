# models/rig

The rig: both AM-ARM200 arms at their final base poses, the work surface, the camera platform placeholder and the ZED Mini, as a manifest (`rig.json`) and a native MuJoCo model (`rig.xml`) built from it ([decision 021](../../docs/decisions/021-rig-and-task-package.md)). The study outputs it is built from sit beside it.

| File | What | Made by |
| --- | --- | --- |
| `rig.json` | The rig manifest (schema below), for robot-sim's N-robot composer and every native tool | `python -m tools.build_rig` |
| `rig.xml` | Native MJCF of the same scene: `tools.rig_model.compose(rig.json)` written by `MjSpec.to_xml`. Loads with `mujoco.MjModel.from_xml_path` (MuJoCo 3.7.0); meshes are not needed, because the arms collide as Simulo's bounding boxes | `python -m tools.build_rig` |
| `placement.json` | Base poses, shirt, Tier-1 zone ([decision 007](../../docs/decisions/007-arm-placement.md), zone from [020](../../docs/decisions/020-connor-answers-gate-a.md)) | `python -m training.studies.placement.study` |
| `park_poses.json` | Both arms' park poses ([decision 008](../../docs/decisions/008-camera-placement-and-park-poses.md)) | `python -m training.studies.camera.study` |
| `camera.json` | ZED Mini pose, prior intrinsics, body, platform keep-out ([decision 008](../../docs/decisions/008-camera-placement-and-park-poses.md)) | `python -m training.studies.camera.study` |

`python -m tools.build_rig --check` fails if either generated file differs from a fresh build; `tests/test_rig_model.py` runs it.

```python
from tools import rig_model
model = rig_model.load_rig()              # rig.xml
model = rig_model.load_rig_with_cad()     # plus the arms' CAD meshes as visual-only geoms (renders)
spec = rig_model.compose(rig_model.load_manifest())  # the same model from rig.json alone
```

## What the native model contains

- **Arms.** Each URDF compiled the way Simulo's worker compiles it (every mesh becomes its axis-aligned bounding box, `balanceinertia`), with the actuator recipe of `tools.actuator_study.actuated_spec`: one position servo per joint with the profile's `kp`, `dampratio` 1, force range = stall × 0.6 ([decision 003](../../docs/decisions/003-arm-mass-and-actuator-priors.md)), armature 0.1, frictionloss 0.1, control range ±3.14 rad. Names carry the `left_` / `right_` prefix. Stock jaws until Phase C. The base is static (no joint) at the manifest's `basePosition` and `baseQuaternion`.
- **Work surface.** A 30 mm box whose top is z = 0 and whose extent is the placement template's printed area (`hardware/template`): x −0.471 … 0.474 m, y −0.366 … 0.880 m. The real table's size and thickness are UNVERIFIED.
- **Camera platform placeholder.** Decision 008's reserved post and boom at full size, the clamp (the part of the `camera_and_clamp` box behind the camera body), all colliding, plus a 1 mm visual-only footprint plate. Grey, named `platform_placeholder_*`: Phase C designs the real stand inside this volume.
- **ZED Mini.** Its body (124.5 × 30.5 × 26.5 mm, 62.9 g, datasheet) as a static body `zed_mini`, and two cameras `zed_left` and `zed_right` at the lens optical centres with the HD2K prior intrinsics (fx = fy = 1492 px, centred principal point, 2 µm pixels). Both are priors until the hardware phase.
- **Contacts.** Elliptic friction cones. Every pair of one arm's own bodies is excluded, and each base is excluded from the world. The arms collide with each other, the work surface, the platform placeholder and the ZED body.
- **Keyframe** `park`: both arms at `park_poses.json` (qpos and ctrl). At park there is no contact and the pose holds (tests).

## rig.json schema (`format: "bimanual-fold-rig/1"`)

Units are metres and radians unless a key ends in `Deg` or `_deg`. Quaternions are MuJoCo's `[w, x, y, z]`. Box `size` is half-extents, as robot-sim's `ScenePrimitive.size`. The world frame is `placement.json`'s zone frame: origin at the nominal shirt centre on the table top, +x from the left base toward the right base, +y toward the collar, z up.

| Key | Type | Meaning |
| --- | --- | --- |
| `format` | string | `bimanual-fold-rig/1`. A reader refuses any other value. |
| `status`, `decision`, `generated_by`, `schema`, `native_model` | string | Provenance: what is a prior, the decision record, the command that writes the file, this README, `rig.xml`. |
| `modelName` | string | MJCF model name. |
| `frame`, `conventions` | string / object | The world frame and units, as above. |
| `sources` | object | `placement`, `park_poses`, `camera`: `{path, run_id, sha256}` of the files the manifest was built from. `arm_models`: the robot-sim commit the arm files come from (`robot_sim.lock.json`). `composer`: the robot-sim commit, files and package format the manifest targets. |
| `physics` | object | `timestep`, `gravity`, `cone` (`elliptic` / `pyramidal`), `integrator`, `solver`, `iterations`, and a `note` saying which values robot-sim's composed scene uses today. |
| `visual` | object | Offscreen buffer (`offwidth`, `offheight`) and clip planes (`znear`, `zfar`). |
| `robots[]` | array | One entry per arm: `id` (`left` / `right`), `name`, `urdf`, `meshDir`, `servoProfile` (repo-relative file paths), `basePosition` [x, y, z], `baseQuaternion` [w, x, y, z], `baseYawDeg` (the same yaw, for readers), `fixedBase` (always true), `namePrefix` (the prefix every body, joint and actuator name of the arm carries: the URDF's own names already start with it, so a reader adds nothing), `joints` (prefixed, qpos order: six arm joints then the gripper), `gripper`, `collision` (notes), `rgba`. The pose and base field names are those of robot-sim's exported training package `robots.json`; `urdf` and `meshDir` as file paths follow its `robot-sim-rigid-multi/1` recording file. They are **not** robot-sim's in-app `RobotInstance` fields: see "Mapping onto robot-sim" below. |
| `staticObjects[]` | array | Boxes fixed in the world: `id` (geom name), `name`, `role` (`work_surface`, `platform_placeholder`, `camera`), `shape` (`box` only), `size`, `position`, `quaternion`, `rgba`, `mass`, `collides`, `status`. Optional: `body` (put the geom in a static body of that name, with `mass`), `top_z_m` and `bounds_xy_m` (work surface: xmin, xmax, ymin, ymax). |
| `cameras[]` | array | `name`, `parent` (`world`), `position` (optical centre), `quaternion` (MuJoCo camera frame: looks along −z, y up), `R_world_from_camera_opencv` (OpenCV axes: x right, y down, z forward), `resolution` (ZED mode), `fps`, `intrinsics` {`width`, `height`, `fx`, `fy`, `cx`, `cy` (pixels, OpenCV: `cx` counts from the centre of pixel 0), `pixel_m`, `status`}, `fovy_deg`, `conventions`. |
| `keyframes[]` | array | `name`, `source`, `joints` (the prefixed joint names, qpos order), `qpos`, `ctrl` (one value per joint), `note`. |
| `contacts` | object | `self_collision` (false: no contact between one arm's own bodies), `exclude` ([body1, body2] pairs, every one written into the model), `rules` (why). |
| `simulo` | object | How a Simulo scene built from this manifest differs from `rig.xml` today: `base` (free joint + weld vs static), `supported_by_the_composer_at_commit`, `not_yet_supported`, `robot_instance_mapping` (each `robots[]` field and what it becomes in `RobotInstance`), `note`. |

How a reader builds the scene: compile each robot's URDF (its names already carry `namePrefix`), attach it at `basePosition` / `baseQuaternion`, add the servo actuators from `servoProfile`, add each static object as a box geom (or a static body with the geom when `body` is set), add each camera, set the `physics` options and every `contacts.exclude` pair, and add the keyframes. `tools.rig_model.compose` is the reference implementation; MuJoCo camera intrinsics follow from `intrinsics` as `sensorsize = (width, height) × pixel_m`, `focalpixel = (fx, fy)` and `principalpixel = ((width − 1) / 2 − cx, (height − 1) / 2 − cy)` (MuJoCo's principal offset has the opposite sign to the image shift; `tests/test_rig_model.py` renders a marker to check it).

## Mapping onto robot-sim

Checked against robot-sim `96c3535` (`sources.composer`). The manifest borrows names from robot-sim's files, not from its in-app types, so robot-sim's `RobotInstance` (`src/types/project.ts`) cannot read `rig.json` as it is. A rig loader maps each robot entry (also in `rig.json` as `simulo.robot_instance_mapping`):

| `rig.json` `robots[]` | robot-sim `RobotInstance` |
| --- | --- |
| `id`, `name` | `id`, `name` |
| `urdf` (path to the file) | `urdf` (the raw URDF XML): read the file |
| `meshDir` (path to a folder of STLs) | `assets` (mesh file name to bytes): read the folder |
| `basePosition` | `position` |
| `baseQuaternion` | `quaternion` (both MuJoCo order) |
| `fixedBase` | `fixedBase` |
| `servoProfile` (path to a robot-sim `profile.json`-format file) | `actuatorConfig` and `servoProfile` (the parsed objects) |
| `namePrefix` | none: the URDF's names already carry it. robot-sim's `robots.json` `namePrefix` is different: `<robot id>/` on the names Simulo's loader injects |
| `joints`, `baseYawDeg`, `gripper`, `collision`, `rgba` | none (for this repo's readers) |

Where the names come from: `basePosition`, `baseQuaternion`, `fixedBase` and `namePrefix` are the keys of the exported training package's `robots.json` (format `robot-sim-robots/1`, `src/export/training/generateTrainingPackage.ts`, read by `training/runner/package_io.py`); `urdf` and `meshDir` as file paths are those of the `robot-sim-rigid-multi/1` recording file (`training/cloth-headless/src/rigidMulti.ts`), which names the pose `position` / `quaternion` and the profile path `profile`. `staticObjects[]` boxes do match `ScenePrimitive` (`src/types/environment.ts`): `id`, `name`, `shape`, `size` (half-extents), `position`, `quaternion`, `rgba`, `mass`.
