# Camera placement study

Spec 5.5 and Gate A's camera check. [Decision 008](../decisions/008-camera-placement-and-park-poses.md) records the choices; this report gives the method and every number. All numbers come from run `20261202-161451-A-camera-placement` (code at `dfade77`, robot-sim `0044766`, tag `run/20261202-161451-A-camera-placement`) unless marked otherwise.

**Verdict: Gate A's camera check PASSES.** From the chosen pose, with both arms at the new park poses, stereo depth is available on **100%** of the placement zone: 16,369 of 16,369 cells of 5 mm, ray-cast past the arms' CAD meshes. The camera is a ZED Mini on a fixed platform, its optical centres **0.94 m** above the table, looking straight down over the shirt, at **HD2K** (2208 × 1242, 15 fps). The fold area (the zone plus 20 mm) stays fully covered at all 65 poses of a ±10 mm / ±1° mounting tolerance. The arms park upright beside their bases, out of the camera's view; the placement study's park poses would have hidden 41 cells of the fold area, one of them inside the zone. No fold motion comes within 90 mm of the platform's reserved volume. `models/rig/camera.json` and `models/rig/park_poses.json` hold the result, and the paper template now prints the platform's footprint.

**Risk for E1.** OpenCV's SGBM, run on noise-free rendered pairs, misses E1's plane bar at every resolution when the table's disparity is half a pixel off a whole number. At HD2K it misses by a hair: the worst plane residual is 2.13 mm RMS against the bar of 2 mm (section 4.3). The bar applies to real captures in the hardware phase, and E1 has its own fallback, so this is a risk to carry, not a failed gate.

## 1. Question

Spec 5.5: "Default: the ZED Mini on a fixed platform above the work surface, seeing the whole placement zone while both arms are parked. Choose its pose in sim for coverage, occlusion by the arms, depth accuracy at the working distance, and clearance from both arms' paths. A gripper mount stays allowed if the study shows it is better." Gate A (spec 5): "… and the camera covering the placement zone with both arms parked."

What the camera must deliver (spec 8): one capture per step with both arms parked out of view; the policy sees a top-down grid of ≤ 6 mm cells over the placement zone, with a cloth mask and the height above the table. Its depth must meet E1 on real captures (spec 9): an empty-table plane residual ≤ 2 mm RMS and a 10 mm step measured within ±2 mm.

The placement is decision 007's final one (run `20261202-112528-A-arm-placement`) on decision 020's zone: Tier-1 shirts of youth XS ×0.9–1.1, centre ±2 cm, yaw ±7.5°. Its park poses were chosen before any camera existed, and its camera keep-out was a placeholder.

## 2. ZED Mini priors

Every value below was read from a fetched page on 2 Dec 2026 and is a **prior**. The unit's factory calibration, looked up by its serial number in the hardware phase, replaces the intrinsics (spec 9, E1 and E3). `training/studies/camera/zed.py` holds the values with the URL and sha256 of each copy that was read, and `models/rig/camera.json` repeats them under `citations`. The spec's datasheet link (Mouser) answered an automated fetch with "Access to this page has been denied", and its technical-drawing link with "Page Not Found", every time they were tried. The Stereolabs copies below were read instead. After the 2 Dec crash every page was fetched again. All gave the same bytes except Intel's tuning guide, which is served dynamically. Its formula and the quoted sentences were unchanged, and `zed.py` records both hashes.

| Quantity | Value | Source |
| --- | --- | --- |
| Baseline | 63 mm | datasheet Rev1.4 ("Baseline 63mm (2.4")"); the 2019 datasheet gives the same |
| Depth range | 0.1–15 m (ideal 0.1–9 m) | datasheet Rev1.4 |
| Mass, size | 62.9 g; 124.5 × 30.5 × 26.5 mm | datasheet Rev1.4 and 2019 |
| Lens | rev2 (late 2022): 3.06 mm f/2.0, max FOV 102° × 57° × 118°, fisheye calibration model; original: 2.8 mm f/2.0, 90° × 60° × 100° | datasheet Rev1.4; Stereolabs, "Why are the lenses of my new ZED Mini different?"; 2019 datasheet |
| Focus distance | 1.45 m (fixed) | datasheet Rev1.4 |
| Resolutions (per eye; the stream is side by side) and frame rates | HD2K 2208 × 1242 at 15 fps; HD1080 1920 × 1080 at 15 or 30; HD720 1280 × 720 at 15, 30 or 60; WVGA 672 × 376 at 15, 30, 60 or 100 | Stereolabs, "What is the camera focal length and field of view?" (image resolution table); datasheet Rev1.4 lists the top rate of each |
| Pixel size | 2 µm sensor; HD2K and HD1080 crop it (2 µm), HD720 bins 2 × 2 (4 µm), WVGA 4 × 4 (8 µm) | same article |
| Typical rectified focal length (ZED Mini, 3.06 mm lens) | HD2K 1492 px, HD1080 1478, HD720 736, WVGA 367 | same article ("typical values for the rectified images. The exact values depend on the factory calibration of each unit") |
| Typical rectified FOV (H × V) | HD2K 73° × 46°, HD1080 66° × 40°, HD720 82° × 52°, WVGA 85° × 54° | same article |
| Principal point | image centre | **assumed** (no typical value is published) |
| Mounting | "Ø2 02x Mounting holes, Use M2X0.4, Max Length 2.3mm", called out on the top view (two holes 56 mm apart) and on the back view (screw pattern 116.7 × 18.1 mm) | datasheet Rev1.4 page 4 (technical drawings); which face is meant for mounting is **UNVERIFIED** |
| Depth accuracy of the ZED SDK's own matcher | < 1.0% at 2 m, < 1.8% at 4 m | datasheet Rev1.4; not SGBM, context only |

The article's FOV table follows from its focal lengths by fov = 2 atan(pixels / (2 f)) to within 0.5°, except HD2K's vertical value: 2 atan(621 / 1492) = 45.2°, not 46°. The study uses the focal lengths, and so the narrower 45.2°. Which lens Connor's unit has is **UNVERIFIED**. The study uses the rev2 values, whose field of view at HD2K is the narrower one and so the harder case for coverage. `camera.json`'s `focal_px_rev1_derived` (1400 px at HD2K) is 2.8 mm divided by the pixel pitch. It is a derived figure, and the article warns that such a figure is not a rectified value.

**Depth-error model.** For a rectified pair, z = f B / d, so a disparity error σd (px) gives a depth error σz = z² σd / (f B). Intel's RealSense tuning guide (["Tuning depth cameras for best performance"](https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance)) gives this formula ("Depth RMS error (mm) = Distance(mm)² × Subpixel / (focal length(pixels) × Baseline(mm))"). It also gives the σd ("Subpixel") values used here as priors:
- **0.05 px** ("For a well-textured target you can expect to see Subpixel < 0.1 and even approaching 0.05");
- **0.1 px** ("A well-calibrated camera should produce a Subpixel RMS error of less than 0.1");
- **0.2 px** ("if the RMS error is > ~0.2 pixels over the central ROI, then recalibration may be needed").

These figures describe Intel's matcher, not OpenCV's SGBM, so for SGBM they are **UNVERIFIED priors**. The study therefore also runs SGBM itself on rendered pairs (section 4.3). For a straight-down camera, depth along the optical axis is the drop in height, so the height error of a table point equals σz. For a pitched camera, σz is scaled by the vertical component of the viewing ray.

## 3. Method

Code: `training/studies/camera/`:
- `zed.py`: priors and the error model;
- `pose.py`: stereo pose and projection;
- `coverage.py`: regions, coverage and ray-cast occlusion;
- `platform.py`: the arm envelope and the keep-out boxes;
- `park.py`: park poses;
- `motions.py`: fold motions against the platform;
- `sgbm_sim.py`: SGBM on rendered pairs;
- `render.py`: the renders;
- `study.py`: the pipeline and the records.

Tests: `tests/test_camera_*.py`. One run, `python -m training.studies.camera.study`, writes everything. The frame is `placement.json`'s zone frame: origin at the nominal shirt centre on the table, +x from the left base to the right one, +y toward the collar, z up.

**Regions** (5 mm cells on the placement study's table grid; spec 8 asks for ≤ 6 mm):
- **ZONE** is Gate A's "placement zone": every table point a Tier-1 shirt can cover. That covers sizes ×0.9–1.1 (the ×1.1 shirt included), centre ±2 cm and yaw ±7.5° (decision 020). It is `geometry.shirt_keepout` with no clearance, the swept flat outline: 16,369 cells.
- **REGION** is the fold area: ZONE grown by 20 mm (made in Connor's place), for cloth that a fold or a slipped grasp moves past the flat outline. It has 18,490 cells and a bounding box of x −0.435 to +0.425 m, y −0.35 to +0.35 m. It uses the same 20 mm as the base keep-out, so REGION never reaches a base. All 16,500 pick and place points of the folds over the 375 zone samples lie inside REGION; 94 of them lie outside ZONE.

**Coverage.** A cell is *mask-covered* when two conditions hold:
- its centre projects inside the left image, less half the matcher block;
- the segment from the left optical centre to it hits nothing.

It is *depth-covered* when it is mask-covered and also:
- inside OpenCV SGBM's valid disparity region of the left image (`cv2.getValidDisparityROI` for the matcher's disparity range and a 5 px block);
- inside the right image;
- at a disparity inside the matcher's search range, which spans the table up to 10 cm above it, widened for the mounting tolerance;
- clear on the segment from the right optical centre too.

The occluders are both arms and the platform's keep-out boxes, except the camera's own box. The arms are modelled on their CAD meshes, or on their box colliders, which contain the meshes (a test checks every CAD vertex at random poses). Segments are cast with MuJoCo's `mj_multiRay`. Gate A's check is depth coverage of every ZONE cell from the nominal pose with both arms parked, on the CAD meshes.

**Arm envelope** (`platform.arm_envelope`). Decision 006's lever bound, applied to the box colliders, gives the distance from the shoulder-lift axis to any point of anything below it, at any joint angles. The base and the shoulder link turn only about the pan axis. Together these give guaranteed bounds on the highest point any part of an arm can reach (0.6966 m above the table) and on the largest radius from its pan axis (0.6064 m). Random configurations polished with Powell reach 0.6894 m and 0.5992 m, which shows how tight the bounds are. The arm model is the stock URDF's, gripper jaws included (`Fixed_Jaw`, `Moving_Jaw`). Spec 2 and 7 replace the jaws in Phase C, and jaws that reach further raise both bounds by up to the extra length (section 4.5).

**Camera sweep and choice.** Candidates: every resolution, with the optical centres 0.70–1.20 m above the table in 1 cm steps. The camera either looks straight down over the centre of REGION's bounding box, or is pitched 10°, 20° or 30° toward −y from the collar side. That gives 816 candidates. A candidate is feasible when all three hold:
1. *Clearance.* The camera-and-clamp box has its bottom at least 30 mm above the arms' guaranteed height, so no arm motion can reach it. The box is the camera body, plus 15 mm on each side and 60 mm above it for a clamp, from 5 mm in front of the lenses.
2. *Coverage.* Every REGION cell is depth-covered at the nominal pose **and** at the 64 corners of a mounting tolerance of ±10 mm on x, y and z and ±1° about x, y and z (both made in Connor's place). This is geometry only; the park poses handle the arms' occlusion.
3. *Accuracy.* The worst height error over REGION at the pessimistic 0.2 px prior is at most E1's 2 mm.

Among feasible candidates the study takes the smallest worst-case height error at the nominal 0.1 px prior. Ties go to the lower camera.

**Platform keep-out.** The stand gets a reserved volume made of four boxes:
- a table footprint 300 mm wide (x = ±150 mm) and 300 mm deep on the collar side. It starts where every point of it is at least the envelope's radius bound plus 30 mm from both pan axes, rounded up to a whole cm;
- a post (60 × 60 mm reserved), 50 mm inside the footprint's arm-side edge;
- a horizontal boom (60 × 60 mm reserved) from the post to the camera, on top of the camera box and above the arms' height bound;
- the camera and its clamp (the box from the sweep).

Each box is in `camera.json` (`platform_keepout.boxes`). Phase C designs the stand inside them (spec 7).

**Park poses** (`park.py`). For each arm the search draws 8,192 Halton joint vectors inside the planning limits (pan free), with the gripper at 0. A candidate passes when:
- (a) the shadow of each of its moving box colliders, cast onto the table from a set of optical centres, covers no cell of REGION grown by 10 mm. The set is both cameras at the nominal pose and at the 8 position corners of the tolerance. Then no segment from an optical centre to a REGION point can touch the arm;
- (b) every non-base box is ≥ 5 mm above the table (decision 006);
- (c) every joint's gravity torque (with decision 003's masses) is at most the servo's **rated** torque (`models/servos.json`: STS3095 22.5 kgf·cm, STS3215 10 kgf·cm);
- (d) it has no self-collision on the voxelized CAD meshes (the placement study's check);
- (e) it holds still in native MuJoCo with decision 003's actuators. The model follows `tools.actuator_study`'s Simulo recipe: a position actuator per joint with the profile's kp, damping ratio 1, force range stall × 0.6, armature and friction loss. Gravity is on and the table is a ground plane. Over 3 s at 2 ms, no actuator may saturate, nothing may touch the table, and joint speeds must stay below 1 mrad/s over the last second.

Survivors of (a)–(c) are ranked by their largest torque-to-rating ratio (the coolest hold first), then by the smallest horizontal reach. Tests (d) and (e) then run in that order until one candidate passes. The hold test leaves out contacts between an arm's own boxes, as decision 003's tracking study did. The URDF's bounding boxes of the wrist cluster overlap at every pose (24 mm between `wrist_yaw` and `Moving_Jaw` at q = 0). A variant with those contacts on, as MuJoCo's default contact filter would collide them, is reported beside it, at the park and at q = 0.

**Fold motions** (`motions.py`). The motions come from the placement study's verified IK (run `20261202-112528-A-arm-placement`, `verify_raw.json`, policy `from_above`, all 375 samples). For each arm and each fold pick-and-place pair it solved, the motion is the joint-space path park → above pick → pick → above pick → above place → place → above place → park, with the other arm parked. The hem fold with both arms at once (`hem2`) is one two-arm path. "Above" is the same grasp lifted 50, 30 or 15 mm (the first the IK reaches), else the grasp itself.

Every segment is sampled with decision 006's sweep bound: no geom point moves more than 10 mm between samples. Every sample is checked for:
- the distance from every arm box to every platform box, which must be ≥ 30 mm (exact below 50 mm, a lower bound above);
- the table (5 mm) and the other arm (10 mm), decision 006's rules.

Self-collision runs at every sample of the two segments that touch the park, on every 16th zone sample plus the nominal one. Those 25 samples span every offset, yaw and size. Elsewhere the placement study checked it at the endpoints.

**Depth accuracy per resolution.** Two checks:
1. The error prior over REGION at the chosen pose, per resolution, and each resolution's lowest covering height from the sweep.
2. OpenCV SGBM on rendered pairs (`sgbm_sim.py`). The scene is native MuJoCo: a seeded random multi-scale texture on the table (seed 7; 1 mm texels; 2, 6 and 20 mm blobs), with a 200 × 200 × 10 mm block at the origin textured the same way from seed 8. Both seeds are in the training range. The run's registry line lists seeds [0, 7] (0 is the envelope's) and leaves out 8; `study.run_seeds()` lists all three for later runs. It is rendered at 2× and area-averaged, so each pixel integrates its footprint. The left and right cameras use the prior intrinsics. Matching uses `cv2.StereoSGBM` with block 5, P1 = 8·25, P2 = 32·25, uniqueness 10 and speckle window 100.

There are two scores:
- *Plane residual:* the RMS distance of the table's 3-D points from their least-squares plane, away from the block and inside the zone's bounding box. E1's bar is ≤ 2 mm.
- *Step:* the median height of the inner 150 mm square of the block's top above that plane, minus 10 mm. E1's bar is ±2 mm.

Each resolution is scored in ten rows: at the chosen pose; at eight camera heights that move the table's disparity through one pixel in ⅛ px steps; and with the camera turned 1° about x (the mounting tolerance). The eight heights matter because a straight-down camera sees the whole table at one disparity, and SGBM's sub-pixel error depends on its fractional part. The 1° turn spreads the table over several disparities, as a real mount will. The worst of the ten rows is compared with E1. The renders have no sensor noise, blur, vignetting, rolling shutter or calibration error, and the texture is ideal. These rows show what the matcher itself does; they are not a prediction for real captures.

**Gripper mount, briefly.** For each arm, with the other parked, the study computes forward kinematics for 20,000 Halton joint vectors in the planning limits. The camera is taken to sit at the TCP, looking along the gripper's approach axis, which must meet the table inside REGION's bounding box. A pose is kept only with table and arm–arm clearance (decision 006) and no CAD self-collision. For each tilt limit (the axis within 10°, 30°, 45° or 60° of straight down) the study reports the highest such TCP and the HD2K coverage of REGION from there. There are no occluders, so this is an upper bound: the arm holding the camera is not counted.

## 4. Results

![Gate A camera coverage](camera/coverage.png)

*Figure 1 (`figures/camera_coverage.py`). The placement zone (dashed hull) and the fold area (dots: REGION cells with depth) from the chosen pose, both arms parked (box colliders in plan, hatched), the left image's footprint on the table (solid) and SGBM's valid region (dotted), and the platform's table footprint, post and boom.*

### 4.1 Gate A camera coverage: PASS

| Check (chosen pose, HD2K, 0.94 m) | Cells | Depth | Mask | Occluded (left / right) |
| --- | --- | --- | --- | --- |
| **ZONE, nominal pose, CAD meshes (Gate A)** | 16,369 | **100%** | 100% | 0 / 0 |
| REGION, nominal pose, CAD meshes | 18,490 | 100% | 100% | 0 / 0 |
| REGION, all 65 tolerance poses, box colliders | 18,490 | 100% (minimum) | 100% (minimum) | 0 (maximum) |
| REGION, the placement study's park poses | 18,490 | 99.778% | 99.789% | 39 / 39 |
| ZONE, the placement study's park poses | 16,369 | 99.994% | 99.994% | 1 / 1 |

No cell falls outside the image or SGBM's valid region; the closest REGION cell is 63 px inside it. At the table, one pixel spans at most 0.63 mm, so a 6 mm cell of the policy's grid spans at least 9.5 pixels.

Two independent checks on the render (section 4.7) agree. In the rendered left image's segmentation, every ZONE and REGION cell's pixel shows the table or the shirt (16,369 of 16,369 and 18,490 of 18,490; none outside the image); none shows an arm or the platform. The rendered depth of the 1,905,051 table pixels matches the ray–plane depth to 0.001 mm (max and RMS). These numbers are in the render's raw record, `../bimanual-fold-raw/camera/20261202-161451-A-camera-placement/render.json` (`segmentation`, `depth_check`), not in the run's `result.json`.

With the placement study's park poses, both arms reach into the fold area's view at their wrists: 41 REGION cells are hidden from at least one optical centre, one of them a ZONE cell, so Gate A would fail by one cell. The new park poses (section 4.4) hide none (Figure 2).

![Occlusion by the parked arms](camera/occlusion.png)

*Figure 2 (`figures/camera_occlusion.py`). REGION cells hidden from either optical centre by the parked arms (ray casting on the CAD meshes): the placement study's park poses (left) and this study's (right).*

### 4.2 Camera pose and resolution

Three of the 816 candidates are feasible: **HD2K, straight down, 0.94, 0.95 and 0.96 m**. The study takes 0.94 m, which has the smallest nominal error. The window is narrow on both sides:
- At 0.92–0.93 m the nominal pose covers REGION, but the first tolerance pose found short loses 0.07% of it (13 cells) at the image edge. The sweep stops at the first pose that falls short, so the worst pose may lose more.
- At 0.97 m the pessimistic prior reaches 2.002 mm, over E1's 2 mm.

Each other mode and pitch fails accuracy before it covers REGION under the tolerance. The table gives each one's lowest covering height (with the tolerance) and its worst height error over REGION at the pessimistic 0.2 px prior there:

| Mode | Straight down | 10° | 20° | 30° |
| --- | --- | --- | --- | --- |
| HD2K | **0.94 m, 1.88 mm** | 0.97 m, 2.16 mm | 0.94 m, 2.24 mm | 0.86 m, 2.14 mm |
| HD1080 | 1.08 m, 2.51 mm | 1.10 m, 2.78 mm | 1.06 m, 2.84 mm | 0.96 m, 2.65 mm |
| HD720 | 0.80 m, 2.76 mm | 0.83 m, 3.24 mm | 0.82 m, 3.51 mm | 0.75 m, 3.37 mm |
| WVGA | 0.77 m, 5.13 mm | 0.80 m, 6.04 mm | 0.79 m, 6.56 mm | 0.75 m, 6.75 mm |

Pitching the camera does not help. It shortens the boom, but the far edge of the image is further away and is seen at a slant, and both cost more accuracy than the shorter distance gains. HD1080 crops the sensor to a narrower field than HD2K, so it must hang higher. HD720 and WVGA see wider but have half and a quarter of the focal length in pixels.

**The pose** (`camera.json`). The camera's centre is at (−0.005, 0.000, 0.940) m and looks straight down, with image +x along table +x and image +y along table −y, toward the hem. The left optical centre is at x = −0.0365 m and the right one at +0.0265 m. The baseline runs along x, the base-to-base line, so the matcher's search runs across the shirt's width. The camera box's bottom is at 0.935 m, 238 mm above the arms' guaranteed height of 0.6966 m, so no arm motion of any kind can reach the camera.

**Resolution and frame rate: HD2K at 15 fps**, its only rate. The policy takes one capture per step with the arms parked (spec 8), so 15 fps costs nothing. The other modes at the chosen pose:
- HD1080 sees 99.33% of REGION with depth (its crop is narrower);
- HD720 sees all of it, but its pessimistic prior is 3.81 mm;
- WVGA's nominal prior alone is 3.82 mm.

That the Mac capture path (spec E1: zed-open-capture or OpenCV over UVC) streams HD2K is **UNVERIFIED** until the hardware phase. If it cannot, HD720 at this pose still covers all of REGION at the nominal pose (its tolerance poses were not checked), at about twice the expected error (section 4.3).

### 4.3 Depth accuracy per resolution, against E1

![Depth accuracy](camera/accuracy.png)

*Figure 3 (`figures/camera_accuracy.py`). Left: the prior's worst height error over REGION against height, straight down, at σd = 0.1 px (solid) and 0.2 px (dashed). The HD2K dashed line nearly coincides with the HD720 solid one, because HD720 has half HD2K's focal length. Dots mark each mode's lowest covering height; the grey band is where the camera box would be inside the arms' reach. Middle and right: OpenCV SGBM on noise-free rendered pairs. The table's fractional disparity is moved through one pixel by the camera height, and a separate point shows the camera turned 1° ("tilted").*

| Mode at the chosen pose | Prior σ, 0.05 / 0.1 / 0.2 px (mm) | mm per px | px per 6 mm cell | SGBM worst plane residual (mm RMS) | SGBM worst step error (mm) | E1 on the renders |
| --- | --- | --- | --- | --- | --- | --- |
| **HD2K** | 0.47 / 0.94 / 1.88 | 0.63 | 9.5 | **2.13** | 1.99 | no, plane by 0.13 mm |
| HD1080 | 0.47 / 0.95 / 1.90 | 0.64 | 9.4 | 2.11 | 1.88 | no, plane by 0.11 mm |
| HD720 | 0.95 / 1.91 / 3.81 | 1.28 | 4.7 | 4.28 | 8.55 | no |
| WVGA | 1.91 / 3.82 / 7.64 | 2.56 | 2.3 | 9.23 | 21.07 | no |

(HD1080 covers 99.33% of REGION at this pose; its other numbers are over what it sees.)

**SGBM's pixel locking.** On these noise-free renders, SGBM's disparity error depends almost only on the fractional part of the table's disparity:
- At a whole number of pixels it is exact: plane residual 0.006 mm at HD2K.
- In between it is biased toward the nearer whole pixel, most strongly ⅛ px either side of the half (HD2K: −0.19 px at 0.375, +0.25 px at 0.625).
- At half a pixel the table's pixels split between the two neighbouring values, and the plane residual peaks: HD2K 2.13 mm, HD1080 2.11 mm, HD720 4.28 mm, WVGA 9.23 mm.

The 1° tilt spreads the table over a range of disparities. That gives HD2K 1.99 mm and HD1080 1.94 mm, just under the bar. The step is measured within ±2 mm at HD2K (worst 1.99 mm) and HD1080 (1.88 mm), but not at HD720 (8.55 mm) or WVGA (21.07 mm). At the chosen pose the table happens to sit at 99.995 px of disparity, nearly whole, so the chosen-pose row alone (HD2K plane 0.004 mm, step −0.69 mm) would flatter the matcher. The study reports the worst of the ten rows.

**What this means for E1.** E1's bar applies to real captures, which add noise, blur, real texture and calibration error. They also spread a real table over many disparities, as the tilted row does. On ideal renders, SGBM's sub-pixel bias alone uses the whole 2 mm plane budget at HD2K, and the 0.2 px pessimistic prior (1.88 mm) is about the same size. **Expect E1's plane residual near or above the bar with plain SGBM.** E1 lists the fallback: the ZED SDK on the NVIDIA Linux laptop. Options worth trying before it in the hardware phase are SGBM's other sub-pixel settings and post-filters, or a correction of the bias fitted on the empty table. None was run here (**UNVERIFIED**). Neither the bar nor the choice of matcher changes.

### 4.4 Park poses

`models/rig/park_poses.json` (supersedes `placement.json`'s `park_q_rad`, which the placement study chose before the camera existed):

| | Left arm | Right arm |
| --- | --- | --- |
| q (rad): pan, lift, elbow, wrist flex, wrist yaw, wrist roll | −1.0798, −1.2920, 2.7620, −0.2831, −0.1288, 2.7801 | −1.9944, −1.2550, 3.0222, 0.3316, −0.2826, 1.3163 |
| Highest point; horizontal reach from the pan axis | 0.677 m; 0.196 m | 0.666 m; 0.160 m |
| Lowest box above the table | 17.2 mm | 17.2 mm |
| Largest gravity torque / rated torque | 0.055 | 0.085 |
| Hold in native MuJoCo (3 s): largest final offset, largest force / stall, joint speed in the last 1 s | 0.96 mrad, 0.012, 0.15 mrad/s | 1.57 mrad, 0.026, 0.14 mrad/s |

Both arms stand nearly upright beside their bases, with the forearm folded back (section 4.7, `camera-platform-persp.png`). Parked, they are 0.560 m apart. Of the 8,192 candidates per arm, the first failed check was:
- table: 2,469 for each arm;
- gravity: 793 for each arm;
- shadow: 3,809 (left) and 3,753 (right).

That left 1,121 (left) and 1,177 (right) to rank. The top-ranked candidate of each arm passed the self-collision and hold tests at the first try. The placement study's park poses also hold under the same test (largest final offset 6.7 mrad). Every check here used the stock gripper jaws; Phase C's jaws re-run the search (decision 008).

**The colliders fight each other.** With contacts between an arm's own boxes switched on (MuJoCo's default contact filter collides every geom pair except parent and child), the wrist saturates at both new park poses *and at q = 0*. The boxes left in contact at the end are `Moving_Jaw`–`wrist_yaw` (19.5 mm deep at the left park) and `Lower_Arm`–`wrist_yaw` (0.7 mm). The URDF's wrist-cluster boxes overlap at every pose, so this is a collider problem, not a park-pose problem, and decision 003's tracking study already disabled contacts. Whether Simulo's composed scene enables these pairs was not run in Simulo. robot-sim `src/` (cloth excluded) at `0044766` sets no `contype`, `conaffinity` or `exclude`, so MuJoCo's default would apply (**UNVERIFIED** in Simulo itself). The rig model (spec 5.3) has to exclude these pairs, or shrink the boxes, before Simulo holds a park pose under contact.

### 4.5 Clearance from the fold motions; the platform's footprint

**The platform.** The four reserved boxes lie outside the arms' guaranteed envelope plus 30 mm, so no motion of either arm can reach them:
- camera and clamp: bottom at 0.935 m;
- boom: from the post at y = 0.60 m to the camera at y = 0; 60 × 60 mm; top at 1.0955 m; 0.60 m overhang;
- post: at (0, 0.60) m, 60 × 60 mm, from the table to the boom;
- footprint: x = ±0.15 m, y = 0.55–0.85 m. Its nearest point is 0.6402 m from the left pan axis and 0.6407 m from the right one, against the radius bound of 0.6064 m plus 30 mm, 0.6364 m: 3.8 and 4.3 mm to spare.

**Stock jaws.** The envelope, and so the footprint, is the stock gripper's. Jaws that reach further from the shoulder-lift axis raise the radius bound by up to the extra length. About 4 mm more breaks the 30 mm margin, and about 34 mm more puts the footprint inside an arm's guaranteed reach. Phase C's jaws re-run the envelope, the footprint and the park search (decision 008). The camera box (238 mm above the height bound) and the fold motions (no arm box within 90.3 mm) have more room.

**The fold motions.** The run checks this directly on 5,313 motions and 4,281,085 sweep-bounded samples:
- No sample comes within 30 mm of a platform box, and no arm box comes within **90.3 mm** of one. That figure is a lower bound, not the closest distance: beyond 50 mm, `motions.platform_distance` measures from each arm box's bounding sphere, so the true closest approach can be larger. It is exact only below 50 mm, and no sample got there.
- Self-collision on the segments from and to the park: 0 hits in 406,440 arm configurations (357 motions on 25 zone samples).

Two findings concern the motions themselves. They are not about the camera, and they come from the study's paths being straight lines in joint space, not planned paths:
- **`hem2` is never clear as a straight joint-space path: 0 of 375.** The two arms come within 10 mm of each other on the way from the park to above the pick, or from above the pick to above the place (up to 94 mm of box overlap). The placement study verified `hem2` at its grasp and place poses only. A dev comparison (below) shows the placement study's park poses fail the same way.
- **9 single-arm motions** dip up to 1.1 mm below the 5 mm table margin (minimum 3.9 mm), on the same two kinds of segment.

The other 4,929 motions (92.8% of all; every single-arm motion but those 9) clear the table, the other arm and the platform. Planning the two-arm hem motion is the executor's job (Phase D). These numbers say only that straight joint-space interpolation will not do for it.

**The park poses are not the cause.** A scratch check, not a registered run, ran the same `hem2` paths from both sets of park poses on 12 zone samples (every 32nd from 0 to 352, and the nominal sample 187), with the same code. From the placement study's poses, the arms come closer than 10 mm on both segments on 12 of 12 samples (worst overlap 80.9 mm on the way out of the park). From this study's poses, they do so on the way out of the park on 8 of 12 (worst 37.3 mm), and from above the pick to above the place on 12 of 12 with either set (88.4 mm). That last segment does not involve the park at all.

**A buildable stand.** The stand needs a post about 1.10 m tall inside a 60 × 60 mm section at (0, 0.60) m and a 0.60 m boom at the top carrying the 62.9 g camera and its clamp. The camera's own weight puts 0.37 N·m on the boom's root (0.0629 kg × 9.81 m/s² × 0.60 m). The boom's own weight and the stand's sway under the arms' table vibrations are Phase C's to compute and test (spec 7: "must not sway when the arms move"); they are **UNVERIFIED** here. The footprint needs the work surface to extend 0.85 m beyond the shirt centre toward the collar. The work surface's size is not in the repo (**UNVERIFIED**). If it is smaller, a floor stand works as long as it keeps to the same reserved volume.

**Template.** `hardware/template/` now prints the footprint (hatched) and the post (white square) from `camera.json`, with `camera.json`'s run ID and sha256 in the title block and on every page. The 100 mm scale bar measures 99.99 mm on every page of both templates, rasterized at 300 dpi (29 Letter pages, 31 A4 pages; one pixel is 0.085 mm).

### 4.6 Gripper mount (spec 5.5's alternative)

| Tilt from straight down | Left arm: highest TCP; HD2K depth (mask) coverage of REGION, upper bound | Right arm: same |
| --- | --- | --- |
| ≤ 10° | 0.078 m; 0.7% (1.7%) | 0.063 m; 0.3% (1.1%) |
| ≤ 30° | 0.159 m; 2.2% (5.7%) | 0.158 m; 2.1% (10.0%) |
| ≤ 45° | 0.223 m; 22.3% (28.8%) | 0.238 m; 8.6% (13.7%) |
| ≤ 60° | 0.271 m; 9.4% (9.5%) | 0.290 m; 13.6% (17.5%) |

The arms cannot hold a downward-looking camera high enough. Even ignoring the arm's own body, a wrist camera at the highest pose found within each tilt limit gets depth on at most 22% of the fold area. It would also take one arm out of the fold for every capture. The fixed platform is better on every criterion of spec 5.5, so the gripper mount is not pursued.

### 4.7 Renders

Native MuJoCo renders of the chosen camera at the HD2K prior intrinsics, with the nominal youth XS shirt (the garment generator's rest mesh at the nominal pose) and both arms parked (`python -m training.studies.camera.render`, raw files in `../bimanual-fold-raw/camera/20261202-161451-A-camera-placement/`, curated stills in `media/clips/`, rows in `media/manifest.csv`):

- `media/clips/camera-zed-left-rgb.png`: the left image. The arms appear at the image edges, clear of the shirt and the fold area.
- `media/clips/camera-zed-left-depth.png`: its rendered depth (viridis, 0.5 m yellow to 1.0 m purple; the table is at 0.94 m).
- `media/clips/camera-platform-persp.png`: a second view from the hem side, with the platform's reserved boxes and the camera's view lines.

The right image, the depth in metres (`.npy`) and the segmentation (`.npz`) are in the raw folder.

### 4.8 Not verified

- Every ZED Mini number is a prior from fetched pages; the unit's factory calibration and which lens it has (rev1 or rev2) are **UNVERIFIED** until the hardware phase. The principal point is assumed at the image centre.
- The σd priors come from Intel's matcher, not SGBM. The SGBM renders have no noise, blur or calibration error, and they show what the matcher does on ideal input, not what E1 will measure.
- Coverage treats the shirt as flat on the table. Cloth lifted during a fold, up to the 10 cm the matcher's range allows, is inside the depth range, but its occlusion by the shirt itself is not modelled.
- The arms' occlusion is ray cast on CAD meshes at the park poses only; during motion the arms are in view by design (the policy captures with both arms parked).
- The 20 mm REGION margin, the ±10 mm / ±1° mounting tolerance, the 30 mm platform margin and the 60 × 60 mm post and boom sections are choices made in Connor's place (decision 008), not measurements. `camera.json` labels the mounting tolerance as a design tolerance: spec 8's camera-pose-error randomization takes cited priors until the hardware phase, not this box.
- Every arm model has the stock gripper jaws. Phase C's jaws were not modelled; the footprint has 3.8–4.3 mm of slack beyond its 30 mm margin.
- Self-contact between an arm's own boxes in Simulo (section 4.4) was not run in Simulo.
- The work surface's size, the stand's sway and HD2K over UVC on the Mac are **UNVERIFIED**.
- The joint-space motion checks are not a planner. `hem2`'s arm–arm conflict and the 9 table dips are left to the executor (Phase D).

## 5. Reproduce

```sh
# the study (1,131 s for this run on 8 worker processes: fold motions 1,027 s, park search 79 s, SGBM renders 14 s); writes models/rig/camera.json, models/rig/park_poses.json,
# runs/<run_id>/ and a registry line; run it on a clean tree under the heavy lock
PYTHONPATH=. MUJOCO_GL=cgl python -m training.studies.camera.study --workers 8
# renders, figures and the template
MUJOCO_GL=cgl python -m training.studies.camera.render --out ../bimanual-fold-raw/camera/<run_id>
python figures/camera_coverage.py; python figures/camera_occlusion.py; python figures/camera_accuracy.py
python -m training.studies.placement.drawing
# tests
python -m pytest -q tests/test_camera_*.py tests/test_placement_drawing.py
```

The placement study's `verify_raw.json` is read from `runs/20261202-112528-A-arm-placement/` or `../bimanual-fold-raw/runs/` next to the main checkout.
