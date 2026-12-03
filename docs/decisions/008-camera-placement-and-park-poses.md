# 008 — Camera placement, resolution and park poses

- **Date:** 2026-12-02
- **Phase:** A (spec 5.5; Gate A's camera check)
- **Status:** Accepted. Gate A's camera check passes (run `20261202-161451-A-camera-placement`).
- **Made in Connor's place:** yes. The mount (fixed platform), the pose rule, the resolution, the 20 mm fold-area margin, the ±10 mm / ±1° mounting tolerance, the 30 mm platform margin, the platform's layout (footprint, post, boom sections) and the new park poses were chosen in his place by the study's rules below. Nothing here changes a frozen number, the single-robot path or the bridge.
- **Commits / runs:** PR `studies/camera`; code in `training/studies/camera/`; run `20261202-161451-A-camera-placement` (code at `dfade77`, robot-sim `0044766`, tag `run/20261202-161451-A-camera-placement`); report [`docs/studies/camera.md`](../studies/camera.md); outputs `models/rig/camera.json`, `models/rig/park_poses.json`, `hardware/template/`.

## Context

Spec 5.5: "Default: the ZED Mini on a fixed platform above the work surface, seeing the whole placement zone while both arms are parked. Choose its pose in sim for coverage, occlusion by the arms, depth accuracy at the working distance, and clearance from both arms' paths. A gripper mount stays allowed if the study shows it is better." Gate A: "… and the camera covering the placement zone with both arms parked."

Other parts of the spec constrain the choice:
- Spec 2: one ZED Mini (63 mm baseline, depth from 0.1 m, 62.9 g, 124.5 × 30.5 × 26.5 mm). "The camera can sit anywhere that needs no added actuator", and the platform may use printed parts and off-the-shelf hardware.
- Spec 8: one capture per step from the fixed camera, with both arms parked out of view. The policy's input is a top-down grid of ≤ 6 mm cells over the placement zone, with a cloth mask and the height above the table.
- Spec 9 E1: on real captures at the working distance, an empty-table plane residual ≤ 2 mm RMS and a 10 mm step measured within ±2 mm; OpenCV SGBM is the baseline matcher.
- Spec 7 asks Phase C for the platform itself: it "must keep clear of both arms' paths, and must re-mount the camera repeatably".

The placement is decision 007's final one (run `20261202-112528-A-arm-placement`) on decision 020's zone. Its park poses were chosen before any camera existed, and its camera keep-out was a placeholder.

## Options

**Mount.**
1. **Fixed platform, camera looking straight down** over the fold area from a boom, with the post beyond both arms' reach. The geometry is simple: the table sits at one depth. It gives the best depth accuracy per height, and the image reads like the policy's top-down grid. Cost: a tall post and a long cantilevered boom.
2. **Fixed platform, camera pitched 10–30°** from the collar side. The boom is shorter, but depth varies more across the image, accuracy is worse at the far edge, and the parked arms' links come closer to the viewing rays.
3. **Gripper mount** (spec 2 allows it). There is no stand to build. But the arm holding the camera cannot fold, and the capture is taken from a pose the other arm must not block.

**Resolution.** The ZED Mini's four modes are HD2K (2208 × 1242, 15 fps), HD1080 (1920 × 1080, 15 or 30 fps), HD720 (1280 × 720, up to 60 fps) and WVGA (672 × 376, up to 100 fps). A higher resolution has a longer focal length in pixels, and so less depth noise at a given height. HD1080 also crops the sensor, which narrows its field. Every pixel added must be matched, and rendered in sim.

**Park poses.** Keep the placement study's, which were chosen for arm–arm clearance only, or choose new ones out of the camera's view.

**Rules chosen in Connor's place** (each is a parameter in `training/studies/camera/study.py` and is recorded in the run's config):
- The fold area is the placement zone grown by 20 mm, for cloth that moves past the flat outline. It is the same margin as the base keep-out.
- The mounting tolerance is ±10 mm in position and ±1° in rotation, for a printed clamp that is re-mounted (spec 7). The camera must cover the fold area at all 64 corners of that tolerance as well as at the nominal pose.
- The platform keeps 30 mm clear of the arms' guaranteed envelope (decision 006's lever bound). The post and boom each get a 60 × 60 mm section, and the table footprint is 300 × 300 mm.
- The pose rule: among candidates that clear the envelope and cover the fold area under the tolerance, keep those whose worst height error at the pessimistic 0.2 px prior is ≤ E1's 2 mm. Take the one with the smallest error at the nominal 0.1 px prior; ties go to the lower camera.
- A park pose must hide no cell of the fold area grown by 10 mm from both optical centres at the nominal pose and at the 8 position corners of the tolerance. It must also keep ≥ 5 mm above the table, keep gravity torque ≤ each servo's rated torque, have no self-collision, and hold still in native MuJoCo with decision 003's actuators.

## Evidence

All numbers are from run `20261202-161451-A-camera-placement`. The report has the tables and figures.

- **Coverage.** From HD2K at 0.94 m, straight down, with both arms at the new park poses, depth covers 100% of the placement zone (16,369 cells of 5 mm), ray cast on the CAD meshes. It also covers 100% of the fold area (18,490 cells) at the nominal pose and at all 65 tolerance poses. The rendered segmentation agrees cell for cell. With the placement study's park poses, 41 fold-area cells and 1 zone cell are hidden.
- **Pose sweep.** Of 816 candidates, three are feasible: HD2K straight down at 0.94, 0.95 and 0.96 m. Every other mode and pitch fails the 0.2 px accuracy rule before it covers the fold area under the tolerance: HD1080's lowest covering height gives 2.51 mm, HD720's 2.76 mm, WVGA's 5.13 mm, and pitched HD2K 2.14–2.24 mm.
- **Accuracy at the chosen pose.**
  - Prior: 0.47 / 0.94 / 1.88 mm at σd = 0.05 / 0.1 / 0.2 px. Intel's formula and priors; the priors are **UNVERIFIED** for SGBM.
  - Resolution on the table: at worst 0.63 mm per pixel, so ≥ 9.5 pixels per 6 mm cell.
  - OpenCV SGBM on noise-free renders: worst plane residual 2.13 mm RMS at HD2K, at a table disparity half a pixel off a whole number (pixel locking, up to ±0.25 px of bias). Worst step error 1.99 mm. With the camera turned 1°: 1.99 mm plane residual.
- **Clearance.** The camera box's bottom is 238 mm above the arms' guaranteed height (0.6966 m). The table footprint (x ±0.15 m, y 0.55–0.85 m) is 0.6402 m (left) and 0.6407 m (right) from the pan axes, against the radius bound of 0.6064 m plus the 30 mm margin, 0.6364 m: 3.8 and 4.3 mm to spare. Over 5,313 fold motions (4,281,085 sweep-bounded samples), no arm box comes within 90.3 mm of the platform's reserved boxes. All of this is for the **stock gripper jaws** (the AM-ARM200 URDF's `Fixed_Jaw` and `Moving_Jaw` box colliders), which Phase C replaces (spec 2 and 7).
- **Park poses.**
  - Both arms stand nearly upright beside their bases. Gravity load is ≤ 0.085 of rated torque, the hold offset in native MuJoCo after 3 s is ≤ 1.6 mrad, and every box stays 17.2 mm above the table.
  - The parked arms are 0.560 m apart. No self-collision occurred in 406,440 configurations on the paths to and from the park.
  - With MuJoCo's default contacts between an arm's own boxes, the wrist saturates at the park and at q = 0 alike, and the parks do not hold (offsets 0.22 rad left and 0.30 rad right after 3 s). The URDF's wrist boxes overlap, which is a collider issue for the rig model; `park_poses.json`'s status says so.
  - The search and every check above used the stock gripper jaws.
- **Gripper mount.** The highest TCP that looks within 45° of straight down is 0.22–0.24 m above the table. From there HD2K depth covers at most 22.3% of the fold area, even with the holding arm ignored.
- **Sources.** ZED Mini datasheet Rev1.4 and Stereolabs' focal-length and lens-revision articles (fetched 2 Dec 2026; URLs and sha256 in `zed.py` and `camera.json`), and Intel's RealSense tuning guide for the error formula and priors. The intrinsics are typical values, and so **priors**. Which lens revision Connor's unit has is **UNVERIFIED**.

## Decision

The ZED Mini goes on a **fixed platform, looking straight down, its optical centres 0.94 m above the table** over the shirt, centred at (−0.005, 0) m in the zone frame, with its baseline along the base-to-base line. It captures at **HD2K, 15 fps**. The platform's post stands on the collar side at (0, 0.60) m, inside a 300 × 300 mm table footprint, and a 0.60 m boom above the arms' reach carries the camera. Its reserved volume is in `camera.json`, and Phase C designs the stand inside it. The volume clears both arms' guaranteed reach with the stock gripper jaws; Phase C's new jaws re-run it (below). Both arms **park upright beside their bases** at the poses in `park_poses.json`, which supersede `placement.json`'s `park_q_rad`. Three candidates cover the whole fold area under the mounting tolerance and keep the expected depth error within E1's bar at the pessimistic prior: HD2K straight down at 0.94, 0.95 and 0.96 m. The pose rule takes 0.94 m, which has the smallest error at the nominal 0.1 px prior (0.94 mm, against 0.96 and 0.98 mm). The old park poses hide part of the fold area, and the gripper mount sees under a quarter of it. HD2K's 15 fps costs nothing when the policy takes one capture per step.

## What would reverse it

- **E1 on real captures.** If plain SGBM misses the plane bar (the renders say it is close: 2.13 mm worst on ideal input), first try SGBM's sub-pixel settings and post-filters, then E1's fallback, the ZED SDK on the NVIDIA laptop. The pose stays. A lower camera would cut the error by height squared, but it needs a wider field than HD2K's.
- **The unit's calibration or lens.** If the factory focal length at HD2K is shorter than 1492 px (rev1 lens: about 1400 px), the field widens and the camera can hang lower. If it is longer, coverage under the tolerance needs a higher camera, and the 0.2 px rule may then fail. Re-run the study with the rectified K of E1's own pipeline (spec 9: the Mac rectifies and matches), not only the factory focal length: its rectification (alpha or crop) and the unit's real principal point can narrow the field by a few pixels. The margin under the mounting tolerance is thin: at 0.93 m the first tolerance pose found short already loses 13 fold-area cells (the sweep stops at the first). Gate A itself is robust: at the nominal pose the closest fold-area cell is 63 px inside SGBM's valid region.
- **HD2K over UVC on the Mac.** If the capture path cannot stream HD2K, use HD720 at the same pose. It keeps full coverage at the nominal pose (the tolerance poses were not checked for HD720), at about twice the expected error (1.91 mm at 0.1 px). It fails this decision's own 0.2 px rule (3.81 mm > 2 mm), so it is a fallback to measure against E1, not a candidate the rule accepts.
- **The work surface or the stand.** If the surface is too small for the footprint 0.85 m beyond the shirt centre, or a 0.60 m boom sways (spec 7), a floor stand or a stiffer boom inside the same reserved volume keeps everything else. A different post position needs a re-run of the clearance check.
- **A placement change.** If the side-fold search of decision 007 moves the bases, re-run this study on the new `placement.json`.
- **Phase C's gripper.** Spec 2 and 7 replace the gripper jaws, and every arm model in this study has the stock ones: the guaranteed envelope, so the footprint and the platform's clearance, the park search (out of view, table, gravity, self-collision, hold) and the fold-motion checks. The footprint is only 3.8 mm (left) and 4.3 mm (right) beyond the radius bound plus 30 mm. New jaws that reach about 4 mm further from the shoulder-lift axis than the stock ones break the 30 mm margin, and about 34 mm further puts the footprint inside an arm's guaranteed reach. Re-run the envelope, the footprint and the park search (`python -m training.studies.camera.study`) with the new jaws, as decision 007 re-runs its maps. The camera box (238 mm above the height bound) and the fold motions (no arm box within 90.3 mm, a lower bound) have more room.
