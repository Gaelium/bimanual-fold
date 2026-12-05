# 034 — Depth pipeline: factory rectification, a frozen OpenCV SGBM, the observation grid; E1's sim pre-checks

- **Date:** 2026-12-04
- **Phase:** E (spec 9, E1: built in the design phase, checked on real captures in the hardware phase), with Phase D's observation (spec 8)
- **Status:** Accepted for simulation. The matcher is frozen (`real/depth/sgbm.py: FROZEN`, pinned by `tests/test_depth_frozen.py`). E1's accuracy on real captures is **pending** (hardware phase). On rendered pairs of 50 evaluation seeds, the frozen pipeline:
  - meets E1's step bar on every capture;
  - meets the plane bar, read over the fold region, on 41 of 50 empty tables: 36 of the 41 textured ones and 5 of the 9 nearly plain ones;
  - has a cloth-height error of 2.75 mm on flat shirts and 6.72 mm on folded ones (MAE), and a solid-colour shirt raises them to 4.83 and 10.01 mm.

  Spec 9's fallbacks stay open; none is switched to (Decision).

  **Addendum (4 Dec 2026):** the local camera service (`real/camera/`) runs this pipeline on a ZED Mini over UVC or on a replayed recording, under the bridge's loopback, pairing and Origin rules. Its replay of the rendered pairs gives the evaluation run's grids exactly, at a 0.727 s median grid round trip (run `20261204-163048-E-camera-latency`). Live capture is UNVERIFIED until the hardware phase.
- **Made in Connor's place:** yes. The matcher's candidates and the rule that chose among them (written in `real/depth/e1_sim.py`'s docstring before the tuning run), the grid's default cell size and extent, the cloth mask and height rules, the appearance randomization of the renders (UNVERIFIED design ranges), the reading of E1's plane bar over the fold region (in simulation, and for the hardware phase's real captures too: spec 9 names no region; see What would reverse it), MuJoCo native as this item's stereo renderer, and the pipeline's memory bound of 128 disparities (Decision). Nothing here changes a frozen number, the single-robot path, the bridge or the wire protocol, and no dependency is added (OpenCV 5.1.0.95 and MuJoCo 3.7.0 are decision 004's pins).
- **Commits / runs:** PR `real/depth`. Code: `real/depth/` (calibration, geometry, sgbm, grid, pipeline, e1_sim), `real/stereo_render/` (appearance, renderer, cloth_logs); tests `tests/test_depth_calibration.py`, `test_depth_grid.py`, `test_depth_sgbm.py`, `test_depth_frozen.py`, `test_depth_pipeline.py`, `test_stereo_render.py`; figure `figures/depth_e1.py`. Runs: `20261204-093848-E-depth-tune` (code `3c4909e`), `20261204-095418-E-depth-eval` (code `0e088c7`) and `20261204-100311-E-depth-time` (code `8570e79`), each with a `run/<run_id>` tag. Cloth states: Gate B's fold run `20261203-094338-B-gate-fold` (flex `emp256_m0.5_2k`, decision 029, PR #17), read from its logs, nothing re-simulated.

## Context

Spec 9, E1: "Depth from OpenCV SGBM as the baseline. Use a learned stereo model only if it runs on the M5 Pro in under 1 s per frame and beats SGBM. Simulate the stereo pair, not just depth: render left and right images at the ZED Mini's baseline and intrinsics, with randomized textures and lighting, and run the same matcher. Sim and real then share the pipeline from the images on. A noise model fitted to rendered depth is the fallback if stereo rendering is too slow. Accuracy bar on real captures at the working distance: empty-table plane residual ≤ 2 mm RMS, and a 10 mm step measured within ±2 mm. If raw stereo on the Mac misses it, switch to the ZED SDK on the NVIDIA Linux laptop streaming depth to the Mac, and re-check the sim against that pipeline."

Spec 8: the policy's input is a top-down grid of ≤ 6 mm cells over the placement zone, with a cloth mask and the height above the table. Real: the mask from the left image, the height from stereo depth, both reprojected with the calibrated camera pose. Sim: the mask comes from the render. Spec 3: the depth pipeline is frozen once set; the one planned change is the hardware-phase refit.

Spec 2: Stereolabs does not support macOS, but the ZED Mini streams unrectified side-by-side images over UVC, so the Mac rectifies them itself, from the unit's factory calibration file.

[Decision 008](008-camera-placement-and-park-poses.md) put the camera 0.94 m above the table, straight down, at HD2K, and found OpenCV SGBM pixel-locked on noise-free rendered pairs: biased by −0.19 to +0.25 px between whole disparities, which gives up to 2.13 mm RMS on a flat table.

Connor's answers of 4 Dec 2026 (decision 036, recorded by its own item) take the depth render out of Gate B: heights per layer count are still reported, Phase D randomizes a height scale and offset, and the hardware phase compares real folded shirts. This item is cloth-independent: it reads Gate B's logged vertex states and changes no cloth.

## Options

**Matcher.**
1. **OpenCV SGBM with decision 008's parameters** (block 5, P1 = 8·b², P2 = 32·b², uniqueness 10, speckle 100 / 2, OpenCV's default single-pass mode): the spec's baseline. Fast (0.12 s to match the grid's crop on one core), but pixel-locked.
2. **SGBM with a sub-pixel correction.** (a) Shift averaging: match k copies of the pair with the right image shifted by j/k px (j = 0 … k − 1), add the shift back, and average. Each pass is locked to a different grid, so the bias averages out; the cost is k passes. (b) Lucas–Kanade refinement of each disparity along the row (one or two Gauss–Newton steps on the rectified pair); it needs texture inside the window.
3. **SGBM's other settings** around option 2: block size 3–9, OpenCV's full two-pass mode (`MODE_HH`, which OpenCV documents as "full-scale two-pass dynamic programming" using O(W·H·numDisparities) bytes) or its three-way mode, P1/P2, uniqueness, speckle filter, left-right check, pre-filter cap, colour matching.
4. **A learned stereo model** (spec 9's later option). Not tried: it needs a new dependency and weights, and only counts if it runs under 1 s per frame on the M5 Pro and beats SGBM. Left open.
5. **The ZED SDK on the Linux laptop** (spec 9's fallback if raw stereo on the Mac misses E1's bars on real captures). Not switched to; **open**.
6. **A noise model fitted to rendered depth** (spec 9's fallback if stereo rendering is too slow). Not needed: a rendered pair costs 0.20 s on the M5 Pro (median; run `20261204-100311-E-depth-time`). **Open** as a fallback.

**Renderer.** Spec 8 names Simulo's depth cameras (`src/cameras`) with a stereo-pair mode. This item renders natively (MuJoCo 3.7.0's Python renderer on the rig's MJCF with the CAD arm visuals), so it needs no robot-sim change. The pipeline takes any left/right pair and mask, so a Simulo stereo mode can feed it later; that mode is **not built** here.

**Grid.** Cells of 4, 5 or 6 mm (spec 8: ≤ 6 mm); the extent of the placement zone or of the fold area; the cell's height as the median or the mean of its pixels; heights off the cloth mask zeroed or kept.

## Evidence

**Sources** (fetched 2026-12-04; URLs and sha256 in `real/depth/calibration.py: SOURCES`):
- the factory calibration file's format: Stereolabs' help article "What is the calibration file?" and the "Camera Calibration" documentation (per-resolution `[LEFT_CAM_2K]` … sections with fx, fy, cx, cy, k1, k2, p1, p2, k3; optional `[LEFT_DISTO]`/`[RIGHT_DISTO]`; `[STEREO]` with Baseline in mm, TY, TZ and Rodrigues RX/CV/RZ per resolution; download from `calib.stereolabs.com/?SN=<serial>`);
- the baseline's sign: a Stereolabs staff answer on their forum ("we stored the abs value (and then use -abs(baseline) in the SDK)");
- how Stereolabs' own OpenCV path rectifies raw UVC frames: zed-open-capture's `calibration.hpp` (R = Rodrigues(RX, CV, RZ), T = (Baseline, TY, TZ), `stereoRectify` with `CALIB_ZERO_DISPARITY`, alpha 0).
- The ZED Mini's numbers (63 mm baseline, HD2K 2208 × 1242, a typical rectified focal length of 1492 px, 73° × 46° at HD2K) are decision 008's (`models/rig/camera.json: citations`). Both of its sources were re-fetched on 2026-12-04 with the same values: the datasheet Rev1.4 (`citations.datasheet`; the PDF's sha256 `1024298d…` is unchanged) and Stereolabs' help article "What is the camera focal length and field of view?" (https://support.stereolabs.com/hc/en-us/articles/360007395634; HD2K 2208 × 1242, ZED Mini 1492 px and 73° × 46°; the page's sha256 differs from decision 008's copy, `c7cd5647…` against `ed004c5f…`, its values do not). They are priors until the unit's own file.

**Rectification** (`real/depth/calibration.py`). The module passes T = −(Baseline, TY, TZ) to OpenCV. A test shows this gives zed-open-capture's R1, R2 and P1 exactly and OpenCV's usual sign for P2. A second test projects 200 random points through a synthetic distorted file: in the rectified pair every point sits on one row, at the disparity f·B/Z, within 0.02 px. Whether a real file's TY, TZ and rotation carry the signs this reading gives them is **UNVERIFIED**. The hardware phase measures the row error of matched features on a real rectified pair (`rectification_row_error`, expected well under 0.5 px) before any accuracy capture.

Which TY and TZ keys is part of the same reading. zed-open-capture reads only `ty_<res>` and `tz_<res>` (default 0); the help article's example writes `TY` and `TZ` with no suffix. The module takes the per-resolution key when present, else the unsuffixed one. On a file whose only TY is an unsuffixed nonzero value it therefore does not give zed-open-capture's rectification, which would use 0. The equivalence test feeds the module's own parsed TY to the zed-open-capture reference, so it checks the sign convention, not this key choice. The same row-error check settles it (**UNVERIFIED** until then).

**The renders** (`real/stereo_render/`). Each seed gets one randomized appearance and a camera pose variation:
- table: speckle, wood-like grain at a random angle, or nearly plain (p = 0.45 / 0.35 / 0.20; contrast 0.15–0.6, 0.1–0.4, 0.01–0.04);
- shirt: a solid colour at least 0.15 in luminance from the table, with a grey texture of amplitude 0–0.08 (0 is a perfectly solid shirt);
- light: elevation 45–85°, any azimuth, with shadows;
- sensor: blur 0–0.6 px, noise 0.5–2.5 DN, a right-camera gain of 0.97–1.03;
- pose: ±10 mm and ±1° (decision 008's mounting tolerance, a design tolerance), known to the pipeline (below).

These ranges are **UNVERIFIED** design choices, not priors; the hardware phase's captures check them. The rig scene is the rig's MJCF with the CAD arms parked, rendered at twice the resolution and area-averaged down. The ground-truth depth and the cloth mask come from MuJoCo's depth and segmentation buffers. Under `MUJOCO_GL=cgl` MuJoCo warns that ARB_clip_control is unavailable while mjDEPTH_ZEROFAR is requested, so "depth accuracy will be limited". A scratch diagnostic on the empty tables of evaluation seeds 20600–20605 (not a registered run) bounds it: the ground-truth table height in the fold region is within 0.001 mm of zero (RMS ≤ 0.0003 mm). Over the grid's rectangle, 99.91% of the pixels within 5 mm of the table lie within `e1_sim`'s 0.5 mm table filter (RMS 0.09 mm), and every pixel outside it lies outside the fold region. This is immaterial for millimetre bars. The cloth is the logged flex mesh at its five step boundaries (flat, after each of the three folds, settled), drawn as a 0.92 mm shell (decision 026's thickness). The step is a 200 × 200 × 10 mm block at a seeded pose. The camera pose given to the pipeline is the rendered one, standing in for a perfect extrinsic calibration; Phase D randomizes its error (spec 8).

**The sim reading of E1's bars.** Plane: least squares through the valid table pixels of the empty table, RMS of the residuals. Step: the median height of the block's top, 25 mm in from its edges, above a plane through the table more than 20 mm away, minus 10 mm. That reference plane is fit over the table pixels of the grid's whole rectangle, so it includes the outliers beside the parked grippers (see What the plane residual measures). Refit over the fold region, the step error moves by at most 0.19 mm on evaluation seeds 20600–20605 (the same scratch diagnostic), so the registered reading is kept. Both bars are E1's real-capture bars, used here as sim pre-checks. Tuning seeds 20100–20115 and evaluation seeds 20600–20649 are training-range seeds of Gate B's fold run; no reserved-range seed is touched.

**Tuning** (run `20261204-093848-E-depth-tune`: 16 seeds × 7 captures, 20 candidates, 6 processes, 300 s on mains power). The rule, set before the run: among the candidates that meet both sim bars on every tuning capture within 1 s per capture, the lowest cloth-cell MAE (ties within 0.05 mm go to the faster); if none does, the most captures passing, then the lowest MAE. A second round would try the round-1 winner with each single change that beat it; none qualified. No candidate met both bars on all 32 bar captures. The plane residual was taken over the grid's whole rectangle.

| Candidate | Plane ≤ 2 mm (16) | Plane RMS, median / max (mm) | Step within ±2 mm (16) | Step error, median / max \|·\| (mm) | Cloth-cell MAE: all / flat / folded (mm) | Median time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| **4 shifts, `MODE_HH` (chosen)** | **9** | **1.92 / 5.50** | **16** | **−0.21 / 1.18** | **3.27 / 2.48 / 4.81** | **0.78** |
| 4 shifts | 5 | 2.66 / 9.89 | 16 | −0.27 / 1.54 | 3.71 / 2.81 / 5.42 | 0.60 |
| 4 shifts, three-way mode | 5 | 2.43 / 9.83 | 16 | −0.20 / 0.72 | 3.90 / 3.69 / 4.63 | 0.49 |
| 2 shifts | 2 | 2.71 / 9.79 | 16 | 0.00 / 1.80 | 3.78 / 2.92 / 5.45 | 0.35 |
| 4 shifts, colour | 0 | 2.87 / 7.63 | 16 | −0.32 / 1.72 | 3.20 / 2.05 / 5.00 | 0.76 |
| LK refinement only | 0 | 4.18 / 9.78 | 15 | −0.28 / 3.54 | 4.10 / 3.53 / 5.48 | 0.28 |
| decision 008's matcher | 2 | 2.87 / 9.78 | 12 | −1.07 / 3.55 | 4.08 / 3.52 / 5.46 | 0.23 |

Times are per capture inside a 6-process pool with one OpenCV thread each; the timing run below measures one process. The other 13 candidates are in the run's `summary.json`: block sizes 3/7/9, P1/P2, uniqueness 5/15, speckle off or 200, no left-right check, pre-filter caps 31/63, and LK after 4 shifts. Each passed at most 21 of the 32 bar captures.

**What the plane residual measures** (scratch diagnostic on tuning seeds 20100, 20103, 20105 and 20106; not a registered run). Over the grid's rectangle, fewer than 1% of the table pixels are gross outliers: with the chosen matcher the 99th percentile of the residual is 1.9–3.2 mm on the textured tables and 11.6 mm on the plain one, while the largest residuals are 0.13–0.20 m. They are the table beside the parked grippers, where the right camera cannot see what the left one sees, and they dominate the RMS. On seed 20105 (speckle), the chosen matcher reads:
- 2.10 mm RMS over the rectangle;
- 0.77 mm with the worst 1% dropped;
- 0.79 mm over decision 008's fold region, the region the parked arms stay out of view of.

The real check measures the table where the shirt lies. So E1's plane bar is read here over the fold region. That reading was added to `e1_sim` after the tuning run and before the evaluation run, and both numbers are reported. It did not choose the matcher.

**Evaluation** (run `20261204-095418-E-depth-eval`: 50 other training seeds × 7 captures, plus the texture ablation; frozen matcher and decision 008's on the same captures; 6 processes, 216 s on mains power).

| | Frozen matcher | Decision 008's matcher |
| --- | --- | --- |
| Plane ≤ 2 mm RMS, fold region (50 empty tables) | **41**; median 0.61, p90 2.42, max 12.72 mm | 29; median 1.95, max 15.37 mm |
| … speckle / grain / plain tables | 18 of 19 / 18 of 22 / 5 of 9 (medians 0.58 / 0.48 / 1.84 mm) | 17 of 19 / 10 of 22 / 2 of 9 |
| Plane ≤ 2 mm RMS, grid rectangle | 21; median 2.36, max 14.4 mm | 2; median 3.79 mm |
| 10 mm step within ±2 mm (50) | **50**; median −0.20, max \|·\| 1.68 mm | 35; median −0.66, max \|·\| 3.48 mm |
| Cloth-cell height MAE, every phase (1.23 M cells) | 4.00 mm (interior cells 3.29); median error −0.77 mm; 46% within 2 mm | 4.74 mm (interior 4.29) |
| … flat (start) / folded (settled) | 2.75 / 6.72 mm | 3.87 / 6.70 mm |
| Cloth pixels with a valid depth | median 100%, worst capture 89% | median 99%, worst 66% |
| Grid mask IoU against the rendered mask | median 0.99, worst 0.96 | median 0.99 |

On the textured tables, 36 of 41 empty tables meet the plane bar over the fold region. The five that miss read 2.04–2.42 mm. The nearly plain tables (contrast 0.01–0.04) are where SGBM fails: 5 of 9 pass, and the worst reads 12.7 mm. The step bar holds on every capture; the three largest step errors (−1.26 to −1.68 mm) are on plain tables.

Height error grows with the layer count. These are interior cells over every phase, MAE with the median signed error in brackets:

| Layers | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen (mm) | 2.54 (+0.15) | 2.91 (−0.30) | 3.58 (−0.61) | 3.88 (−0.35) | 4.30 (−0.13) | 4.28 (−1.38) | 4.98 (−0.63) | 5.80 (−2.40) | 6.06 (−2.42) |
| Decision 008's (mm) | 3.27 | 4.05 | 5.14 | 4.44 | 6.00 | 5.25 | 6.91 | 6.27 | 6.74 |
| Cells | 10,550 | 607,627 | 3,766 | 154,253 | 3,809 | 33,431 | 1,843 | 31,007 | 9,706 |

The deep stacks read low by about 2.4 mm. Phase D's height scale and offset randomization (decision 036) should cover at least this.

**Timing** (run `20261204-100311-E-depth-time`: one process, OpenCV's default threads, the 28 captures of the first four evaluation seeds, mains power; Apple M5 Pro). Per capture, from the raw pair to the grid:
- 0.615 s median, 0.691 s worst (rectify 0.002 s, match 0.531 s, grid 0.073 s);
- rendering the pair takes 0.197 s median.

The frozen matcher thus fits spec 9's 1 s per frame, the budget a learned model must also meet. In the 6-process pool of the tuning and evaluation runs it takes 0.78–0.84 s per capture.

**Solid-colour shirts** (the evaluation run's ablation: every evaluation seed's flat and folded captures re-rendered with the shirt's texture set to 0, a perfectly solid colour, and to the range's top, 0.08, everything else equal; frozen matcher).

| Cloth-cell MAE | Solid (0) | As sampled (0–0.08) | 0.08 |
| --- | --- | --- | --- |
| Flat | 4.83 mm (34% within 2 mm) | 2.75 mm | 1.50 mm (77%) |
| Folded | 10.01 mm (20% within 2 mm) | 6.72 mm | 4.17 mm (45%) |

A solid shirt reads 1.8× the sampled error flat and 1.5× folded, and 3.2× and 2.4× the most textured shirt's. Its folded stack reads low by 4.6 mm (median signed error), against 0.9 mm with texture 0.08. Pixels still match: 98% of a solid shirt's pixels get a valid depth. Our reading: SGBM's smoothness terms fill the textureless interior from its edges and shading. Dark solid shirts are the worst case. The figure's seed, 20600, is a dark purple shirt with texture 0.049 on a grain table: 3.2 mm flat and 8.7 mm folded. Over all phases, the error falls with texture: 5.26 mm for textures under 0.02, 4.14 mm for 0.02–0.05, and 3.29 mm for 0.05–0.08. How much texture a real jersey shows to the ZED Mini at 0.63 mm per pixel (knit, seams, prints, wrinkles' shading) is **UNVERIFIED** until the hardware phase.

## Decision

**Matcher (frozen).** Four shift-averaged passes of OpenCV's `StereoSGBM` in `MODE_HH` (OpenCV's full two-pass variant), block 5, P1 = 8·b², P2 = 32·b², uniqueness 10, speckle window 100 / range 2, left-right check 1 px, grey images, no refinement. The disparity range comes from heights −0.02 to 0.15 m over the grid's corners, with a 2 px margin. The match runs on the grid's image crop. A pose that asks for more than 128 disparities (`sgbm.MAX_NUM_DISPARITIES`) is refused with an error when the pipeline is built, and is never clipped. This is a memory bound: OpenCV documents `MODE_HH` as O(W·H·numDisparities) bytes, and our estimate (2-byte cost and path buffers, not measured by allocation) is 4·W·H·numDisparities, about 1.4 GB on the whole HD2K image at 128. The rig at 0.94 m asks for 32 at every pose of the E1 runs; 128 is reached with the camera about 0.45 m above the table, and 0.25 m would ask for 608 (about 6.7 GB). A bad or mis-scaled calibrated pose in the hardware phase thus fails loudly instead of allocating gigabytes per frame (`tests/test_depth_pipeline.py`). No run's output changes. Digest `c40d3510…`. It was chosen by the rule set before tuning. It cuts decision 008's pixel locking (on synthetic pairs from a worst bias of 0.31 px to 0.06 px; `tests/test_depth_sgbm.py`), passes the step bar on every capture, and has the lowest cloth error among the candidates with the most captures passing.

**Rectification.** From the unit's factory `.conf`, zed-open-capture's recipe with OpenCV's sign of T.

**Observation grid** (`real/depth/grid.py: DEFAULT_GRID`):
- 5 mm cells over x −0.42 to 0.42 m and y −0.34 to 0.34 m in the table frame (136 × 168 cells, row 0 at +y); this covers the placement zone's bounds (−0.416 to 0.411 by −0.336 to 0.332);
- the mask: a cell is cloth when at least half of its pixels are;
- the height: the median of the cell's valid cloth pixels above the table, holes filled from neighbours for up to 12 passes and flagged, zero off the mask, clipped to 0–0.15 m.

Cell size and extent are parameters. 5 mm is recommended because it is under spec 8's 6 mm with margin, and it keeps about 60 pixels per cell (0.63 mm per pixel at 0.94 m) for the median.

**Where SGBM misses a sim bar.** The plane bar over the fold region is missed on 9 of the 50 evaluation tables. Five are textured tables at 2.04–2.42 mm, and four are nearly plain ones at 2.65–12.72 mm. Over the grid's whole rectangle it is missed on 29 of 50. The step bar is met on all 50. Cloth heights have no sim bar; their errors are reported above.

Spec 9's fallbacks are recorded as **open**, not switched to:
- the ZED SDK on the NVIDIA Linux laptop, streaming depth to the Mac. Spec 9 applies it if raw stereo misses E1's bars on real captures. The sim misses are on renders; the large ones are on the nearly plain tables the randomization includes on purpose.
- a noise model fitted to rendered depth. It is spec 9's fallback if stereo rendering is too slow, and rendering is not too slow (0.20 s per pair).

A learned stereo model stays a later option, under spec 9's terms only: under 1 s per frame on the M5 Pro and better than this matcher. It would need a new dependency with a stated reason. The real-capture check of E1 is the hardware phase's.

## What would reverse it

- **Real captures in the hardware phase miss E1's bars** with the unit's factory calibration (plane > 2 mm RMS over the fold region, or the 10 mm step outside ±2 mm). Spec 9's fallback then applies: the ZED SDK on the Linux laptop, with the sim re-checked against that pipeline.
- **The rectification row error on a real pair** is well above 0.5 px: the sign reading of TY, TZ and the rotation is then wrong.
- **A learned stereo model** runs under 1 s per frame on the M5 Pro and beats this matcher on the same rendered captures and on real ones.
- **Real shirts carry much less texture than the renders' 0–0.08**, or real folded shirts' heights per layer count fall outside the rendered ones. Phase D's height scale and offset randomization (decision 036) would then have to widen, or the matcher would have to change, by a new decision.
- **The hardware-phase refit** (spec 3's one planned change) re-runs this study on fitted appearance ranges. One candidate for it: the shift average now takes the mean of whichever passes are valid at a pixel, so the phase cancellation is partial where some passes are invalid; requiring all four, or flagging such pixels, would be tested there, not before.

## Addendum (2026-12-04): the local camera service

Spec 9 E1's last bullet: "Ship it as a local camera service in `bimanual-fold/real/` with the bridge's loopback, pairing and origin rules. Simulo gets a generic real-camera observation source on the `robot-sim` branch." This addendum records the service's choices (`real/camera/`, PR `real/camera-service`). It changes nothing above: the service calls `DepthPipeline` as merged, with `FROZEN`, the grid and the memory bound, and a test shows the replay of this decision's rendered pairs gives the evaluation run's own grids. No robot-sim code, bridge file or wire protocol of the bridge changes; Simulo's observation source is robot-sim work for later.

- **Made in Connor's place:** yes: the capture library, the transport and its message layout, the service's bind rule (stricter than the bridge's), the live cloth mask's method parameters, the recording format, the default port.

**Capture: OpenCV, not zed-open-capture.** Spec 9 allows either. Sources fetched 2026-12-04 (URLs and sha256 in `real/camera/sources.py: SOURCES`):
- zed-open-capture's README lists Linux as a prerequisite, with libusb, hidapi and a udev rule;
- Stereolabs' own OpenCV sample, zed-opencv-native, lists Windows, Linux and macOS and reads the camera with `cv2.VideoCapture`, asking for twice the eye's width and splitting each frame in halves, left first;
- zed-open-capture's `videocapture_def.hpp` gives the modes and rates: HD2K 2208 × 1242 at 15 fps; HD1080 at 15 or 30; HD720 at 15, 30 or 60; VGA 672 × 376 at 15, 30, 60 or 100.

Spec 2's link for the UVC side-by-side stream (support.stereolabs.com article 360011949914) now redirects to an unrelated article (on smartphones), so the sample above is the source for the side-by-side layout.

The source checks every frame's size (a built-in webcam is refused with `camera_mode`), has no default device index, and reports a stream that stops as `camera_unplugged`, from the capture thread and from `grab`'s own timeout, in case a read blocks. It reopens the device once a second and pushes `camera_error` / `camera_ok` to every client. **UNVERIFIED** until the hardware phase: that AVFoundation gives the 4416 × 1242 side-by-side mode at 15 fps, the index the camera gets, how a read behaves when the cable is pulled, the capture-to-host delay (a frame's time is taken when the read returns), and macOS's camera permission for the terminal. The serial cannot be read over UVC through OpenCV, so the operator checks the `.conf`'s serial against the unit.

**Transport: WebSocket on loopback, JSON control frames and one binary frame per observation.**
1. *WebSocket with `websockets` (chosen).* The bridge's own library and protocol style, so a browser page and the bridge's client code already speak it; new pinned dependency `websockets==17.4` (robot-sim's bridge requires `websockets>=12`; robot-sim's training venv has 17.4).
2. *HTTP with the standard library.* No dependency, but arrays as base64 JSON or several requests per frame, and a second set of Origin and pairing code paths unlike the bridge's.
3. *An MJPEG or WebRTC stream.* Lossy images, and the grid is not an image.

An observation is one binary message: a magic, the header's length, a JSON header, then 8-byte-aligned raw arrays (or JPEG/PNG for images), so a browser views the grid as a `Float32Array` in place. `real/camera/PROTOCOL.md` is the contract for Simulo's later source.

**Who may connect.** The bridge's rules (robot-sim `packages/robot-sim-bridge`, protocol v3): the Origin allowlist at the handshake (default `https://simulo.dev`, `--allow-origin`, `--allow-dev-origins`; HTTP 403), the pairing code as the first frame (32 hex, new per start, one attempt, 5 s, close 4401; printed once on the terminal at start, as the bridge does, never written to a recording or a reply), and a protocol version the client checks (v1; the client refuses an older service). Two differences:
- the service refuses any address that is not loopback before binding, where the bridge only defaults to 127.0.0.1;
- it never binds ports 5173, 5174 or 5183 (default 5310).

Because websockets 17 logs a refused Origin only at debug level, the service checks the Origin in its own handshake hook too, which prints one line naming the page, and keeps websockets' own check behind it.

**Live cloth mask.** Spec 8 names background subtraction against an empty-table capture; decision 034 had not built a real mask. The service's `BackgroundSubtraction` takes the per-pixel median of 1–9 rectified left images of the empty table (op `set_background`, or a recording of the empty table at start). A pixel is cloth when its colour is more than 25 units from the reference in OpenCV's 8-bit L\*a\*b\*; then an opening (3 px), a closing (7 px) and dropping parts under 400 px. These are **UNVERIFIED** design values, chosen only so that this decision's appearance rule (a shirt ≥ 0.15 in luminance from the table, about 38 grey levels) clears the threshold. On a synthetic WVGA scene the mask's IoU with the truth is above 0.97 (`tests/test_camera_masks_recording.py`). Real lighting, the shadows beside a folded stack, a shirt close to the table's colour and auto exposure are untested; the hardware phase's Measure captures set the values, and Phase D's mask-noise randomization covers the error. A replay of rendered pairs uses the render's own mask (spec 8, sim).

**Camera pose.** Live: E3's `camera.json` (`T_W_C`, the rectified left camera in the zone frame; decision 035). Without it, `--pose nominal` uses decision 008's design pose turned by the rectification, labelled uncalibrated; with neither, frames are served but grids are refused (`pose_missing`).

**Replay and recordings: one format.** A recording is a directory: the raw side-by-side frames as lossless PNG with their sha256, the `.conf` they are rectified with, the camera pose, optional masks and grids. The recorder writes trial logs in it (spec 9 E4: raw stereo frames and observation grids), bounded by 2000 frames and 4 GiB of frame files by default, behind a queue of 4 frames. The replay source reads it back in step mode (deterministic: each request gets the next frame) or realtime. Decision 034's rendered pairs become a recording without re-rendering: the evaluation run's stored figure arrays of seed 20600 (`from_e1_figures`; the five step boundaries, the rendered masks, the run's camera and its frozen-pipeline grids). This touches no new seed of Gate B's fold run: 20600 is the evaluation run's own figure seed. The recording lives outside the repo (`../bimanual-fold-raw/recordings/e1-eval-20600`).

**What a trial log holds** (settled in review): the frames of clients' `observe` requests, each line naming its request (`op`, `reqId`), and, when asked (`rawFps`), a raw stream that belongs to its recording and ends with it. A subscription's frames are never recorded: a preview would otherwise use up the bounds (the rendered HD2K frames are 8.0–8.2 MB each as PNG, so 4 GiB at 2 fps lasts about four and a half minutes) and could not be told from the policy's observations. A write that fails (a full disk) closes the recorder, keeps what was written as a readable recording, and is pushed to every client as `recording_stopped`; the observation that found it is still answered. A live trial log keeps its own copy of the factory `.conf` as `calibration.conf` and the factory file's name beside it. Review round 2 added two rules. A trial log keeps background subtraction's empty-table reference as it was at `record_start` (`background.png`, lossless; `set_background` is refused while recording), so its replay rebuilds its masks and grids (spec 9 R1's check of the depth model on failed frames needs them). An observation is written after its pipeline, so with a raw stream `t_s` goes back in file order: a realtime replay plays in `t_s` order, a step replay in file order.

**Evidence.**
- **Registered run `20261204-163048-E-camera-latency`** (code `7c2655a`, clean tree, mains power, one process, 30 s; tag `run/20261204-163048-E-camera-latency`). The five rendered HD2K pairs replayed through the service on loopback, 20 requests per kind, medians:
  - a grid's round trip 0.727 s (worst 0.790 s), against the 1 s per frame of spec 9 E1 used as the service's budget; the service's processing 0.642 s of it (the pipeline 0.641 s), reading the recording's PNG 0.076 s (a live camera has no such step), transport, framing and decoding 0.004 s (bar 0.15 s);
  - with the rectified left image at 1/4 scale as JPEG, 0.008 s outside the pipeline and 38 kB more per message;
  - **parity:** all 20 grids equal the evaluation run's stored grids, mask and height, cell for cell.
- **The pose is stored at full precision.** The first parity check, before the run, gave equal masks and depth maps but heights off by up to 1.2e-7 m: the recording kept the pose as `CameraPose.to_dict` writes it, rounded to 1e-9. A test now pins the round trip bit for bit.
- **Tests** (`.agent/bin/memguard` / `heavylock`):
  - 132 light tests: `tests/test_camera_wire.py` (8), `test_camera_sources.py` (13), `test_camera_service.py` (50), `test_camera_masks_recording.py` (21), `test_camera_trial_logs.py` (16), `test_camera_recorder_failures.py` (3), `test_camera_cli.py` (1), `test_camera_replay_order.py` (6), `test_camera_trial_log_details.py` (14);
  - 3 heavy: `test_camera_latency.py` (synthetic HD2K, round trip under 1 s), `test_camera_e1_replay.py` (2, the replay reproduces the evaluation run's grids).
- **The UVC source is tested only against a fake device** (no camera is connected in the design phase): missing, wrong size, unplugged and replugged, a read that stalls.

**What would reverse it.**
- AVFoundation does not deliver the ZED Mini's side-by-side mode on the Mac: then zed-open-capture is no option either (Linux only), and spec 9's fallback (the Linux laptop) would carry the capture too.
- The service's latency on real captures exceeds the per-frame budget, or Simulo's observation source needs another transport.
- Background subtraction misses on real captures (shadows, exposure, a shirt close to the table's colour): spec 8's segmentation model, by a new decision.
