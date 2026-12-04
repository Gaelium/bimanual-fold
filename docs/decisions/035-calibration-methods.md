# 035 — Calibration methods (E3): grid offsets, shared touches, ChArUco extrinsics, servo-response fit

- **Date:** 2026-12-04
- **Phase:** E (built and tested in the design phase; run in the hardware phase's Calibrate session)
- **Status:** Accepted for the design phase. Every method is tested on synthetic touches, simulated servo logs and MuJoCo renders only. The real residuals are pending until the hardware phase.
- **Made in Connor's place:** yes. This record chooses: the grid layout and touch protocol, the sheet poses, the shared points (printed crosses, not board corners), how the zone frame is realised from the arms, folding the bases' yaw into the shoulder-pan zero, the 5 mm and 5° bars of the shared step, the board and its five placements, reading spec E3's camera residual as an RMS over the check touches, the servo model's three parameters, the excitation plan, the log format, and the touch-noise, zeroing, pixel-noise and base-placement priors.
- **Commits / runs:** branch `real/calibration`. Code `6bed2e9`, `7b07399` and `6434391`; after the study, `be06be7` (the servo plan starts and ends at park, nothing moves until Enter, `--tool-point`), which does not change the study's numbers (its synthetic logs use the excitation plan without the approach). Study run `20261204-115636-E-calib-study`, which supersedes `20261204-115356-E-calib-study` (pan bar 3° → 5°); that run supersedes `20261204-115155-E-calib-study`, which recorded robot-sim-bf's HEAD `6b328d6` instead of the lock's `4d71bb4`. The numbers are the same in all three except the pipeline's shared-check pass rate. Each run has a tag `run/<run_id>`.

## Context

Spec 9 E3 lists four calibrations for the hardware phase:

- **each arm:** after the existing zero calibration, the gripper-tip error at 9 points of a printed grid, with joint offsets fitted if any error exceeds 5 mm;
- **between arms:** both grippers touch the same 4 printed points, giving the base-to-base transform;
- **camera:** extrinsics from a printed ChArUco board, cross-checked by gripper touches, with a residual ≤ 3 mm on the table plane;
- **servos:** log commanded against measured trajectories and fit the sim actuators (gain, speed cap, deadband) until tracking error matches within 20%.

Spec 11 step 3 runs them in the Calibrate session, under the every-session safety rules. The design phase builds and tests the code (`real/calibration/`) and writes the procedure (`docs/hardware/calibration.md`). The two-arm calibration wizard in Simulo (E2, robot-sim) is a separate item.

## Options

**Grid fit (each arm).**
1. *Touch each cross at one heading and tilt, fit the offsets of all six joints.* The simplest protocol. Shoulder pan is blind (see below), and so are wrist roll and the sheet's position (Evidence).
2. *Touch each cross at its own printed heading (a Latin square of −30°/0°/+30° about the radial direction) and tilt (35°/45°/55° by row); fit the offsets of the five joints after the pan, plus the sheet's x, y and yaw.* Chosen.
3. *Fix the sheet's pose from the template and fit all six offsets.* This needs the sheet placed to better than a millimetre on the template, which hand placement does not give.

**Shoulder pan.** Pan is not identifiable from a free sheet: turning the pan axis is the same as turning the sheet. Options: (a) fix the sheet's pose (option 3 above); (b) take pan from the shared step. The base's yaw on the table and the pan zero are the same rotation about the same axis, so the shared step measures their sum. Chosen: (b).

**Shared points.**
1. *Four interior corners of the ChArUco board* (81 × 135 mm apart). One sheet does both jobs.
2. *Four crosses printed around the board on the same sheet* (160 × 200 mm apart). Chosen.

**Zone frame.**
1. *Take the camera's board frame as W.* Then W moves with wherever the sheet lies.
2. *Realise W from the two arms.* Put the measured base origins onto `models/rig/placement.json`'s nominal ones; the yaw comes from the left-to-right base line, the translation from the midpoint. Then fold each arm's remaining yaw into its pan zero, and bar its position error. Chosen: the policy and the reach study work in W relative to the bases.

**Camera.**
1. *One board placement at the zone origin, PnP (IPPE + LM).*
2. *Five placements spread over the table, fitted together:* one camera pose, every board on one plane, the four non-reference placements free in x, y and yaw. Chosen.
3. *A larger board printed across several pages.* Tiling adds seam errors, and the board must lie flat.

The board is OpenCV's ChArUco, `DICT_4X4_50`, 5 × 7 squares of 27 mm with 20 mm markers. It fits a Letter or A4 page with margins, the scale bar and the touch crosses. On the table at 0.94 m a square is about 43 px at HD2K, and 4 × 4 markers are the coarsest dictionary that still holds 17 markers.

**Camera residual.** Spec E3 says "residual ≤ 3 mm on the table plane". Read as: (a) the worst single touch; or (b) the RMS over all check touches (C1–C4, both arms). Chosen: (b), with any single touch over 5 mm re-touched first.

**Servo model.**
1. *Simulo's own actuator, fitted.* MuJoCo position servo per joint, decision 003: kp from the profile, dampratio 1, force range stall × 0.6, armature 0.1. Three parameters per joint:
   - the gain kp (kv follows through dampratio);
   - a speed cap on the set point, as `TrajectoryRunner`'s `maxSpeed` and the mirror's `maxVelocityRadS` slew cap apply it;
   - a deadband, as dry friction `frictionloss = kp × deadband`.

   Chosen: these are knobs Simulo already has.
2. *A richer servo model* (acceleration ramp, the Feetech position loop's P/D/I). It would not be what Simulo runs.

**Excitation and log.** One joint at a time, from an excitation pose collision-checked with decision 006's checker:
- steps of ±0.006 and ±0.012 rad (4 and 8 encoder ticks: the deadband);
- ±0.15 rad steps (gain and damping);
- ±0.3 rad ramps at 1 and 2 rad/s (the speed cap).

Every step is sent as a ramp at the 2 rad/s mirror cap, so the plan never asks for more than the safety stack allows. The plan starts and ends at the arm's park pose, approaching the excitation pose at 0.3 rad/s, and its whole path is collision-checked. The log keeps the bridge's own telemetry, raw: each `write_targets` request and each `read_state` round trip with its send and answer times, plus the profile mapping. No bridge change.

## Evidence

Study run `20261204-115636-E-calib-study` (seeds 35000–35004; 67 s on AC power). Figure: [`docs/studies/calibration/e3-study.png`](../studies/calibration/e3-study.png), from `figures/calibration_e3.py`. Priors, labelled in the code:

| Prior | Value |
| --- | --- |
| Touch noise | 1 mm in-plane and 0.3 mm vertical per touch (UNVERIFIED) |
| Zeroing error after the wizard | uniform ±3° per joint |
| Base placement on the template | ±3 mm and ±1° |
| Corner noise in a real image | 0.2 px |

**Grid** (100 trials per arm, left / right):
- *As zeroed.* With ±3° zeroing errors the worst cross is 12.1 / 10.3 mm off (median); 92% / 86% of trials trip the 5 mm bar.
- *After the fit.* The worst cross is 2.05 / 2.09 mm (median), 2.77 / 2.70 mm (95th percentile).
- *Over the zone.* The leftover tip error at the 7 reachable points of a 3 × 3 lattice over the zone (±0.15 m about its origin, 2 cm up) is 2.42 / 2.11 mm (95th percentile), against 31.9 / 34.2 mm before the fit.
- *Offset errors.* RMS about 0.10–0.16° for shoulder lift, elbow and wrist yaw; 0.36° for wrist flex; 1.3° for wrist roll (short lever). The reported standard errors are honest: z-score RMS 0.97–1.13.

Identifiability at the printed protocol, as tip uncertainty at the touches:
- shoulder lift 0.83 mm, elbow 0.74, wrist yaw 0.42, wrist roll 0.74: *determined*;
- wrist flex 1.22: *weak*;
- sheet x and y 0.80 mm, sheet yaw 0.22°;
- condition number 85 without pan; shoulder pan is the one null direction.

Touched at one heading and tilt, the condition number becomes 12,026 (left) / 16,516 (right). Wrist roll (103 / 141 mm) and the sheet's position (48–115 mm) are then not determined.

**Shared touches** (2,000 trials of the nominal rig under the touch prior). The relative yaw of the two bases from touch noise alone:
- 0.32° (1σ) with the printed crosses;
- 0.52° with the board's outermost corners.

With the crosses:
- the base separation scatters by 0.78 mm (1σ);
- each base origin in W by 0.26 mm (median), 0.76 mm (95th percentile);
- each arm's yaw in W by 0.15° (median);
- the Kabsch residual is 1.5 mm RMS (median), 2.4 mm (95th percentile);
- false alarms on the nominal rig: 0.45% (residual over 3 mm).

**Camera.** On 200 trials of projected corners with 0.2 px noise, the worst error at the zone's four corners (0.30, 0.25 m from the origin) is:
- one placement: 2.0 mm (median), 4.2 mm (95th percentile), max 5.5 mm; rotation error 0.75° (median);
- five placements: 0.27 / 0.43 / 0.63 mm; rotation error 0.05°.

On MuJoCo renders of the board at the rig camera's pose (`real/calibration/render.py`, mono, decision 008's pose and prior intrinsics, the board texture from OpenCV, 2× supersampled):
- all 24 corners and 17 markers are found at every placement;
- detector error 0.066 px RMS (max 0.13 px);
- pose recovery: 0.0063° and 0.083 mm;
- table-plane residual 0.11 mm max;
- zone-corner error 0.034 mm with five placements, 0.37 mm with one.

The vector PDF board, rasterised, matches the model's corner positions to 0.05 mm on Letter (test).

**Whole chain** (20 trials). Synthetic arms with ±3° zeroing errors including the pan, and bases off nominal by up to ±3 mm and ±1°. The chain: grid fit, shared touches, zone frame, the camera from the five rendered images, then both arms touching C1–C4.
- Cross-check: 1.59 mm RMS (median), 1.95 mm (95th percentile), max 2.02 mm. 20 of 20 trials pass 3 mm.
- The worst single touch is 3.5 mm (95th percentile). This is why the bar reads the RMS: a single touch with a 1 mm-per-axis error exceeds 3 mm about 1% of the time on noise alone.
- With the nominal base poses instead of the measured ones (pan folded in), the RMS is 2.13 mm (mean) and 16 of 20 pass. The bases' position errors, which no offset can fix, are what the shared step's 5 mm bars are for.
- In 5 of 20 trials the shared step asks for a base to be re-seated: the drawn base errors moved the bases more than 5 mm apart.

**Servos.** Both arms, all seven joints, with true gains ×0.5–1.5 of the profile's, speed caps 0.8–1.9 rad/s and deadbands 1–6 mrad (PRIOR ranges). The fit runs on logs written and read in the log format.
- Simulo's current model mismatches these servos' tracking error by up to 32% (left) / 18% (right).
- After the fit: within 0.30% / 0.22%. The gain is recovered to 3.2%, the speed cap to 3.2% and the deadband to 0.26 mrad.
- With the bridge's default acceleration ramp added to the truth (register 50, "units ~100 steps/s²" in robot-sim's `bridge/drivers/feetech.py`, about 7.7 rad/s²), which the model lacks, the fit still matches within 7.1% / 6.2%. But it does so with biased parameters: gain −16 to −76%, speed cap −11 to −57%. The fitted values are effective parameters of Simulo's model, not physical ones.
- The fit takes 11 s per arm.

**Capture.** `real/calibration/capture.py` speaks the bridge's protocol v3. It is tested two ways:
- against a fake bridge: touches never enable torque; goals are seeded with the present pose before torque, and nothing moves until Connor presses Enter with his hands off the arm; streaming is capped at 2.0 rad/s; it stops on `safety_estop` with nothing sent after it; plans that are too fast or out of limits are refused, and so is a start more than 0.1 rad from the plan's first pose; the servo command refuses to run without `--hardware-session`;
- against robot-sim's own bridge in `--mock` mode on a local port ≥ 5300: a bad pairing code is refused; a plan plays and logs.

## Decision

The methods behave as follows:

- **Grid.** Fit the five joint offsets after the pan, plus the sheet pose, from 9 touches at printed headings and tilts, and apply them only when spec E3's 5 mm bar trips.
- **Shared step.** Both arms touch four crosses printed around the ChArUco board (160 × 200 mm). The step gives the base-to-base transform (Kabsch) and realises the zone frame from the two bases. It folds each arm's remaining yaw into its pan zero, up to 5°. It bars each base origin and the separation at 5 mm, from the template's 9 mm reach margin.
- **Camera.** Fit the camera from five placements of a one-page ChArUco board, the reference at the zone origin. Cross-check with both arms' touches of four interior corners: RMS ≤ 3 mm.
- **Servos.** Fit gain, speed cap and deadband per joint into Simulo's own actuator model from one-joint-at-a-time logs of the bridge's telemetry, until the tracking error matches within 20%.

Each step writes new files and never overwrites one. None enables torque except the servo capture, which Connor starts with `--hardware-session`. These choices keep everything inside what Simulo and the bridge already run. The study shows each method recovers what it should under labelled priors, and fails where it should: a moved base, a fast plan, a safety stop.

## What would reverse it

- **Real touches noisier than the 1 mm prior.** If the grid's fitted worst cross exceeds about 3 mm, or the shared residual 3 mm, on well-made touches: add repeat touches per point, or a pointed touch tool, before changing the method.
- **Wrist flex or roll offsets matter at the zone.** The leftover zone error is 2.4 mm at the 95th percentile here. If the real fold needs them tighter, add touches at a second sheet height or placement.
- **A real board fails detection or the plane fit.** Gloss, curl or a creased print: print on card, or use a larger board on two taped pages, checked against both scale bars.
- **The real servos cannot be matched within 20%** by these three parameters (for example a strong acceleration ramp or backlash). Add an acceleration limit to Simulo's actuator injection: a robot-sim change, flagged for Connor before it is made.
- **Simulo takes per-joint values.** Simulo takes `kp` per joint today but `frictionloss` and the speed cap only per robot. If the refit gives per-joint deadbands or caps that differ by more than the 20% match allows, Simulo's actuator injection needs per-joint values: a robot-sim change at the refit (spec 11 step 4).
- **Side-fold samples at the edge of reach.** The template's README warns that a base set a few millimetres off can lose side-fold samples that sit at the very edge of reach. If Phase D's expert depends on them, tighten the 5 mm base-position bar. The measured base poses (`shared.json`) are also there to correct targets with.
- **Phase C's jaws.** The fit assumes the touch point is a fixed point in the `Fixed_Jaw` frame (`--tool-point`). If the new jaws have no such frame in the rig model, the kinematics change.
- **Different zone frame.** If Connor prefers W tied to the template's printed origin rather than the bases, the zone frame step changes; the touches stay the same.
