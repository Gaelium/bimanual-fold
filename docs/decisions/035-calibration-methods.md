# 035 — Calibration methods (E3): grid offsets, shared touches, ChArUco extrinsics, servo-response fit

- **Date:** 2026-12-04
- **Phase:** E (built and tested in the design phase; run in the hardware phase's Calibrate session)
- **Status:** Accepted for the design phase. Every method is tested on synthetic touches, simulated servo logs and MuJoCo renders only. The real residuals are pending until the hardware phase.
- **Made in Connor's place:** yes. This record chooses: the grid layout and touch protocol, applying the grid's fitted offsets every time (a reading of spec E3's "fit joint offsets if any error exceeds 5 mm"; below), the sheet poses, the shared points (printed crosses, not board corners), how the zone frame is realised from the arms, folding the bases' yaw into the shoulder-pan zero, the bars of the shared step (separation and base origin 5 mm, base tilt 1°, pan correction 5°), the board and its five placements, the check touches away from R0, reading spec E3's camera residual as an RMS over each set of 8 check touches, when the camera step says `RETOUCH` rather than `FAIL`, the servo model's three parameters, the excitation plan, the log format, and the touch-noise, zeroing, pixel-noise and base-placement priors.
- **Commits / runs:** branch `real/calibration`. Code `6bed2e9`, `7b07399` and `6434391`; after the first study, `be06be7` (the servo plan starts and ends at park, nothing moves until Enter, `--tool-point`). Review round 1 (PR #22): `3a01fd7` (touch logs decoded with the grid fit's own profile, the check touches away from R0, `--no-hold` on mock bridges only, plan checks, the base height and tilt bars), `df686fc` (steep touch tilts as a fallback, re-touch logs) and `48a753f` (study metric). Review round 2: `56b1efc` (one offset rule for the session and the study, failed steps stop the chain, the touch point and the arm slots checked, the camera verdict, `servo_fit` never overwrites). Study run `20261204-145542-E-calib-study`, which supersedes `20261204-132728-E-calib-study`: the earlier chain applied the fitted offsets on every grid, while the session applied them only over the 5 mm bar, so its numbers did not describe the session's code (review of PR #22). The session now applies them every time, as that chain did; the new run reproduces every metric the earlier one registered except the camera verdicts (new `FAIL` rule), and adds the literal rule on the same draws, the grids under the bar and a perfect zeroing. `20261204-132728-E-calib-study` supersedes `20261204-131600-E-calib-study` (it measured the cameras' error at the zone's corners against the true W, so the bases' drawn errors counted as camera error; every registered metric is the same in both); that run supersedes `20261204-115636-E-calib-study` (no check touches away from R0, 20 chain trials), which supersedes `20261204-115356-E-calib-study` (pan bar 3° → 5°), which supersedes `20261204-115155-E-calib-study` (robot-sim-bf's HEAD `6b328d6` recorded instead of the lock's `4d71bb4`). The grid, shared-touch, camera and servo sections give the same numbers in all of them. Each run has a tag `run/<run_id>` at its line's `bimanual_fold_commit` (the tags of `…131600` and `…132728` first pointed at the commits that added their registry lines, `b8d7301` and `68903b5`; they were moved to `df686fc` and `48a753f` in review round 2; the code is the same).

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

The sheet's height is not fitted: it is the paper's thickness above the base origin, which the rig model puts at table level. Fitting it too costs the elbow offset (Evidence).

**When to apply the grid's offsets.** Spec E3: "fit joint offsets if any error exceeds 5 mm".
1. *Only when a cross is over 5 mm as zeroed* (spec E3 read literally; `--offset-rule over_bar`).
2. *Every time*, reporting whether the as-zeroed error tripped the bar. Chosen, as a reading of spec E3: it asks for the fit when an error exceeds 5 mm and does not forbid it otherwise. The 9 touches are taken either way and the fit costs nothing. The bar at the crosses does not bound the error over the zone: the as-zeroed error is measured with the sheet's pose fitted, and a wrist error looks like a small shift of the sheet at crosses that lie close together (Evidence). Both the session and the study take the offsets from one function (`grid.grid_outcome` with `grid.OFFSET_RULE`); a test ties the study's chain to the session's rule.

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

**Camera cross-check.** Spec E3: "cross-checked by gripper touches; residual ≤ 3 mm on the table plane".
1. *Touches at R0 only:* both arms touch C1–C4 of the board at R0. The camera fit uses those same corners and R0 fixes its frame, so the camera's share of this residual is only its plane-fit residual at R0. It checks the arms against each other at one spot and cannot see a camera tilted or turned about R0 (review of PR #22; Evidence).
2. *Touches at R0 and away from it:* also, at each of R1–R4, after its image is taken, the nearer arm touches C1 and C4 of the sheet. The fit leaves those placements free in x, y and yaw, so nothing ties where the camera puts these corners to where the arm finds them. Chosen.

**Camera residual.** Read "≤ 3 mm" as: (a) the worst single touch; or (b) the RMS over a set of check touches. Chosen: (b), on each set of 8 (at R0: C1–C4, both arms; away from R0: two corners at each of R1–R4), both ≤ 3 mm, and the step does not pass while any single touch is over 5 mm (verdict `RETOUCH`: re-touch it first).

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

Study run `20261204-145542-E-calib-study` (seeds 35000–35005; 396 s on AC power; robot-sim at the lock `4d71bb4`, clean). Figure: [`docs/studies/calibration/e3-study.png`](../studies/calibration/e3-study.png), from `figures/calibration_e3.py`. Priors, labelled in the code:

| Prior | Value | Why this value |
| --- | --- | --- |
| Touch noise | 1 mm in-plane and 0.3 mm vertical per touch (UNVERIFIED) | aiming a ~1 mm tip edge at a cross of 0.25 mm lines by eye, plus one encoder step at up to 0.45 m (`grid.TOUCH_NOISE_PRIOR_M`); the Calibrate session's repeated touches measure it |
| Zeroing error after the wizard | uniform ±3° per joint (UNVERIFIED) | the wizard records each joint's zero with the arm posed at its home pose by hand, with no jig (robot-sim `CalibrationWizard.tsx`, `captureZero` in the bridge's `realrobot/calibration.ts`): a few degrees of eye alignment is a guess, not a measurement; the session's as-zeroed grid errors measure it |
| Base placement on the template | ±3 mm and ±1° per axis (UNVERIFIED) | the template prints to 100 ± 1 mm per scale bar and its seams to 2 mm (`hardware/template/README.md`), and a base is set on its outline by hand; 1° turns the base's 80 mm hole pattern by about 1.4 mm at its ends. Chosen, not measured; the shared step measures each base |
| Corner noise in a real image | 0.2 px (UNVERIFIED) | about three times the 0.07 px the detector shows on the clean renders, for a real print, lens and lighting; the camera step's reprojection RMS measures it |

**Grid** (100 trials per arm, left / right):
- *As zeroed.* With ±3° zeroing errors the worst cross is 12.1 / 10.3 mm off (median); 92% / 86% of trials trip the 5 mm bar.
- *After the fit.* The worst cross is 2.05 / 2.09 mm (median), 2.77 / 2.70 mm (95th percentile).
- *Over the zone.* The leftover tip error at the 7 reachable points of a 3 × 3 lattice over the zone (±0.15 m about its origin, 2 cm up) is 2.42 / 2.11 mm (95th percentile), against 31.9 / 34.2 mm before the fit.
- *Offset errors.* RMS about 0.10–0.16° for shoulder lift, elbow and wrist yaw; 0.36° for wrist flex; 1.3° for wrist roll (short lever). The reported standard errors are honest: z-score RMS 0.97–1.13.
- *Under the bar.* 8 / 14 of the 100 trials stay within 5 mm as zeroed (worst cross up to 4.86 / 4.99 mm). Without offsets their tip is 7.4 / 7.7 mm off over the zone (median), up to 11.2 / 11.8 mm. With the fit applied it is 1.5 / 1.3 mm (median), up to 1.9 / 3.5 mm, and the fit made none of them worse. Over all 100 trials the zone's 95th percentile is 2.42 / 2.11 mm with the fit always applied, 6.98 / 8.50 mm with it applied only over the bar. A test makes the reviewer's example: wrist yaw +2.69° and roll −2.61° leave every cross within 4 mm and the tip 9.3 mm off over the zone; the fit brings it under 2 mm.
- *A perfect zeroing* (touch noise only, 100 trials per arm, seed 35005). No trial trips the bar. Applying the fit anyway leaves 1.18 / 1.09 mm over the zone (median), 2.08 / 2.26 mm (95th percentile), max 2.98 / 2.38 mm: what the "always" rule costs when no offset is needed.

Identifiability at the printed protocol, as tip uncertainty at the touches:
- shoulder lift 0.83 mm, elbow 0.74, wrist yaw 0.42, wrist roll 0.74: *determined*;
- wrist flex 1.22: *weak*;
- sheet x and y 0.80 mm, sheet yaw 0.22°;
- condition number 85 without pan; shoulder pan is the one null direction.

Touched at one heading and tilt, the condition number becomes 12,026 (left) / 16,516 (right). Wrist roll (103 / 141 mm) and the sheet's position (48–115 mm) are then not determined; wrist yaw stays determined (0.97 / 0.88 mm).

*The sheet's height.* The fit fixes it at the paper's thickness above the base origin, which the rig model puts at table level. Fitted as well, it trades against the elbow: the condition number rises to 230, the elbow becomes not determined (3.7 mm) and wrist flex weak (2.5 mm), with the height itself known to 1.9 mm (both arms). So the assumption cannot be checked by the grid, and an error in it is hidden: with the base origin truly 1 / 3 / 5 mm above the table and no other error, the fit puts it into elbow and wrist-flex offsets (0.8° and 0.9–1.0° at 3 mm), keeps its worst cross within 0.2–0.3 / 0.6–0.7 / 1.1 mm, and leaves the tip 1.4 / 3.9 / 6.3–6.5 mm off over the zone. The procedure therefore has Connor check that each base stands directly on the template.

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

What each part of the cross-check sees of the camera's own error, on the same trials (arms exact; RMS over the part's touches):
- at R0 (C1–C4): 0.16 mm median, 0.23 mm 95th percentile with one placement, about the same with five. Its correlation with the zone-corner error is 0.08 (one placement): it cannot tell a good camera from a bad one;
- away from R0 (C1 and C4 at R1–R4): 0.93 / 1.94 mm with one placement, 0.23 / 0.35 mm with five. Correlation with the zone-corner error 0.97;
- a camera turned rigidly about R0's centre still sees R0's corners where they are. The tests check that 1° of yaw, or 3° of tilt about x or y, passes the part at R0 and fails the part away from R0 (`tests/test_calib_charuco.py`, and end to end on renders in `tests/test_calib_render.py`).

On MuJoCo renders of the board at the rig camera's pose (`real/calibration/render.py`, mono, decision 008's pose and prior intrinsics, the board texture from OpenCV, 2× supersampled):
- all 24 corners and 17 markers are found at every placement;
- detector error 0.066 px RMS (max 0.13 px);
- pose recovery: 0.0063° and 0.083 mm;
- table-plane residual 0.11 mm max;
- zone-corner error 0.034 mm with five placements, 0.37 mm with one;
- camera share of the cross-check: 0.04 mm at R0 for both; away from R0, 0.07 mm with five placements and 0.20 mm with one.

The vector PDF board, rasterised, matches the model's corner positions to 0.05 mm on Letter (test).

**Whole chain** (100 trials). Synthetic arms with ±3° zeroing errors including the pan, and bases off nominal by up to ±3 mm and ±1°. The chain: grid fit (the session's rule: the fitted offsets applied on all 200 grids, 19 of which were within the bar as zeroed), shared touches, zone frame, the camera from the five rendered images, then both arms touching C1–C4 at R0, and the nearer arm touching C1 and C4 at each of R1–R4.
- Cross-check at R0: 1.59 mm RMS (median), 2.06 mm (95th percentile), max 2.29 mm.
- Cross-check away from R0: 2.07 / 2.92 / 4.09 mm. It adds each arm's own error 0.3 m from R0 (the grid fit's leftover, the shared step's yaw) to the touch noise.
- The worst single touch of the 16 is 3.4 mm (median), 4.9 mm (95th percentile), max 6.1 mm. This is why the bar reads the RMS: a single touch with a 1 mm-per-axis error exceeds 3 mm about 1% of the time on noise alone.
- Verdicts: 95 `PASS`, 3 `RETOUCH`, 2 `FAIL`. Both failures are on the part away from R0: 3.11 mm RMS, and 4.09 mm with one touch at 6.1 mm, still 3.14 mm without it, so a re-touch could not pass it. The camera step runs only after a passing shared step; over those 89 trials, 84 `PASS`, 3 `RETOUCH`, 2 `FAIL`.
- Bad cameras on the same touches (each trial's fitted camera turned about R0's centre, or replaced by one fitted from the R0 image alone with 0.2 px noise). The part at R0 alone passes every one of them:
  - turned 1° in yaw (7.0 mm off at the zone's corners): stopped in 100 of 100 trials (94 `FAIL`, 6 `RETOUCH`);
  - tilted 3° about a random horizontal axis (8.4 mm median, 9.9 mm max): stopped in 99 of 100 (69 `FAIL`, 30 `RETOUCH`);
  - one placement: more than 3 mm off at a zone corner in 23 of 100 trials (up to 6.1 mm), of which the check stops 8. Errors of a few millimetres hide in the arms' own 2 mm.
- With the nominal base poses instead of the measured ones (pan folded in), the R0 part is 2.07 mm RMS (mean) and 89 of 100 pass. The bases' position errors, which no offset can fix, are what the shared step's bars are for.
- The shared step asked for a re-seat in 11 of 100 trials, all on the separation bar. The separation it measures is off the true one by 1.34 mm RMS, up to 3.6 mm (touch noise alone: 0.78 mm, 1σ; the rest is the grid fit's leftover offsets). Of the 9 trials whose true separation changed by more than 5 mm it flagged 7 and passed 2 (5.2 mm true); it also flagged 4 whose true change was 3.5–4.7 mm (false re-seats).
- Correction to the first version of this record, which said of run `20261204-115636-E-calib-study` that "in 5 of 20 trials … the drawn base errors moved the bases more than 5 mm apart". From that run's rows the true separation changes of those 5 trials were −2.95, −5.91, +4.57, +4.82 and −4.74 mm: only one was truly over 5 mm; the measured separation there was off the truth by 1.36 mm RMS, up to 2.93 mm (review of PR #22).
- Each base in W: height 0.79 mm median, 2.15 mm 95th percentile, 3.96 mm max (from the offsets' errors); tilt 0.18° / 0.37° / 0.62°. No trial tripped the 5 mm 3-D bar on the base origin or the 1° tilt bar.
- *The literal rule on the same draws* (`over_bar`; the reviewer's re-run, reproduced). The 19 grids within the bar apply no offsets; their tip is 6.7 mm off over the zone (median), 9.5 mm (95th percentile), 10.2 mm max, against 0.9 / 2.1 / 3.2 mm with the fit applied. Against the session's rule, the chain passes 83 trials instead of 95 (`PASS` 83, `RETOUCH` 10, `FAIL` 7). The far set reads 3.71 mm RMS at the 95th percentile, max 6.13 (2.92 and 4.09). The shared step passes 83 instead of 89. Its measured separation is off the truth by 1.97 mm RMS, up to 8.7 mm (1.34, up to 3.6). It fails 17 trials, against 11: 14 on the separation bar and 7 on a base's position or tilt or on the residual (the session's rule fails only on the separation). In 10 of the 17 the bases' true separation changed by less than 5 mm (0.45–4.7 mm), against 4 of 11: a re-seat cannot fix those, since the error is in the arm's wrist offsets.

**Servos.** Both arms, all seven joints, with true gains ×0.5–1.5 of the profile's, speed caps 0.8–1.9 rad/s and deadbands 1–6 mrad (PRIOR ranges). The fit runs on logs written and read in the log format.
- Simulo's current model mismatches these servos' tracking error by up to 32% (left) / 18% (right).
- After the fit: within 0.30% / 0.22%. The gain is recovered to 3.2%, the speed cap to 3.2% and the deadband to 0.26 mrad.
- With the bridge's default acceleration ramp added to the truth (acceleration register, address 41, set to 50 in "units ~100 steps/s²" by robot-sim's `bridge/drivers/feetech.py`; about 7.7 rad/s²), which the model lacks, the fit still matches within 7.1% / 6.2%. But it does so with biased parameters: gain −16 to −76%, speed cap −11 to −57%. The fitted values are effective parameters of Simulo's model, not physical ones.
- The fit takes 11 s per arm.

**Capture.** `real/calibration/capture.py` speaks the bridge's protocol v3. It is tested two ways:
- against a fake bridge: touches never enable torque, and Ctrl-C during them sends `estop`; goals are seeded with the present pose before torque, and nothing moves until Connor presses Enter with his hands off the arm; streaming is capped at 2.0 rad/s; it stops on `safety_estop` with nothing sent after it; plans that are too fast or out of limits are refused, and so is a start more than 0.1 rad from the plan's first pose; the servo command refuses to run without `--hardware-session`; before it asks for the pairing code it refuses a plan for the other arm, one edited after `servo_fit` wrote it (checksum) and one leaving `models/joint-limits.json`, whatever limits the plan file carries; `--no-hold` (no Enter before the plan or before torque off) is refused unless the bridge's connect reply names the `mock` driver (robot-sim `bridge/server.py` reports `bridge.driver`, `mock` under `--mock`);
- against robot-sim's own bridge in `--mock` mode on a local port ≥ 5300: a bad pairing code is refused; a plan plays and logs.

## Decision

The methods behave as follows:

- **Grid.** Fit the five joint offsets after the pan, plus the sheet pose, from 9 touches at printed headings and tilts, and apply them every time (`grid.OFFSET_RULE`), recording whether spec E3's 5 mm bar tripped as zeroed. The step passes when every cross is within 5 mm with the applied offsets; a failed grid writes no profile.
- **Shared step.** Both arms touch four crosses printed around the ChArUco board (160 × 200 mm). The step gives the base-to-base transform (Kabsch) and realises the zone frame from the two bases. It folds each arm's remaining yaw into its pan zero, up to 5°. It bars the separation and each base origin in 3-D at 5 mm, from the template's 9 mm reach margin (in the table plane each origin's deviation is half the separation error, so the 3-D bar adds the base's height), and each base's tilt at 1° (about 7 mm of height at 0.4 m of reach). It writes the calibrated profiles only when it passes.
- **Camera.** Fit the camera from five placements of a one-page ChArUco board, the reference at the zone origin. Cross-check with gripper touches in two sets of 8: both arms at four interior corners of the board at R0, and the nearer arm at two corners of each other placement, away from R0. Each set's RMS ≤ 3 mm, and no single touch over 5 mm. `RETOUCH` only when re-touching the touches over 5 mm could pass the set (the rest within 3 mm RMS) and none of them was already re-touched; otherwise `FAIL`.
- **Touch logs.** Keep raw ticks. Every step after the grid decodes them with the profile the grid fit was made against and adds the grid offsets once, whichever profile the capture ran with; a log from a profile the session did not write is refused.
- **Servos.** Fit gain, speed cap and deadband per joint into Simulo's own actuator model from one-joint-at-a-time logs of the bridge's telemetry, until the tracking error matches within 20%.

Each step writes new files and never overwrites one, and refuses a previous step's file that did not pass, belongs to the other arm, or was made with another touch point. None enables torque except the servo capture, which Connor starts with `--hardware-session`. These choices keep everything inside what Simulo and the bridge already run. The study shows each method recovers what it should under labelled priors, and fails where it should: a moved base, a fast plan, a safety stop.

## What would reverse it

- **A near-perfect zeroing.** If the Calibrate session's as-zeroed grid errors are small on both arms (worst cross within about 2 mm), the fitted offsets carry mostly touch noise, which costs about 1.1 mm over the zone (median), 2.3 mm (95th percentile) with a perfect zeroing. Then run the grid step with `--offset-rule over_bar`, and record the switch. The same flag applies if Connor reads spec E3 literally; the procedure then warns that a separation failure may come from an arm whose grid applied no offsets.
- **Real touches noisier than the 1 mm prior.** If the grid's fitted worst cross exceeds about 3 mm, or the shared residual 3 mm, on well-made touches: add repeat touches per point, or a pointed touch tool, before changing the method.
- **Wrist flex or roll offsets matter at the zone.** The leftover zone error is 2.4 mm at the 95th percentile here. If the real fold needs them tighter, add touches at a second sheet height or placement.
- **A real board fails detection or the plane fit.** Gloss, curl or a creased print: print on card, or use a larger board on two taped pages, checked against both scale bars.
- **The real servos cannot be matched within 20%** by these three parameters (for example a strong acceleration ramp or backlash). Add an acceleration limit to Simulo's actuator injection: a robot-sim change, flagged for Connor before it is made.
- **Simulo takes per-joint values.** Simulo takes `kp` per joint today but `frictionloss` and the speed cap only per robot. If the refit gives per-joint deadbands or caps that differ by more than the 20% match allows, Simulo's actuator injection needs per-joint values: a robot-sim change at the refit (spec 11 step 4).
- **Side-fold samples at the edge of reach.** The template's README warns that a base set a few millimetres off can lose side-fold samples that sit at the very edge of reach. If Phase D's expert depends on them, tighten the 5 mm base-position bar. The measured base poses (`shared.json`) are also there to correct targets with.
- **Phase C's jaws.** The fit assumes the touch point is a fixed point in the `Fixed_Jaw` frame (`--tool-point`). If the new jaws have no such frame in the rig model, the kinematics change.
- **A base that cannot stand on the template.** The grid fit fixes the base origin at table level and cannot see an error in it (1 mm of height is about 1.4 mm at the zone, with a fit residual of 0.2–0.3 mm). If a base needs a plate or shim, measure its height and set the fit's sheet height from it before the session.
- **The part away from R0 fails often on real sessions** while the part at R0 passes and the camera's plane residual is small. In the chain that part reads 2.1 mm RMS (median) with a correct camera, nearly all of it the arms' error and touch noise, close to the bar. Then improve the arms there first (grid touches at a second placement, repeat touches) rather than widen the bar; and if it is the camera, refit it with more placements or a larger board.
- **Different zone frame.** If Connor prefers W tied to the template's printed origin rather than the bases, the zone frame step changes; the touches stay the same.
