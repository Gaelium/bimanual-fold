# Calibrate session (spec 11 step 3; E3, decision 035)

This is the procedure for the hardware phase's **Calibrate** session. It runs after **Build** (both arms on the placement template, grippers fitted, camera on its platform) and **Measure** (no arms moving). It covers the four E3 calibrations of spec 9: grid touches per arm, shared-point touches, camera extrinsics and servo-response logging. The two-arm calibration wizard in Simulo (E2) comes first and is described in robot-sim. The 20-grasp test per gripper is the gripper's own procedure.

The software is `real/calibration/` (decision 035). Every step below was tested on synthetic touches and rendered images in study run `20261204-145542-E-calib-study` (numbers quoted as "expected" come from that run). None of it has touched a real arm yet.

## Session safety rules (every session)

- [ ] **Power switch within reach** of Connor for the whole session. It is the e-stop. Ctrl-C in the capture terminal also sends `estop` (in the touch steps torque is off anyway).
- [ ] **Clear workspace**: nothing on the table but the template, the sheet in use and the arms. No cables across the arms' paths.
- [ ] **Speed caps active**: the bridge runs with its defaults (torque cap 0.6, dead-man 700 ms, thermal and overload watchdogs). Do not start it with flags that raise `--torque-limit`, `--max-load` or `--max-temp`. `capture.py` adds its own caps: it never streams faster than 2.0 rad/s (the mirror's slew cap), ramps to the plan's start at 0.3 rad/s, and stops on any `safety_estop`.
- [ ] **Nothing moves until Connor starts it.** Touch steps never enable torque: Connor moves the arm by hand. The servo step moves one arm, and only after Connor has typed the command with `--hardware-session` and pressed Enter. The agent never runs a command that enables torque on its own. (`capture servo --no-hold`, which skips both Enter presses, exists for tests and is refused unless the bridge reports its `mock` driver.)
- [ ] **Phone recording** running for the video (spec 10: calibration is a shot in the shot list).

## Before the session

- [ ] Print `hardware/calibration/grid-sheet-<paper>.pdf` (one sheet) and `charuco-board-<paper>.pdf` (one sheet) at **100 % / Actual size** on matte paper. Measure each scale bar: **100 mm ± 1 mm**, or reprint.
- [ ] Masking tape; a ruler; the calibration wizard done for both arms in Simulo (E2), each arm's profile exported to `<session>/profiles/am-arm200-<side>.profile.json`.
- [ ] The bridge running (`python -m bridge`), the pairing code at hand. The capture tool asks for it at a hidden prompt (or reads `BRIDGE_TOKEN`); it never prints or logs it.
- [ ] `<session>` is a new folder under `../bimanual-fold-raw/hw/calibrate/<date>/`. Every step writes its own files there and refuses to overwrite one, and every step refuses a previous step's file that did not pass (see "Retrying a step" below).
- [ ] **Each base stands directly on the template sheet,** nothing under it (no plate, no shim). The rig model puts the base origin at table level and the grid fit assumes it. A base standing higher cannot be seen by the grid step: the fit turns the height into elbow and wrist-flex offsets with a small residual, and the tip is then off by about 1.3 mm per mm of height over the zone (3 mm high: 3.9 mm at the zone, with a fit residual of only 0.6–0.7 mm). If a base cannot stand on the template, stop: the fit's sheet height must be set to the measured height first (decision 035).
- [ ] Python: the project venv plus `websockets` (the bridge's own dependency, `>=12.0` in robot-sim's `bridge/requirements.txt`), or the bridge's Python with this repo on `PYTHONPATH`.

## Step 1. Grid touches, one arm at a time (torque off)

Purpose: the gripper-tip error at 9 points of the printed grid after the wizard's zero calibration, and joint offsets if any error exceeds 5 mm (spec 9 E3). The step fits the offsets every time and applies them whether or not a cross is over 5 mm as zeroed (decision 035: a grid under the bar can still leave the tip about 9 mm off over the zone).

1. [ ] Lay the grid sheet for the **left** arm as printed on it: cross P5 on template point (−63, −10) mm, page top pointing away from the left base (toward the right arm). Within 3 cm and 10° is fine (the fit finds the sheet). Tape all four corners.
2. [ ] `python -m real.calibration.capture touches --arm left --sheet grid --profile <session>/profiles/am-arm200-left.profile.json --port <left port> --out <session>/left-grid.jsonl`
3. [ ] For each cross P1…P9 in turn: hold the **lower finger's tip edge** (the touch point) on the centre of the cross, coming in along the cross's blue arrow and tilted down by about the printed tilt (anything from 20° to 70°), touching the paper lightly. Keep still and press Enter. The tool reads the arm 10 times; if any joint moved by more than 3 ticks it asks again.

Every touch log keeps the raw encoder ticks with the profile the tool ran with. Use the wizard's profile (`<session>/profiles/am-arm200-<side>.profile.json`) for every capture of steps 1–3. The session steps decode the raw ticks with the profile the grid fit was made against (recorded in `grid-<side>.json`) and add the grid's offsets once, so a log captured through `<side>.grid.profile.json` gives the same answer; a log captured through any other profile is refused (the zero calibration changed after the grid touches: redo step 1).
4. [ ] Repeat 1–3 for the **right** arm: P5 on (+64, −10) mm, page top toward the left arm, `--arm right`, `right-grid.jsonl`.
5. [ ] Fit each arm: `python -m real.calibration.session grid --arm left --touches <session>/left-grid.jsonl --profile <session>/profiles/am-arm200-left.profile.json --out <session>` (and `--arm right`). The fit uses the stock jaws' touch point from the model by default. With Phase C's jaws fitted, pass their tip as `--tool-point=x,y,z` (metres in the wrist's `Fixed_Jaw` frame, from the gripper's build notes; write it with `=`, since a value starting with a minus sign would read as an option) to this and the next two `session` commands, and name it with `--tool` when capturing. The step refuses a value over 0.3 m (millimetres) and records the touch point in `grid-<side>.json`; the shared and camera steps refuse to run with another one.

Expected values and pass bars:

| Quantity | Expected (synthetic, run `20261204-145542-E-calib-study`) | Bar |
| --- | --- | --- |
| As-zeroed tip error (sheet pose fitted, offsets 0) | depends on the wizard's zeroing; with ±3° zeroing errors (PRIOR) the median of the worst cross is 12.1 mm (left) / 10.3 mm (right), and 8 / 14 of 100 trials stay within 5 mm | spec E3's bar: over 5 mm at any cross is reported (`needs_offsets`); the fitted offsets are applied either way |
| Tip error with the fitted offsets | worst cross 2.1 mm median, 2.8 mm 95th percentile, under the 1 mm touch-noise PRIOR | ≤ 5 mm at every cross (`after_max_mm`) |
| Tip error over the zone afterwards | 2.4 / 2.1 mm at the 95th percentile; a grid within 5 mm as zeroed would have left up to 11.8 mm without the offsets | not measured in the session |
| Offsets that the 9 touches determine | shoulder lift, elbow, wrist yaw, wrist roll (tip uncertainty ≤ 0.83 mm); wrist flex is weak (1.2 mm) | the report's `identifiability` block |
| Shoulder pan | not determined by the grid (a pan turn equals a turn of the sheet) | set in step 2 |

The step applies the fitted offsets even when every cross is within 5 mm as zeroed (decision 035). Wrist yaw and roll errors look like a small shift of the sheet at the crosses, which lie close together: in the study the grids within the bar were still 7.4–7.7 mm off over the zone (median), up to 11.8 mm, and 1.3–1.5 mm with the fit applied. On a pass the step writes `<side>.grid.profile.json`: the wizard's profile with new `zeroOffsetTicks` for the fitted joints. The step refuses a `--profile` other than the one the grid touches were captured with. A worst cross above 5 mm after the fit means a slipped or misread touch: the step prints `FAIL`, writes `grid-<side>.json` with `"pass": false` and **no profile**, and step 2 refuses that file. Look at `errors_mm`, re-touch that cross (see "Retrying a step") and re-run the fit into a new folder. Two failures in a row: stop and check the touch point and the profile's joint signs.

`--offset-rule over_bar` applies the offsets only when a cross is over 5 mm as zeroed (spec E3 read literally; decision 035 says when to use it). With it, a grid within the bar keeps its wrist errors, and a separation failure in step 2 may come from that arm rather than its base: re-run step 1 for it with the default rule before re-seating anything. In the study that rule made the shared step fail 17 of 100 trials instead of 11, 10 of them with bases truly within 5 mm (4 with the default rule).

## Step 2. Shared touches: base to base and the zone frame (torque off)

Purpose: both grippers touch the same 4 printed points to give the base-to-base transform (spec 9 E3), and through it the zone frame W the policy works in.

1. [ ] Lay the ChArUco sheet at the zone origin: its centre on the template's origin cross, page top toward the collar (+y). Tape it flat. This is placement **R0**. Do not move it until step 3's R0 image is taken.
2. [ ] `python -m real.calibration.capture touches --arm left --sheet board --profile <session>/profiles/am-arm200-left.profile.json --port <left port> --out <session>/left-board.jsonl` (labels T1–T4, then C1–C4; the wizard's profile, as in step 1).
3. [ ] Touch the crosses **T1–T4** (the four crosses around the board, 160 × 200 mm apart) and then the check corners **C1–C4** (b2, c3, b4, c5 in the margin's coordinates: where two black squares meet), tilted about 45°, heading away from the base. Same reading rules as step 1.
4. [ ] Same with the right arm (`right-board.jsonl`).
5. [ ] `python -m real.calibration.session shared --touches-left <session>/left-board.jsonl --touches-right <session>/right-board.jsonl --grid-left <session>/grid-left.json --grid-right <session>/grid-right.json --out <session>`

| Quantity | Expected (synthetic) | Bar |
| --- | --- | --- |
| Kabsch residual of the 4 shared points (both arms) | 1.5 mm RMS median, 2.4 mm 95th percentile | ≤ 3 mm RMS |
| Base separation against `models/rig/placement.json` (0.720 m) | touch noise alone scatters it by 0.78 mm (1σ); through the whole chain (grid offsets fitted from noisy touches and applied) the measured separation is off the true one by 1.3 mm RMS, up to 3.6 mm (100 trials) | ≤ 5 mm |
| Relative yaw of the two bases | spread 0.32° (1σ) from touch noise alone | reported; folded into the pan zeros |
| Each base origin in W against nominal, in 3-D | in the table plane it is exactly half the separation error (W is fitted to the two origins); its height in the chain is 0.8 mm median, 2.2 mm 95th percentile, 4.0 mm max | ≤ 5 mm |
| Each base's tilt against the sheet | 0.18° median, 0.37° 95th percentile, 0.62° max in the chain | ≤ 1° |
| Each arm's yaw in W against nominal → shoulder-pan correction | the pan zeroing error plus the base's turn on the template | ≤ 5° |

How often the step asks for a re-seat. With the bases drawn ±3 mm and ±1° off the template (PRIOR), 11 of 100 chain trials failed the separation bar. In 9 trials the true separation change was over 5 mm. The step flagged 7 of those 9 and passed 2 that were truly 5.2 mm off. It also flagged 4 trials whose true change was 3.5–4.7 mm (false re-seats). A reading near 5 mm is a coin toss; a re-seat repeats step 1 for that arm and step 2 for both arms (see "Retrying a step"), nothing else. No chain trial tripped the height, tilt or pan bars.

The zone frame W is realised from the two bases: their measured origins are put onto the nominal ones in `placement.json`. Each arm's remaining yaw is folded into its shoulder-pan zero (a turn of the base about its pan axis is exactly a pan offset). When the step passes it writes `<side>.calibrated.profile.json` (grid offsets plus the pan correction): import these into Simulo for the rest of the hardware phase. When it fails it writes `shared.json` with `"pass": false` and the failed bars in `check.failed`, and **no profile**; step 3 refuses that file. The step itself refuses a `grid-<side>.json` that did not pass, one given in the other arm's slot (`--grid-left` / `--grid-right`), and one fitted with another touch point than the step runs with. A separation error above 5 mm, a base origin more than 5 mm off in 3-D (its height) or a base tilted over 1° cannot be fixed by offsets: re-seat that base flat on the template and repeat steps 1–2 for it into a new folder (see "Retrying a step").

## Step 3. Camera extrinsics (camera only; arms parked, torque off)

Purpose: the camera's pose in W from the ChArUco board, cross-checked by gripper touches; residual ≤ 3 mm on the table plane (spec 9 E3).

The cross-check has two parts. At R0 both arms' touches of C1–C4 (step 2) are compared with where the camera puts those corners. The camera fit uses the same corners and R0 fixes its frame, so this part only checks the arms against each other at one spot: a camera tilted or turned about R0 still passes it. The second part, **away from R0**, is what tests the camera over the table: at each of R1–R4 the nearer arm touches C1 and C4 of the sheet after its image is taken. The fit leaves those placements free in x, y and yaw, so nothing ties where the camera puts these corners to where the arm finds them.

1. [ ] Park both arms out of the camera's view of the board (hand-guided, torque off).
2. [ ] With the board still at **R0**, capture a rectified left image (E1's camera service, factory calibration for the unit's serial number): `R0.png`.
3. [ ] For k = 1, 2, 3, 4: move the sheet to placement **Rk** of `charuco.PLACEMENTS_W` (R1 (−0.22, +0.20) m, R2 (+0.22, +0.20), R3 (−0.22, −0.20), R4 (+0.22, −0.20) from the zone origin; within 3 cm and 15° is fine). Keep the sheet flat, no shadow across it; tape it. Park both arms, capture `Rk.png`. Then, **without moving the sheet**, the nearer arm (left for R1 and R3, right for R2 and R4) touches C1 and C4 of the sheet: `python -m real.calibration.capture touches --arm <nearer> --sheet board --placement Rk --profile <session>/profiles/am-arm200-<nearer>.profile.json --port <its port> --out <session>/<nearer>-Rk.jsonl`. R3 and R4 lie about 0.2 m from the base: tilt the gripper steeper there (55–70°). If C1 is out of reach, slide the sheet up to 3 cm away from that base and retake `Rk.png` before touching. Park the arm again before moving the sheet.
4. [ ] Save the rectified left camera's intrinsics as `<session>/K.json` (`{"fx", "fy", "cx", "cy"}`).
5. [ ] `python -m real.calibration.session camera --intrinsics <session>/K.json --images R0.png R1.png R2.png R3.png R4.png --shared <session>/shared.json --touches-left <session>/left-board.jsonl <session>/left-R1.jsonl <session>/left-R3.jsonl --touches-right <session>/right-board.jsonl <session>/right-R2.jsonl <session>/right-R4.jsonl --out <session>`

| Quantity | Expected | Bar |
| --- | --- | --- |
| Corners found per image | 24 of 24 on renders | ≥ 6 per image (the tool refuses fewer) |
| Corner reprojection RMS | 0.07 px on renders; a real image will be worse (0.2 px PRIOR) | reported |
| Camera height above the table | about 0.94 m (decision 008) | reported; a few cm off means the platform moved |
| Cross-check at R0: camera back-projection of C1–C4 against both arms' touches, in W (8 touches) | 1.6 mm RMS median, 2.1 mm 95th percentile in the synthetic chain (100 trials) | **≤ 3 mm RMS** |
| Cross-check away from R0: C1 and C4 at R1–R4 against the nearer arm's touches (8 touches) | 2.1 mm RMS median, 2.9 mm 95th percentile, 4.1 mm max | **≤ 3 mm RMS** |
| Any single check touch | 3.4 mm median of the worst touch, 4.9 mm 95th percentile | over 5 mm → `RETOUCH`, or `FAIL` if the set's other touches are over 3 mm RMS without it or the touch was already re-touched |

The step refuses a `shared.json` that did not pass, before it reads an image. It prints `PASS`, `RETOUCH <arm> <label>, …` or `FAIL`, and exits 0 only on `PASS`. `RETOUCH` means re-touching the named points could pass the step: without them each set is within 3 mm RMS. In the synthetic chain a correct calibration gave 95 `PASS`, 3 `RETOUCH` and 2 `FAIL` in 100 trials; over the 89 trials whose shared step passed (the only ones the step would run on), 84, 3 and 2. The part away from R0 adds each arm's own error 0.3 m from R0 (the grid fit's leftover and the shared step's yaw) to the touch noise, so it sits closer to the bar.

What the part away from R0 catches, on the same chain's touches. A camera turned 1° about R0 (7.0 mm off at the zone's corners) was stopped in 100 of 100 trials (94 `FAIL`, 6 `RETOUCH`), and one tilted 3° about R0 (8.4 mm median) in 99 of 100 (69 `FAIL`, 30 `RETOUCH`). The part at R0 alone passed all of them. A camera fitted from the R0 image alone with 0.2 px corner noise was more than 3 mm off at a zone corner in 23 of 100 trials (up to 6.1 mm). The check stopped 8 of those 23; the part at R0 alone stopped none. Camera errors of a few millimetres hide in the arms' own 2 mm, so a PASS means camera and arms agree to the bar over the table, not that the camera alone is better than that.

On `RETOUCH`: re-touch the named point into a new log (`--labels`, see "Retrying a step") and re-run the step with that log after the old one. If the same point comes back over 5 mm, it is not a slip: the step then says `FAIL` itself. On `FAIL`: re-check the print scale, that no sheet moved between its touches and its image, and the touches of step 2; then redo step 3 into a new folder. If it fails again, stop and report the numbers (spec 11 step 4 refits the camera model; randomization uses twice the calibration residual, spec 8).

## Step 4. Servo-response logging, one arm at a time (torque ON)

Purpose: commanded against measured trajectories, to fit the sim actuators (gain, speed cap, deadband) until tracking error matches within 20% (spec 9 E3).

1. [ ] The agent writes each arm's plan before the session: `python -m real.calibration.servo_fit plan --arm left --out <session>/left-plan.json`. The plan starts at the arm's park pose (`models/rig/park_poses.json`), moves in a straight joint-space line at 0.3 rad/s to an excitation pose (gripper 0.15 m over the table, 0.25 m toward the zone, tilted 45°), then moves **one joint at a time**: steps of ±0.006 and ±0.012 rad, ±0.15 rad, and ±0.3 rad ramps at 1 and 2 rad/s, with holds between. Then it returns to park: 152 s (left) and 143 s (right). The whole path is collision-checked against the table and the other arm at its park pose (decision 006's checker; at least 0.33 m between the arms, and no arm box closer than 17 mm to the table).
2. [ ] Clear the table. Put the **other** arm at its park pose (torque off). The plan's collision check assumes it stays there. Whether an unpowered arm holds its park pose is UNVERIFIED: if it sags more than a few degrees, stop and tell the agent, who re-checks the plan with the other arm at its measured pose.
3. [ ] Hold the arm under test at its park pose by hand (torque off) and keep holding it until the tool says torque is on. The tool refuses to start if any joint is more than 0.1 rad (5.7°) from the park pose, and prints how far each joint is.
4. [ ] Connor at the power switch. Connor types: `python -m real.calibration.capture servo --arm left --profile <session>/left.calibrated.profile.json --plan <session>/left-plan.json --port <left port> --out <session>/left-servo.jsonl --hardware-session`
5. [ ] The tool seeds the goals with the arm's present pose and turns torque on (nothing snaps); the arm holds where it is. **Let go, step back, press Enter**: only then does it move. It closes the last few hundredths of a radian to the park pose at 0.3 rad/s, plays the plan and holds at its start pose. **Support the arm**, press Enter, torque goes off.
6. [ ] Same for the right arm.
7. [ ] `python -m real.calibration.servo_fit fit --arm left --log <session>/left-servo.jsonl --out <session>/servo-left.json` (and right). Like every step it refuses an `--out` that exists: a re-fit goes to a new file.

| Quantity | Expected (synthetic) | Bar |
| --- | --- | --- |
| Tracking error of Simulo's current actuator model against the real one | unknown; the synthetic servos differed by up to 32% | reported |
| Tracking error after the fit, sim against real | within 0.3% on a servo of the model's own form; within 7.1% on one with the bridge's acceleration ramp, which the model lacks | **within 20%** per joint |
| `speed_cap_binding` | true on every joint (the ramps reach 2 rad/s) | if false, the fitted cap is only a lower bound |

The fitted values are effective parameters of Simulo's actuator model, not datasheet numbers: with the servo's acceleration ramp the fit lowers the gain by up to 76% and the speed cap by up to 57% to match the tracking. They go into the refit (spec 11 step 4). Simulo takes `kp` per joint today, but `frictionloss` (the deadband) and the speed cap only per robot: per-joint values need a robot-sim change at the refit (decision 035).

Stop the step at once (power switch) on any sound of strain, a joint hitting its stop, or an arm moving toward the other arm or the camera platform. The bridge's own watchdogs stop it on overload or heat; the log keeps the `safety_estop` line.

## Retrying a step

No step overwrites a file, so a retry writes new files:

- **Re-touch one point.** Capture only that label into a new log, for example `python -m real.calibration.capture touches --arm left --sheet board --labels C2 --profile <session>/profiles/am-arm200-left.profile.json --port <left port> --out <session>/left-board-retouch1.jsonl`. Pass it to the session step after the original log: `--touches-left <session>/left-board.jsonl <session>/left-board-retouch1.jsonl` (the grid step's `--touches` takes several logs the same way). A later log replaces an earlier one label by label. Write the re-run's results into a new folder: `--out <session>/try2`, and point the next step at the files in it.
- **Re-seat a base.** Redo step 1 for that arm and step 2 for both arms (the shared step needs both arms' touches of the same sheet placement), all into `<session>/try2/`; give the shared step the other arm's `grid-<side>.json` from `<session>/`. Then step 3 from there.
- The servo plan is checked before anything connects: the capture tool refuses a plan for the other arm, one edited after `servo_fit plan` wrote it (checksum), or one that leaves `models/joint-limits.json`. If you need a different plan, ask the agent to write it.

## Files the session leaves

`<session>/`: `left-grid.jsonl`, `right-grid.jsonl`, `grid-left.json`, `grid-right.json`, `<side>.grid.profile.json`, `left-board.jsonl`, `right-board.jsonl`, `shared.json`, `<side>.calibrated.profile.json`, `R0.png`…`R4.png`, `left-R1.jsonl`, `right-R2.jsonl`, `left-R3.jsonl`, `right-R4.jsonl`, `K.json`, `camera.json`, `left-plan.json`, `right-plan.json`, `left-servo.jsonl`, `right-servo.jsonl`, `servo-left.json`, `servo-right.json`, any retry folders, and the phone video. The agent registers the session as `kind: calib`, phase `HW` lines in `experiments/registry.jsonl` and copies the residuals into `docs/report.md`'s E3 rows.
