# Calibrate session (spec 11 step 3; E3, decision 035)

This is the procedure for the hardware phase's **Calibrate** session. It runs after **Build** (both arms on the placement template, grippers fitted, camera on its platform) and **Measure** (no arms moving). It covers the four E3 calibrations of spec 9: grid touches per arm, shared-point touches, camera extrinsics and servo-response logging. The two-arm calibration wizard in Simulo (E2) comes first and is described in robot-sim. The 20-grasp test per gripper is the gripper's own procedure.

The software is `real/calibration/` (decision 035). Every step below was tested on synthetic touches and rendered images in study run `20261204-115636-E-calib-study` (numbers quoted as "expected" come from that run). None of it has touched a real arm yet.

## Session safety rules (every session)

- [ ] **Power switch within reach** of Connor for the whole session. It is the e-stop. Ctrl-C in the capture terminal also sends `estop`.
- [ ] **Clear workspace**: nothing on the table but the template, the sheet in use and the arms. No cables across the arms' paths.
- [ ] **Speed caps active**: the bridge runs with its defaults (torque cap 0.6, dead-man 700 ms, thermal and overload watchdogs). Do not start it with flags that raise `--torque-limit`, `--max-load` or `--max-temp`. `capture.py` adds its own caps: it never streams faster than 2.0 rad/s (the mirror's slew cap), ramps to the plan's start at 0.3 rad/s, and stops on any `safety_estop`.
- [ ] **Nothing moves until Connor starts it.** Touch steps never enable torque: Connor moves the arm by hand. The servo step moves one arm, and only after Connor has typed the command with `--hardware-session` and pressed Enter. The agent never runs a command that enables torque on its own.
- [ ] **Phone recording** running for the video (spec 10: calibration is a shot in the shot list).

## Before the session

- [ ] Print `hardware/calibration/grid-sheet-<paper>.pdf` (one sheet) and `charuco-board-<paper>.pdf` (one sheet) at **100 % / Actual size** on matte paper. Measure each scale bar: **100 mm ± 1 mm**, or reprint.
- [ ] Masking tape; a ruler; the calibration wizard done for both arms in Simulo (E2), each arm's profile exported to `<session>/profiles/am-arm200-<side>.profile.json`.
- [ ] The bridge running (`python -m bridge`), the pairing code at hand. The capture tool asks for it at a hidden prompt (or reads `BRIDGE_TOKEN`); it never prints or logs it.
- [ ] `<session>` is a new folder under `../bimanual-fold-raw/hw/calibrate/<date>/`. Every step writes its own files there and refuses to overwrite one.
- [ ] Python: the project venv plus `websockets` (the bridge's own dependency, `>=12.0` in robot-sim's `bridge/requirements.txt`), or the bridge's Python with this repo on `PYTHONPATH`.

## Step 1. Grid touches, one arm at a time (torque off)

Purpose: the gripper-tip error at 9 points of the printed grid after the wizard's zero calibration, and joint offsets if any error exceeds 5 mm (spec 9 E3).

1. [ ] Lay the grid sheet for the **left** arm as printed on it: cross P5 on template point (−63, −10) mm, page top pointing away from the left base (toward the right arm). Within 3 cm and 10° is fine (the fit finds the sheet). Tape all four corners.
2. [ ] `python -m real.calibration.capture touches --arm left --sheet grid --profile <session>/profiles/am-arm200-left.profile.json --port <left port> --out <session>/left-grid.jsonl`
3. [ ] For each cross P1…P9 in turn: hold the **lower finger's tip edge** (the touch point) on the centre of the cross, coming in along the cross's blue arrow and tilted down by about the printed tilt (anything from 20° to 70°), touching the paper lightly. Keep still and press Enter. The tool reads the arm 10 times; if any joint moved by more than 3 ticks it asks again.
4. [ ] Repeat 1–3 for the **right** arm: P5 on (+64, −10) mm, page top toward the left arm, `--arm right`, `right-grid.jsonl`.
5. [ ] Fit each arm: `python -m real.calibration.session grid --arm left --touches <session>/left-grid.jsonl --profile <session>/profiles/am-arm200-left.profile.json --out <session>` (and `--arm right`). The fit uses the stock jaws' touch point from the model by default. With Phase C's jaws fitted, pass their tip as `--tool-point x,y,z` (metres in the wrist's `Fixed_Jaw` frame, from the gripper's build notes) to this and the next two `session` commands, and name it with `--tool` when capturing.

Expected values and pass bars:

| Quantity | Expected (synthetic, run `20261204-115636-E-calib-study`) | Bar |
| --- | --- | --- |
| As-zeroed tip error (sheet pose fitted, offsets 0) | depends on the wizard's zeroing; with ±3° zeroing errors (PRIOR) the median of the worst cross is 12.1 mm (left) / 10.3 mm (right) | > 5 mm at any cross → offsets are fitted |
| Tip error after the fit | worst cross 2.1 mm median, 2.8 mm 95th percentile, under the 1 mm touch-noise PRIOR | ≤ 5 mm at every cross |
| Offsets that the 9 touches determine | shoulder lift, elbow, wrist yaw, wrist roll (tip uncertainty ≤ 0.83 mm); wrist flex is weak (1.2 mm) | the report's `identifiability` block |
| Shoulder pan | not determined by the grid (a pan turn equals a turn of the sheet) | set in step 2 |

If the as-zeroed error is ≤ 5 mm everywhere, no offsets are applied (`needs_offsets` false). Otherwise the step writes `<side>.grid.profile.json`: the wizard's profile with new `zeroOffsetTicks` for the fitted joints. A worst cross above 5 mm after the fit means a slipped or misread touch: look at `errors_mm`, re-touch that cross, re-run the fit. Two failures in a row: stop and check the touch point and the profile's joint signs.

## Step 2. Shared touches: base to base and the zone frame (torque off)

Purpose: both grippers touch the same 4 printed points to give the base-to-base transform (spec 9 E3), and through it the zone frame W the policy works in.

1. [ ] Lay the ChArUco sheet at the zone origin: its centre on the template's origin cross, page top toward the collar (+y). Tape it flat. This is placement **R0**. Do not move it until step 3's R0 image is taken.
2. [ ] `python -m real.calibration.capture touches --arm left --sheet board --profile <session>/left.grid.profile.json --port <left port> --out <session>/left-board.jsonl` (labels T1–T4, then C1–C4).
3. [ ] Touch the crosses **T1–T4** (the four crosses around the board, 160 × 200 mm apart) and then the check corners **C1–C4** (b2, c3, b4, c5 in the margin's coordinates: where two black squares meet), tilted about 45°, heading away from the base. Same reading rules as step 1.
4. [ ] Same with the right arm (`right-board.jsonl`).
5. [ ] `python -m real.calibration.session shared --touches-left <session>/left-board.jsonl --touches-right <session>/right-board.jsonl --grid-left <session>/grid-left.json --grid-right <session>/grid-right.json --out <session>`

| Quantity | Expected (synthetic) | Bar |
| --- | --- | --- |
| Kabsch residual of the 4 shared points (both arms) | 1.5 mm RMS median, 2.4 mm 95th percentile | ≤ 3 mm RMS |
| Base separation against `models/rig/placement.json` (0.720 m) | spread 0.78 mm (1σ) from touch noise alone | ≤ 5 mm |
| Relative yaw of the two bases | spread 0.32° (1σ) from touch noise alone | reported; folded into the pan zeros |
| Each base origin in W against nominal | 0.26 mm median, 0.76 mm 95th percentile from touch noise alone | ≤ 5 mm |
| Each arm's yaw in W against nominal → shoulder-pan correction | the pan zeroing error plus the base's turn on the template | ≤ 5° |

The zone frame W is realised from the two bases: their measured origins are put onto the nominal ones in `placement.json`. Each arm's remaining yaw is folded into its shoulder-pan zero (a turn of the base about its pan axis is exactly a pan offset). The step writes `<side>.calibrated.profile.json` (grid offsets plus the pan correction): import these into Simulo for the rest of the hardware phase. A base origin more than 5 mm off, or a separation error above 5 mm, cannot be fixed by offsets: re-seat that base on the template and repeat steps 1–2 for it.

## Step 3. Camera extrinsics (camera only; arms parked, torque off)

Purpose: the camera's pose in W from the ChArUco board, cross-checked by the gripper touches of step 2; residual ≤ 3 mm on the table plane (spec 9 E3).

1. [ ] Park both arms out of the camera's view of the board (hand-guided, torque off).
2. [ ] With the board still at **R0**, capture a rectified left image (E1's camera service, factory calibration for the unit's serial number): `R0.png`. Then move the sheet to each of the four other placements in `charuco.PLACEMENTS_W` (x ±0.22 m, y ±0.20 m from the zone origin; within 3 cm and 15° is fine) and capture `R1.png`…`R4.png`. Keep the sheet flat; no shadow across it.
3. [ ] Save the rectified left camera's intrinsics as `<session>/K.json` (`{"fx", "fy", "cx", "cy"}`).
4. [ ] `python -m real.calibration.session camera --intrinsics <session>/K.json --images R0.png R1.png R2.png R3.png R4.png --shared <session>/shared.json --touches-left <session>/left-board.jsonl --touches-right <session>/right-board.jsonl --out <session>`

| Quantity | Expected | Bar |
| --- | --- | --- |
| Corners found per image | 24 of 24 on renders | ≥ 6 per image (the tool refuses fewer) |
| Corner reprojection RMS | 0.07 px on renders; a real image will be worse (0.2 px PRIOR) | reported |
| Camera height above the table | about 0.94 m (decision 008) | reported; a few cm off means the platform moved |
| Cross-check: camera back-projection of C1–C4 against both arms' touches, in W | 1.6 mm RMS median, 2.0 mm 95th percentile in the synthetic chain | **≤ 3 mm RMS**; any single touch over 5 mm is re-touched first |

If the cross-check fails: re-check the print scale, that R0 did not move between the touches and the R0 image, and the touches of step 2; then redo step 3. If it fails again, stop and report the numbers (spec 11 step 4 refits the camera model; randomization uses twice the calibration residual, spec 8).

## Step 4. Servo-response logging, one arm at a time (torque ON)

Purpose: commanded against measured trajectories, to fit the sim actuators (gain, speed cap, deadband) until tracking error matches within 20% (spec 9 E3).

1. [ ] The agent writes each arm's plan before the session: `python -m real.calibration.servo_fit plan --arm left --out <session>/left-plan.json`. The plan starts at the arm's park pose (`models/rig/park_poses.json`), moves in a straight joint-space line at 0.3 rad/s to an excitation pose (gripper 0.15 m over the table, 0.25 m toward the zone, tilted 45°), then moves **one joint at a time**: steps of ±0.006 and ±0.012 rad, ±0.15 rad, and ±0.3 rad ramps at 1 and 2 rad/s, with holds between. Then it returns to park: 152 s (left) and 143 s (right). The whole path is collision-checked against the table and the other arm at its park pose (decision 006's checker; at least 0.33 m between the arms, and no arm box closer than 17 mm to the table).
2. [ ] Clear the table. Put the **other** arm at its park pose (torque off). The plan's collision check assumes it stays there. Whether an unpowered arm holds its park pose is UNVERIFIED: if it sags more than a few degrees, stop and tell the agent, who re-checks the plan with the other arm at its measured pose.
3. [ ] Hold the arm under test at its park pose by hand (torque off) and keep holding it until the tool says torque is on. The tool refuses to start if any joint is more than 0.1 rad (5.7°) from the park pose, and prints how far each joint is.
4. [ ] Connor at the power switch. Connor types: `python -m real.calibration.capture servo --arm left --profile <session>/left.calibrated.profile.json --plan <session>/left-plan.json --port <left port> --out <session>/left-servo.jsonl --hardware-session`
5. [ ] The tool seeds the goals with the arm's present pose and turns torque on (nothing snaps); the arm holds where it is. **Let go, step back, press Enter**: only then does it move. It closes the last few hundredths of a radian to the park pose at 0.3 rad/s, plays the plan and holds at its start pose. **Support the arm**, press Enter, torque goes off.
6. [ ] Same for the right arm.
7. [ ] `python -m real.calibration.servo_fit fit --arm left --log <session>/left-servo.jsonl --out <session>/servo-left.json` (and right).

| Quantity | Expected (synthetic) | Bar |
| --- | --- | --- |
| Tracking error of Simulo's current actuator model against the real one | unknown; the synthetic servos differed by up to 32% | reported |
| Tracking error after the fit, sim against real | within 0.3% on a servo of the model's own form; within 7.1% on one with the bridge's acceleration ramp, which the model lacks | **within 20%** per joint |
| `speed_cap_binding` | true on every joint (the ramps reach 2 rad/s) | if false, the fitted cap is only a lower bound |

The fitted values are effective parameters of Simulo's actuator model, not datasheet numbers: with the servo's acceleration ramp the fit lowers the gain by up to 76% and the speed cap by up to 57% to match the tracking. They go into the refit (spec 11 step 4). Simulo takes `kp` per joint today, but `frictionloss` (the deadband) and the speed cap only per robot: per-joint values need a robot-sim change at the refit (decision 035).

Stop the step at once (power switch) on any sound of strain, a joint hitting its stop, or an arm moving toward the other arm or the camera platform. The bridge's own watchdogs stop it on overload or heat; the log keeps the `safety_estop` line.

## Files the session leaves

`<session>/`: `left-grid.jsonl`, `right-grid.jsonl`, `grid-left.json`, `grid-right.json`, `<side>.grid.profile.json`, `left-board.jsonl`, `right-board.jsonl`, `shared.json`, `<side>.calibrated.profile.json`, `R0.png`…`R4.png`, `K.json`, `camera.json`, `left-plan.json`, `right-plan.json`, `left-servo.jsonl`, `right-servo.jsonl`, `servo-left.json`, `servo-right.json`, and the phone video. The agent registers the session as `kind: calib`, phase `HW` lines in `experiments/registry.jsonl` and copies the residuals into `docs/report.md`'s E3 rows.
