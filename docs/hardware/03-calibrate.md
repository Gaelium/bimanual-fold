# Session 3: Calibrate (spec 11, step 3)

Spec 11: "the per-arm calibration wizard, grid touches, shared-point touches, camera extrinsics, servo-response
logging, and the 20-grasp test per gripper." Spec 9 E3 sets the bars. The four E3 calibrations have their own full
procedure, [calibration.md](calibration.md) (decision 035, merged with E3); this page puts them in session order
between the wizard, which comes first, and the gripper's bench work, which comes last, and does not repeat them.

<!-- every-session checklist: tests/test_hardware_kit.py checks that each session file carries it verbatim -->
- [ ] **The power switch within reach** of Connor for the whole session. It is the e-stop (spec 9, E4). Stop a bridge
      with Ctrl-C: that runs its shutdown, which cuts its arm's torque; a closed terminal window or a killed process
      leaves its arm powered (robot-sim PR #59, `packages/robot-sim-bridge/docs/two-arms.md` on its branch).
- [ ] **A clear workspace**: nothing on the work surface but what this session uses; no cables across an arm's path.
- [ ] **The agent's speed caps active**: every bridge at its defaults or stricter (torque cap 0.6, 700 ms dead-man,
      the mirror's slew cap; RULES). With two arms, each bridge also runs `--watchdog-ms 450` (decision 039, robot-sim
      PR #59). Never the bring-up log's `--torque-limit 0.9`
      (`robot-sim:packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`).
- [ ] **Nothing moves until Connor starts it.** The agent never runs a command that enables torque on its own.
- [ ] **A phone recording** running for the video (spec 10).
<!-- end every-session checklist -->

Paths in backticks are in this repo unless they start with `robot-sim:` (robot-sim, branch `feat/bimanual-fold`, read
at `de51b86` on 5 Dec 2026; read only).

## What this session waits on

| Needed | Status on 5 Dec 2026 | Steps it blocks |
| --- | --- | --- |
| Simulo's two-arm Real Robot panel: a tab per arm with its own wizard, one bridge per arm, a fault on either stops both (E2, decision 039) | robot-sim PR #59, open when this page was read at `de51b86`. *7 Dec 2026:* merged into `feat/bimanual-fold` at `563ed53` on 5 Dec 2026 at 23:00 EST (6 Dec, 04:00 UTC); its record is [decision 039](../decisions/039-two-arm-estop.md). This page's steps were not re-read against it | 1, 6, 7 |
| A Simulo project with the cloth arms: the slide gripper of `models/rig-cloth` in Simulo and the bridge | decision 031, question 2 (Connor's); robot-sim's "Bimanual T-shirt fold" example loads `models/rig` with the stock jaws (decision 025) | 1, 7 |
| How a real grasp is commanded and scored | not written (step 7) | 7 |
| The servo plan and the camera platform with the cloth jaws: `servo_fit plan` checks collisions on the stock-jaw arms (`real/calibration/servo_fit.py` composes `training.kinematics.rig`), and the platform's clearance re-run for the cloth jaws is pending (decisions 008, 032) | not re-run | 5 |

## Before the session

- [ ] Build and Measure done: both arms on the template with their cloth grippers, the camera on its platform, Measure's
      captures taken ([01-build.md](01-build.md), [02-measure.md](02-measure.md)).
- [ ] `<session>` is a new folder `../bimanual-fold-raw/hw/calibrate/<date>/` ([calibration.md](calibration.md), Before
      the session; its other items apply too: the printed grid sheet and ChArUco board with their scale bars checked,
      each base standing directly on the template).
- [ ] **One bridge per arm**, each in its own terminal, each with its own pairing code (robot-sim PR #59; this kit puts
      the left arm on 8765 and the right on 8766, a labelling only):

```sh
python -m bridge --ws-port 8765 --watchdog-ms 450   # left arm (the built one, 01-build.md section 6)
python -m bridge --ws-port 8766 --watchdog-ms 450   # right arm
```

- [ ] A capture step of [calibration.md](calibration.md) connects to an arm's bridge itself (`real/calibration/capture.py`,
      `--url`, default `ws://127.0.0.1:8765`): for the right arm add `--url ws://127.0.0.1:8766`. The bridge calls
      itself a single-client local bridge (`robot-sim:packages/robot-sim-bridge/bridge/server.py`) and cuts torque
      when its client drops: disconnect that arm in Simulo before a capture step uses its bridge. What a bridge does
      with a second client is UNVERIFIED.

## Step 1. The calibration wizard, one arm at a time (torque off)

robot-sim's wizard (`robot-sim:packages/robot-sim-bridge/docs/profiles-and-calibration.md`, Calibration), in each arm's
tab of the Real Robot panel (PR #59):

1. [ ] Connect the arm, torque off. The bridge's terminal shows no `VOLTAGE SAG` line (it warns below 9.5 V; the built
       arm's rail read 11.7–12.5 V in its T2 session, `robot-sim:training/rl/artifacts/reach-v1/hardware_session.json`).
2. [ ] **Range sweep:** move each joint by hand through its travel. The wizard records the readings; the profile's
       tick limits then come from the joint's model range around the zero, not from this sweep (`applyCalibration`).
3. [ ] **Zero:** pose the arm at the model's home pose and capture. For the cloth gripper q = 0 is the jaw fully open,
       48 mm (`models/profiles/am-arm200-<side>-cloth.profile.json`, `simJointRange` 0–0.052 m), and its open reading
       must leave 2712 ticks before the encoder's end in the closing direction ([01-build.md](01-build.md), section 2,
       step 5). How the wizard handles a slide gripper is decision 031's question 2.
4. [ ] **Directions:** the left arm's signs are the built arm's (decision 002). The right arm's, (1, −1, −1, 1, 1, 1,
       1), are a prior until this calibration. The wizard's Dir button flips one. robot-sim's bring-up log trusts a
       direction observation only with a single joint moving
       (`robot-sim:packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`, fix 4). A wrong sign also shows in step 2's
       grid fit ([calibration.md](calibration.md): two failures in a row, check the signs).
5. [ ] **Finish** (the wizard stores each servo's homing offset as a fingerprint; a later mismatch blocks mirroring
       until recalibration). Export the profile to `<session>/profiles/am-arm200-<side>.profile.json`.

Expected values: none from the design. The zero ticks and homing offsets belong to each unit.

## Steps 2–5. E3: grid, shared points, camera, servos

Run [calibration.md](calibration.md) steps 1–4 as written there, with two additions for the cloth gripper:

- **Touch point.** Every capture takes `--tool cloth_lower_tip_edge` and every `session` command
  `--tool-point=-0.011,0,0.104`: the lower finger's outer tip edge in the `Fixed_Jaw` frame, in metres
  (`hardware/gripper/model.py`, `TIP_POINT_F_M`; the grip plane at x = −10 mm, the 1.0 mm wedge tip, the fingertip
  plane at z = 104 mm). Without it the fit uses the stock jaws' point (`real/calibration/arm.py`).
- **Touch lightly.** The lower finger rides on its z-flexure, 1.37 N/mm (decision 031): every newton of touch moves
  the tip about 0.7 mm back along the approach axis, against the fit's 1 mm touch-noise prior (decision 035).

| Step ([calibration.md](calibration.md)) | Arms | Bar (spec 9 E3, decision 035) | Expected (synthetic, run `20261204-145542-E-calib-study`) |
| --- | --- | --- | --- |
| 1 Grid touches, each arm | by hand, torque off | ≤ 5 mm at every cross after the fitted offsets | worst cross 2.1 mm median, 2.8 mm 95th percentile |
| 2 Shared touches | by hand, torque off | Kabsch residual ≤ 3 mm RMS; base separation within 5 mm of 0.720 m; each base origin ≤ 5 mm in 3-D; tilt ≤ 1°; yaw ≤ 5° | 1.5 mm RMS median; separation off by 1.3 mm RMS |
| 3 Camera extrinsics | parked, torque off | cross-checks at R0 and away from R0 each ≤ 3 mm RMS; no touch over 5 mm | 1.6 and 2.1 mm RMS median; camera about 0.94 m above the table (decision 008) |
| 4 Servo-response logging | one arm at a time, **torque on**, started by Connor | sim tracking error within 20% of real per joint after the fit | within 0.3–7.1% on synthetic servos |

The camera platform's checks that need the arms: **H3** (the board's corners shift ≤ 1 px while an arm runs and when it
parks) starts with step 5's servo runs and finishes in the first trial; **H7** (drift ≤ 1 px after 24 h and 7 days)
takes its reference at this calibration (`hardware/camera-platform/README.md`, Hardware-phase checks). Where a board can
stay untouched for 7 days while the trials use the table is not settled (UNVERIFIED).

## Step 6. The gripper bench list, each gripper

`hardware/gripper/README.md`, Bench list (decision 031, What would reverse it). Decision 031 lists what to measure and
what the design predicts; it does not write a method for most items, and none is invented here. Record each reading
with its tool and the gripper's side in `<session>/bench-<side>.json`.

| Item | Design value (decision 031) | Bar | Method |
| --- | --- | --- | --- |
| Pad friction on the calibration shirt | none (no fetched source for TPU or silicone on cotton) | C3: µ ≥ 1.2 | not written |
| Printed jaw mass (added 7 Dec 2026: Connor's answer 12, [decision 047](../decisions/047-connor-answers-7dec.md)) | one gripper's new printed parts with screws and nuts, servo excluded: 110.19 g on the print estimate, 136.28 g solid ([01-build.md](01-build.md), section 2) | none: C5 is read on the printed basis and the overrun accepted; the reading goes into the refit | weighed before assembly (Build, section 2); no scale or resolution is set |
| Pad durometer | printed TPU 95A | R4 asks 30–50A (question 3: a bonded 40A silicone pad is the alternative; Connor accepted 95A for the first print on 7 Dec 2026, and the silicone pad is to be designed and priced before the hardware phase, decision 047) | not written |
| Horn screw engagement | an M3 × 20 reaches 6.3 mm past the horn face | holds; checked at assembly ([01-build.md](01-build.md)) | at assembly |
| Deck screw pull-out (M3 thread-formed into 2.6 mm PETG pilots) | none | no number set | not written |
| Grip force at 4 mm overtravel, and the flexure's stop | 6.7 N (k = 1.68 N/mm); stop at 8.8 mm | C4: 5–15 N at the pads | spring scale (gripper README) |
| Flexure fatigue | grip flexure 1.2% strain per empty close, 2.35% on four layers, 2.7% at its stop; lower z-flexure up to 1.9% per 3 mm press; yield 3.1% | survives at least the closes the hardware phase plans (about 8 per arm per Tier-1 fold, times the 20 trials and their practice runs) | cycle at the four-layer strain (gripper README); count not fixed |
| Both fingers at 15 N, held at the pads and at the tips | z-flexures at 0.51 and 0.54 of their sway loads; the lower pair's more compressed blade at 0.92 of its Euler load with the force at the tips (question 6) | neither finger buckles or twists; never close on more than 4.8 mm of cloth while the servo could push past about 16 N | measure the printed blade thickness (1.0 mm lower z, 0.8 mm grip x, 1.0 mm upper z), the lower tip's deflection and the jaws' parallelism at 15 N at the tips |
| Wrist load of a 3 mm press on the real table | `wrist_flex` ≤ 0.43 of stall in the sim presses, with MuJoCo's default µ = 1 (a prior) | C2: no stall of the gripper or wrist servos | read the bridge's load telemetry during the press |

The items that close the jaw or press on the table run with torque on: Connor starts each one.

## Step 7. The 20-grasp test, each gripper (Gate C, bench row)

As written in decision 031 (Gate C protocol) and `docs/paper/experiments.md`: "20 real pinch grasps on the calibration
shirt, after the gripper is printed and the bench list in `hardware/gripper/README.md` is measured." Bar: "≥ 18
succeed; no jams or overload trips". Spec 11 asks for the test per gripper, so each gripper gets 20 grasps and must
reach 18.

Not specified anywhere yet, so not written here; the end of the design phase fills these before the session:

- where on the shirt the grasps aim and at which pitches (the sim rows draw edges, corners and folds, and the tilted
  pinch bins by pitch: decision 031);
- how a grasp is commanded on the real arm (Phase D's executor primitive through Simulo's mirror, which needs E2 and
  E4) and whether the other arm stays parked;
- what counts as a success on the bench (the sim rows count a capture when the target is held within 1 cm of the jaw
  after a 10 cm lift and a 2 s hold; whether the bench uses the same rule is not decided);
- how a jam is recognised and recorded (an overload trip is the bridge's `safety_estop` line).

Record each grasp (gripper, number, target, outcome, any trip) in `<session>/grasps-<side>.jsonl`, with the phone
video. The result also measures spec 6's grasp miss and slip rates for the refit ([04-refit.md](04-refit.md)).

## After the session (the agent)

Register the session (`kind: calib`, phase `HW`, `experiments/registry.jsonl`); copy the E3 residuals into
`docs/report.md`'s E3 rows and the bench result into Gate C's bench row; keep every file, passed or failed. The files
the E3 steps leave are listed in [calibration.md](calibration.md); this session adds `<session>/profiles/`,
`bench-<side>.json` and `grasps-<side>.jsonl`.
