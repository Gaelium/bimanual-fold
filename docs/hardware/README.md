# Hardware kit (spec section 11)

Everything the hardware phase needs that does not wait on Phase D or E2, drafted on 5 Dec 2026 in the design phase.
The end of the design phase fills the rest (each session file says what is missing and what it waits on). Nothing has
been printed, built or bought, and the agent never buys: every bought part is on the [shopping list](shopping-list.md)
with its fetched price, and Connor approves before anything is bought (spec 2). The hardware phase starts with spec
13's hardware prompt; the agent walks Connor through these sessions one at a time and never commands the arms unless
Connor has started the session.

## The five sessions, in order

| # | Session | File | Arms | Ready now | Waits on |
| --- | --- | --- | --- | --- | --- |
| 1 | Build | [01-build.md](01-build.md) | unpowered; then one at a time, torque off, to set servo IDs and check that all seven answer | the procedure for the grippers (printing waits), camera platform, placement template, second arm, sensors (optional) | for the grippers, Gate C's sim rows passed (sim grasps, top layer, tilted pinch, servo load; spec 7: "Print only a design that has passed the sim checks in Gate C"; pending, decision 031); decision 031's six questions (answered 7 Dec 2026, decision 047; the silicone pad and the lowered gripper torque limit remain, below); the camera platform's clearance with the cloth jaws (below); Connor's approval of the BOMs (7 Dec 2026: nothing bought for now; the platform bought or built later, decision 047) |
| 2 | Measure | [02-measure.md](02-measure.md) | not moving | shirts, bending length, two-point hang, friction angle, ZED Mini captures, serial number | the shirts (on hand or bought) |
| 3 | Calibrate | [03-calibrate.md](03-calibrate.md) and its E3 steps in [calibration.md](calibration.md) | moved by hand (torque off), then one at a time for servo logging and the grasp test | grid, shared points, camera extrinsics, servo logging (decision 035); the wizard's steps; the gripper bench list and the 20-grasp test's bar | E2's two-arm panel and wizard (robot-sim PR #59, open. *7 Dec 2026:* merged into `feat/bimanual-fold` at `563ed53` on 5 Dec 2026 at 23:00 EST (6 Dec, 04:00 UTC); its record is [decision 039](../decisions/039-two-arm-estop.md). The Calibrate steps were not re-read against it); the cloth arms in Simulo (decision 031, question 2); the 20-grasp test's protocol (decision 031 gives only its bar) |
| 4 | Refit and recheck | [04-refit.md](04-refit.md) | none (the agent, with Connor nearby) | skeleton | Phase D's policy and gates, the measurements |
| 5 | Real trials | [05-trials.md](05-trials.md) | the policy, under the full safety stack | skeleton | Phase D, the Phase E readiness gate, E2, E4's real loop and trial runner |

## Every session

Each session file starts with this checklist (spec 11: "the power switch within reach, a clear workspace, the agent's
speed caps active, nothing moving until Connor starts it, and a phone recording for the video"):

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

## What is in the kit

| Spec 11 item | Where |
| --- | --- |
| Print files and BOMs for both grippers | `hardware/gripper/` (decision 031): `stl/`, `step/`, `bom.csv`, print and assembly in its README; which files to print for each arm: [01-build.md](01-build.md), section 2 |
| Print files and BOM for the camera platform | `hardware/camera-platform/` (decision 032): `stl/`, `step/`, `bom.csv`, README |
| The sensor recommendation | none yet: decision 033 is Proposed; its paired comparison needs Phase D's executor and expert. The candidates, priced and optional: `hardware/sensors/` and the [shopping list](shopping-list.md) |
| The placement template | `hardware/template/` (decision 007 on decision 020's zone; Accepted, already printable as tiled A4 and Letter PDFs) |
| Build notes for the second arm | [01-build.md](01-build.md), section 6; parts in `hardware/second-arm/bom.csv` |
| A procedure per session with checklists and expected values | the five session files above |
| The consolidated shopping list | [shopping-list.md](shopping-list.md), generated from the four source BOMs by `python -m hardware.shopping_list` |

Paths in backticks are in this repo unless they start with `robot-sim:` (robot-sim, branch `feat/bimanual-fold`, read
at `de51b86` on 5 Dec 2026; read only) or `AM-ARM:` (upstream AM-ARM at commit
`5b03af1ef6c80595bd988e0137cf8e7c35811eb6`, read on 5 Dec 2026). `<session>`, `<side>` and the like are placeholders.

`tests/test_hardware_kit.py` checks that every repo file these pages name exists (and every `robot-sim:` file at
`de51b86`, when that checkout is present, and every `AM-ARM:` path in upstream's file list at `5b03af1`, recorded in
`hardware/second-arm/upstream-tree-5b03af1.txt`), that each session file carries the checklist above verbatim, that every
shopping-list row matches its source BOM and the totals add up, that the expected values quoted from the CAD, the
profiles, the garment model and the material priors match their sources, and that Measure's capture script runs
against a fake camera.

## Open before the hardware phase

Questions for Connor, none decided here:

1. **Decision 031's six questions** (C5's mass basis; the slide gripper in Simulo and the bridge; R4's pad durometer;
   closing on bundles over 4.8 mm; Gate C's grasps without miss and slip randomization; the lower z-blades' buckling
   margin). Four of them (questions 1, 3, 4 and 6) can change a print file: [01-build.md](01-build.md), section 1.
   *Answered by Connor on 7 Dec 2026* ([decision 047](../decisions/047-connor-answers-7dec.md), answers 12–17; his answers are in
   [01-build.md](01-build.md)'s table). None of them changes a print file. Still to do: the silicone pad, designed and
   priced before the hardware phase, and the lowered gripper torque limit, if Gate C's sim grasps hold at about 10 N
   (both below); weigh the printed jaw on the bench ([03-calibrate.md](03-calibrate.md), step 6).
2. **The 12 V supply for the second arm.** Upstream's BOM lists a 4 A adapter; robot-sim's bridge README asks for about
   8–10 A of headroom for a 7-servo 12 V STS arm. Which supply the built arm uses is UNVERIFIED.
3. **The second arm's servo gains.** The built arm's servos carry P=32, D=64 (D=128 on servos 2–3), I=0 in EEPROM
   (`robot-sim:packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`); new servos ship with P=32, D=32, I=0 (the
   bridge's README). Set the second arm's to match, or leave them and let the servo fit (Calibrate, servo-response
   logging) measure each arm as it is?
4. **The sensor provisions in the gripper do not match decision 033's candidates.** Decision 031's jaw has a pocket for
   Pololu #2490 (VL53L0X) and one magnetometer carrier per gripper; decision 033's priced options are the VCNL4040,
   VL6180X and VL53L4CD boards behind a window, a magnetic pad with two MLX90393 per gripper, and a gap gauge. Whether
   the option decision 033 recommends fits decision 031's jaw is UNVERIFIED (decision 031 already notes that the ToF
   pocket faces the grip flexure, not the pinch region).
5. **The shirts**: the calibration shirt (the target, Gildan 5000B youth XS: decisions 005 and 020) and an unseen second
   shirt of similar size, both in a solid colour that contrasts with the surface. Whether Connor has them is
   UNVERIFIED; no price was fetched. A cut-strip bending test would need a third shirt of the same blank (decision 026).

Design-phase work the kit waits on (not done by this item):

- *Added 7 Dec 2026 (Connor's answers, [decision 047](../decisions/047-connor-answers-7dec.md)):*
  - **The silicone pad** (answer 14): designed for both fingers, the lower one's dovetail included, and priced at
    fetched prices before the hardware phase. Not done; nothing is bought.
  - **The gripper's torque limit** (answers 15 and 17): lowered so that the grip force tops out near 10 N, only if Gate
    C's sim grasps hold at that force. Gate C's sim item sets and tests it, or reports back to Connor. Not done.
  - **The camera platform** (answer 18): nothing bought now. Connor may buy decision 032's parts later or build his own
    stand to the requirements in [01-build.md](01-build.md), section 3 ("Building your own stand"). The designed stand
    stays the sim's model.
  - **The work surface** (answer 19): he believes it is plain, smooth wood, the stereo matcher's weak case in sim; E1's
    real empty-surface captures decide ([02-measure.md](02-measure.md), step 5).

- **The camera platform's clearance with the cloth jaws.** Decision 008's envelope, footprint and park poses, and
  decision 032's clearance checks, were computed with the stock jaws; both decisions say Phase C's jaws re-run them
  (decision 031 did not; decision 032 lists it under "What would reverse it"). Until that runs, the platform's place on
  the template and the park poses are not confirmed for the cloth gripper.
- Phase D (the policy, its gates S1–S3, Gate C's cloth rows), E2 (robot-sim PR #59), E4's real loop, the trial runner
  and the Phase E readiness gate. *(7 Dec 2026: robot-sim PR #59 merged into `feat/bimanual-fold` at `563ed53` on
  5 Dec 2026 at 23:00 EST (6 Dec, 04:00 UTC); its record is [decision 039](../decisions/039-two-arm-estop.md), with
  two questions for Connor open.)* *(Later on 7 Dec 2026: Connor answered those two and PR #59's questions 1 and 3–7,
  [decision 047](../decisions/047-connor-answers-7dec.md), answers 4–11. Two robot-sim items build them, two-arm first; not yet built.)*
  *(Built later on 7 Dec 2026: robot-sim PRs #65 and #66, merged into `feat/bimanual-fold` at `bb6124e` and
  `170a21a`; decision 039, follow-ups 3 and 4. The kit's steps were not re-read against them.)*
- *Added 7 Dec 2026, for the next pass over the kit:* the every-session checklist still says
  `packages/robot-sim-bridge/docs/two-arms.md` is "on its branch" (PR #59's). Since `563ed53` the file is on
  `feat/bimanual-fold`. The checklist is one block, verbatim in this page and the five session files
  (`tests/test_hardware_kit.py`), so the next pass changes all six copies together.
