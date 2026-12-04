# 031 — Cloth gripper: a rack-and-pinion parallel jaw with a 1 mm wedge, printed flexures for give and grip force, and arm model variants

- **Date:** 2026-12-04
- **Phase:** C (spec 7: cloth gripper; Gate C's cloth-free checks)
- **Status:** Accepted as the Phase C design, **Gate C pending**: the cloth checks (500 sim grasps, top layer only, the tilted pinch on cloth, servo load over Tier-1 episodes) wait for Gate B's cloth and Phase D's expert; their protocol is written ([experiments](../paper/experiments.md), Gate C). Nothing is printed or bought. Four questions for Connor (section 8).
- **Made in Connor's place:** yes, every choice below except the tilted-pinch design input and its Gate C check (Connor, 4 Dec 2026, Q2 option (d)).
- **Commits / runs:** PR `design/gripper`. Sources `hardware/gripper/` (`cad/`, `model.py`, `checks.py`, `sim_checks.py`, `build.py`); model variants `models/am-arm200-{left,right}-cloth/`, `models/profiles/am-arm200-{left,right}-cloth.profile.json`, `models/rig-cloth/`; tests `tests/test_gripper_cad.py`, `tests/test_gripper_checks.py`, `tests/test_gripper_model.py`; run RUN_ID.

## Context

Spec 7 asks for a new parallel-jaw gripper per arm, designed in build123d and driven by the arm's STS3215 (ID 7), meeting robot-sim's `END-EFFECTOR-REQUIREMENTS.md` R1–R8 and the cloth requirements C1–C8, with STEP/STL, renders, a BOM, assembly steps and URDF updates for both arms.

Connor's 4 Dec answer added a design input (Q2 option (d)). robot-sim #58 found that with the stock jaw a tilted pinch catches no flat cloth: at 80° the fixed jaw's outer edge sits 3.2 mm below the bottom of the grasp volume. The arms reach straight down only near their bases, so some picks are tilted. The new jaw must, at every pick pitch the Tier-1 fold needs, with the tip on the table, reach a single cloth layer lying on the table; and "catches flat cloth on a tilted pinch" becomes part of Gate C's sim-grasp check (SPEC Amendments, 4 Dec).

The stock jaw is a fin on the gripper body and a jaw on the servo horn that swings through an arc (R1 fails); the fin is 24.3 mm thick at its tip (C1 fails), its channel opens 26–27 mm (R2 fails), and a tilted pinch misses flat cloth (above).

## Options

1. **Keep the stock jaw** with new pads. Fails R1, R2, C1 and the tilted pinch (the stock grasp volume's floor is 1.1 mm above its lowest point at 85°, 3.2 mm at 80° and 16.5 mm at 45°; section 5).
2. **A. Rack and pinion (chosen).** The servo turns a pinion on its own horn; a rack on a carriage slides on the deck and carries the upper finger. Linear, parallel by construction (R1), one moving link.
3. **B. Parallelogram (dual crank).** The horn drives one crank of a parallelogram whose coupler carries the upper finger. Parallel faces, fewer sliding surfaces, lighter (no deck rails or rack). But the finger moves on an arc: the gap and the finger's height along the approach axis change together, so a closing finger also drops or rises at the tips. In the model it needs a second joint tied to the first (a mimic or equality constraint), which Simulo's URDF loading path does not express (robot-sim keeps one actuated joint per servo and passes URDF joints through; R8/section 4 allow no profile change beyond the gripper entry). Not built.
4. **C. Bought parallel gripper modules** (END-EFFECTOR-REQUIREMENTS section 6). None was found that takes the STS3215 and a 1 mm wedge without a new transmission; not priced.

## Decision

Option A. The design (`hardware/gripper/README.md` has the drawings, print and assembly):

- **Transmission.** The stock body stays below its fin (cut at z = 35 mm in the jaw frame F), with the servo, the wrist-roll horn and the gripper servo's horn where the arm has them. A 20-tooth module-1.25 pinion (pitch radius 12.5 mm) on the horn drives a rack on a carriage that slides on the edges of a deck screwed to the body. The gap between the pads is 48 mm open (R2) and 0 at contact (R7); the servo closes 4 mm past contact.
- **Lower finger.** A wedge 1.0 mm thick at the tip with a 12° included angle (C1), its grip face flat and in the stock grip plane (x = −10 mm), on a pair of 1.0 mm PETG blades (z-flexure, 1.37 N/mm, 4.5 mm travel, the deck is its stop). The last 10 mm are bare; a 2 mm TPU pad sits flush above.
- **Upper finger.** Screwed to the carriage. An x-flexure (0.8 mm blades, 1.68 N/mm, a hard stop at 8.8 mm) is the grip spring; a z-flexure (0.8 mm blades, 0.76 N/mm, 3.5 mm) gives at the table. Its TPU pad sits 0.5 mm proud on a replaceable carrier in a dovetail.
- **Sensors (decision 033 decides).** The lower finger has a pocket and cable path for a time-of-flight board (Pololu #2490, envelope from its page); a second carrier takes a magnetometer board (Adafruit #4022; board size UNVERIFIED, a 20 × 13 × 2.6 mm allowance) under a magnetic-elastomer pad. The base design uses neither.
- **Materials.** PETG (Prusament data sheet: 1.27 g/cm³, printed in-plane modulus 1.5 GPa, yield 47 MPa) and TPU 95A pads (Ultimaker data sheet: 1.22 g/cm³, Shore 95A). Fasteners M3 only (C6), prices fetched from Pololu.
- **Model variants (C8).** New files only. The stock URDFs with the two jaw links replaced (explicit primitives: 8 on `Fixed_Jaw`, 7 on `Moving_Jaw`), visual meshes from the CAD, inertials from the CAD (solid at the data-sheet densities, the heavier bound, plus every screw at a steel prior), the gripper joint prismatic (q = closing travel, 0–0.052 m) and the camera link removed (C7 does not apply: decision 008 put the camera on a fixed platform). The rig manifest variant `models/rig-cloth/rig.json` puts them at the rig's base poses; `models/rig` and the stock arms are unchanged.

## Evidence: the cloth-free checks

Static checks run on the exported files (`hardware/gripper/checks.py`, asserted in the tests); the MuJoCo checks are one registered run, RUN_ID (`hardware/gripper/sim_checks.py`; summary in `hardware/gripper/results/sim_checks.json`, everything in the raw folder).

| Check | Bar | Result |
| --- | --- | --- |
| C1 tip | ≤ 1.5 mm, 10–15° | **PASS**: measured on the exported lower finger along five lines across its width: 1.01 mm at 0.05 mm below the tip plane (1.00 mm designed), 12.0° included angle |
| C2 give | pressing the tip 3 mm below the table stalls neither gripper nor wrist servo | **PASS** in MuJoCo: the variant arm with both finger z-flexures as sprung slides (stiffness from the cited modulus, stops at their travel) presses at every measured pitch (PRESS_TILTS), open and closed: no servo reaches its cap, wrist at most PRESS_WRIST of stall, gripper at most PRESS_GRIP; the lower flexure takes PRESS_DEFL mm, the table PRESS_FORCE N. Rigid fingers in the same presses push 8–13 N into the table and load `wrist_flex` up to 0.38 of stall (no flexure, the servo's own position error takes the 3 mm). Analytic: 3 mm at 45° is 4.24 mm on the lower flexure, inside its 4.5 mm, at 1.9% strain (yield 3.1%) |
| C3 pads | TPU or silicone, µ ≥ 1.2 vs cotton, closing to 0 mm | **Geometry PASS, µ UNVERIFIED**: TPU 95A, 2 mm; the pads meet at 0.000 mm over z 86.7–93.9 mm; the closing command goes 4 mm past contact into the grip flexure; the bare tips stay 0.5 mm apart (R7 ≤ 1.2 mm). No fetched source gives µ of TPU or silicone on cotton: a bench item |
| C4 grip force | 5–15 N at the pads under the torque cap | **PASS for bundles up to 4.8 mm** (five layers of the 0.919 mm training cloth): k = 1.68 N/mm × (4 mm + bundle): 6.7 N empty, 8.3 N one layer, 12.9 N four layers (the hem fold's corners), 14.4 N five; servo torque 0.08–0.18 N·m, 5–10% of the 1.765 N·m cap. Thicker bundles reach the flexure's stop, after which the force is the servo's position loop up to the cap (141 N): the expert must not close on more than 4.8 mm |
| C5 mass | ≤ today's jaws + 20% | **PASS on solid material (+19.3%), FAIL on a print estimate (+65%)**: new printed parts 124.8 g solid + 11.4 g screws and nuts = 136.2 g against today's body and moving jaw, 114.2 g solid PETG (camera mount and screws not counted: the harshest like-for-like). At 4 walls of 0.45 mm and 20% infill (voxel estimate, same model for both): 110.1 g against 66.6 g. The thin flexure parts print solid; the stock's bulky parts are mostly infill. Question 1 |
| C5 wrist load | wrist servos < 60% of stall | Gravity over decision 003's 20,000 poses (seed 0, planning limits): `wrist_flex` at most GRAV_WF of stall (stock rig arm GRAV_WF_STOCK), `wrist_yaw_joint` GRAV_WY (GRAV_WY_STOCK). In every simulated fold: pending (Gate C) |
| C6 printable | no supports on functional faces, M2/M3, README | **PASS**: 0 mm² of overhang steeper than 45° on grip, wedge, pad, dovetail, tooth and rail faces of every part in its print orientation (measured on the STL); other overhangs are short bridges; M3 only |
| C7 camera mount | only if Phase A chose a gripper mount | **Not applicable**: decision 008 put the ZED Mini on a fixed platform. The variant drops the stock gripper camera link |
| C8 sim model | ≤ 8 primitives per link, visual meshes, CAD inertia | **PASS**: 8 and 7 primitives, CAD visual meshes, inertials from the CAD at the cited densities (solid) plus screws; composes into `models/rig-cloth/rig.xml`; both arms hold park with no contact |
| Tier-1 pick pitches (design input) | measure | All PITCH_JOBS picks (15 fold picks × 17 zone samples, hem centre by both arms) solved with the fingertip on the table: steepest feasible pitch 90° for PITCH_90, down to PITCH_MIN° (histogram PITCH_HIST). The top-down picks are the armpits, sleeve tips, top sleeve hems and the right hem; the hem centre (0.35–0.49 m from either base) needs 50–90° |
| Tilted pinch (Gate C, added 4 Dec) | at each measured pitch, tip on the table, the grasp zone reaches one layer | **PASS (geometry)**: at all PITCH_JOBS pick poses a 0.8 mm plate on the table overlaps the grasp volume (decision 006's exact box distance). By geometry the volume's floor is 0 mm above the tip at 45° and below it at every steeper pitch; the stock jaw's is 3.2 mm at 80° (reproduces robot-sim #58) and 16.5 mm at 45°. With the tip on the table the gripper body keeps decision 006's 5 mm table margin down to 50° (5.6 mm; 0.7 mm at 45°): the measured pitches never go below 50° |

R1–R8 (`END-EFFECTOR-REQUIREMENTS.md`): R1 parallel (linear rack) PASS; R2 48 mm ≥ 45 mm PASS; R3 ±5 mm capture at approach: the 48 mm opening leaves ≥ 5 mm a side for a single pinch; R4 pads 2 mm thick PASS, durometer **deviation** (95A printed vs 30–50A; the carrier takes a bonded 40A silicone pad instead, not priced) and µ UNVERIFIED; R5 5–15 N, spring-limited, PASS up to 4.8 mm bundles; R6 thin, flat, pad faces 15 mm high plus 10 mm bare (25 mm) PASS; R7 0 mm at the pads PASS; R8 servo channel 7, same bus PASS, but the profile entry is read for a slide (question 2).

What the cloth-free checks do not show: whether cloth jams in the rails or under the 0.5 mm proud pad, whether the wedge slides under a real layer without snagging, the pad's friction, and the servo load over whole folds. Those are Gate C's cloth checks and the bench. The variant arm's self-collision on CAD meshes was not checked (the placement study's checker loads the stock meshes); the camera coverage and park poses were found with the stock jaws (decision 008) and are not re-run here (the camera-platform item, decision 032).

## What would reverse it

- Gate C's cloth checks failing with this jaw where a parallelogram or a bought module would pass (for example jams of cloth in the rails, or the 0.5 mm proud pad making the tips miss single layers on the bench).
- Connor reading C5 on the print basis and not accepting the overrun (question 1), if no lighter rack design meets it.
- Simulo or the bridge refusing a slide gripper under the profile's keys (question 2): then option B, or a revolute model of the pinion with the rack's geometry, would be needed.
- The bench (µ, pad durometer, horn screw engagement, deck screw pull-out, flexure fatigue) failing in the hardware phase.

## Questions for Connor

1. **C5's basis.** Is "today's jaws plus 20%" the CAD solid mass (this design +19.3%, PASS) or the printed mass (+65% on a 4-wall, 20%-infill estimate, FAIL)? The wrist's gravity load rises from GRAV_WF_STOCK to GRAV_WF of stall, far under 60%. If the printed basis holds, the options are a lighter rack design (the deck and carriage are 36 g of 110 g printed) or accepting the overrun given the wrist margin.
2. **A slide gripper in the profile.** The variant's gripper joint is prismatic. Its profile entry keeps robot-sim's v2 keys but reads `ticksPerRadian` as ticks per metre (52152 = 651.9 / 0.0125 m), `simJointRange` in metres, `kp` in N/m (the grip flexure, 1679 N/m) and `forcerange` in N (the cap over the pitch radius, ±141.2 N). This changes no schema or wire protocol, but Simulo and the bridge have only run revolute grippers: may Phase C/D use the slide (and check it in Simulo), or should the model keep a revolute joint?
3. **R4's durometer.** Printed TPU 95A instead of 30–50A. Accept for the first print, with a bonded 40A silicone pad on the same carrier as the bench alternative?
4. **Closing on thick bundles.** Above 4.8 mm between the pads the grip flexure stops and the servo's loop sets the force (up to the 141 N cap). The Tier-1 picks hold at most four layers (3.7 mm of training cloth). Should the expert close by a bundle-dependent command, or is a stiffer or longer flexure wanted?
