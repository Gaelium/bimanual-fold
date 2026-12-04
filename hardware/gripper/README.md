# Cloth gripper (Phase C, decision 031)

A parallel-jaw cloth gripper for each AM-ARM200 arm, driven by the arm's own STS3215 (servo ID 7) through
a rack and pinion. The lower finger is a 1 mm, 12° wedge that slides under one layer of cloth (C1); the
upper finger closes onto it, parallel all the way (R1). Both fingers give along the approach axis on printed
flexures (C2), and the upper finger's grip flexure sets the pad force (C4). Nothing is printed or bought until
Gate C passes (spec section 7). Why this design and what would reverse it:
[decision 031](../../docs/decisions/031-cloth-gripper.md).

![assembly, gap 24 mm](renders/assembly_half.png)

| | |
| --- | --- |
| ![exploded](renders/exploded.png) | ![side view](renders/assembly_side.png) |

CAD turntable: `media/clips/gripper-turntable.mp4` (Git LFS).

## Rebuild

```
.agent/bin/heavylock .venv/bin/python -m hardware.gripper.build
```

One entry point rebuilds every file below from the parametric sources in `cad/` (build123d 0.13.0). Every
number the parts are made from is in `cad/params.py`, with its source: a fetched data sheet (URL and date), a
measurement on a committed file, a design choice, or UNVERIFIED.

| Path | What |
| --- | --- |
| `cad/params.py` | all dimensions, materials (cited), flexure formulas, bought parts with fetched prices |
| `cad/upstream.py` | the upstream gripper body (Apache-2.0, `upstream/`), registered in the arm's jaw frame and cut at z = 35 mm |
| `cad/parts.py` | the parts; `cad/export.py` STEP/STL and every image; `cad/render.py` the MuJoCo offscreen renderer |
| `step/`, `stl/` | each part in the jaw frame F (mm; moving parts at gap 0) |
| `renders/` | each part, the assembly closed/half/open/side, the exploded view, six assembly steps |
| `model.py` | the arm model variants (C8) |
| `checks.py`, `sim_checks.py` | the cloth-free checks (below) |
| `bom.csv` | bought parts with fetched prices; printed parts with filament mass |
| `results/sim_checks.json` | the registered MuJoCo run's summary |

Frame F is the stock arm's `<side>_Fixed_Jaw` link frame: +z is the approach axis (fingertips at
z = 104 mm), +x the closing axis from the fixed lower finger to the moving upper finger, y the servo shaft.
The gap g is the distance between the pads: 48 mm open, 0 at contact.

## How it works

- **Transmission.** The stock gripper servo, horn and body stay. The body is cut below its fixed finger
  (z = 35 mm). A 20-tooth, module 1.25 pinion (pitch radius 12.5 mm) screws to the servo horn and drives a
  rack on a carriage that slides along the edges of a deck screwed to the body. 1 rad of servo = 12.5 mm of
  gap; the 48 mm stroke plus 4 mm of closing command is 4.2 rad, inside one servo turn.
- **Lower finger.** A wedge on a pair of parallel blades (z-flexure, 1.37 N/mm, 4.5 mm travel, stop on the
  deck) held to the deck's tower by two M3 screws. Its last 10 mm are bare PETG; above that a TPU pad sits
  flush in a dovetail. A pocket and cable path for an optional time-of-flight board sit behind the pad.
- **Upper finger.** Screwed to the carriage's bridge. Two flexure stages: x-blades (the grip flexure,
  1.68 N/mm, 8.8 mm to its hard stop) and z-blades (0.76 N/mm, 3.5 mm travel). Its pad sits 0.5 mm proud
  on a replaceable carrier that slides into a dovetail; a second carrier takes a magnetometer board under a
  magnetic-elastomer pad (sensor option of decision 033). The base design depends on neither sensor.
- **Grip force.** The servo closes 4 mm past pad contact. The grip flexure takes that overtravel, so the
  pads press with k·(4 mm + bundle thickness): 6.7 N empty, 8.3 N on one layer of the training cloth,
  12.9 N on four layers. The servo then carries 0.08-0.16 N·m, 4.8-9.1 % of the 1.765 N·m torque cap.

## Print (C6)

| Part | Qty | Material | Orientation (on the bed) | Filament (g) |
| --- | --- | --- | --- | --- |
| base | 1 | PETG | upstream's `3d-print.md` orientation and supports (it is the upstream body) | see `bom.csv` |
| deck | 1 | PETG | flat, bottom face (z = 35) down; the tower stands up | |
| lower_finger | 1 | PETG | on its side (-y face down): wedge, grip face, dovetail and blades are vertical walls | |
| lower_pad | 1 | TPU 95A | flat, dovetail base down | |
| pinion | 1 | PETG | gear face down, boss up: the teeth are vertical walls | |
| carriage | 1 | PETG | upside down (top face z = 46 down): rack teeth point up, the groove lips are 45° | |
| upper_finger | 1 | PETG | on its side (-y face down): both flexure stages and the dovetail are vertical walls | |
| carrier | 1 | PETG | flat, back face down | |
| upper_pad | 1 | TPU 95A | grip face down, pegs up | |
| carrier_sensor | (optional) | PETG | flat, back face down | |

`bom.csv` lists each part's estimated filament mass. Settings:

- PETG: 0.4 mm nozzle, 0.15 mm layers, 4 perimeters of 0.45 mm (upstream asks 4-6, recommends 6), 20 %
  infill (upstream 15-20 %). Prusament's data sheet prints its specimens at 260 °C nozzle and 90 °C bed
  ([prusament_petg_tds]); use the filament maker's values.
- The flexure blades are 0.8 and 1.0 mm thick walls: slice with variable-width perimeters (Arachne in
  PrusaSlicer/Cura) so each blade is two solid perimeters with no gap, and check the preview.
- TPU 95A pads: 100 % infill (they are 2 mm thick). Temperatures from the filament maker.
- No supports on any functional face: `checks.c6_overhangs` finds 0 mm² of overhang steeper than 45° on the
  grip, wedge, pad, dovetail, gear-tooth and rail faces of every part in these orientations. The remaining
  overhangs are short bridges over windows, pockets and hole tops (deck 25 mm², lower finger 103 mm²,
  pinion 70 mm², carriage 221 mm², upper finger 20 mm²).
- Fasteners are M3 only (C6 allows M2/M3); the optional sensor boards take M2.

## Assemble

| | |
| --- | --- |
| ![step 1](renders/assembly_step1.png) | ![step 2](renders/assembly_step2.png) |
| ![step 3](renders/assembly_step3.png) | ![step 4](renders/assembly_step4.png) |
| ![step 5](renders/assembly_step5.png) | ![step 6](renders/assembly_step6.png) |

1. Servo into the base (as upstream); base onto the wrist-roll horn (as upstream).
2. Pinion onto the gripper servo's horn: 2 × M3×20 through the counterbores into the horn.
3. Deck onto the base: 3 × M3×12 machine screws (`bom.csv`), thread-forming into the modelled 2.6 mm pilots.
4. Lower pad into its dovetail; lower finger onto the deck's tower: 2 × M3×12 and nuts.
5. Carriage onto the deck edges from +x, with the servo at the open position, so the rack meshes the pinion
   at 48 mm open.
6. Two M3 nuts into the bridge's hex traps; upper finger onto the bridge with 2 × M3×8; carrier and upper pad
   slid in along y.

Then set servo 7's zero so that the profile's gap reading matches (hardware phase: calibration).

## Checks (no cloth)

The bars are spec section 7's C1-C8 and robot-sim's `END-EFFECTOR-REQUIREMENTS.md` R1-R8. The tests are in
`tests/test_gripper_cad.py`, `tests/test_gripper_checks.py` and `tests/test_gripper_model.py`; the MuJoCo
checks are one registered run (`python -m hardware.gripper.sim_checks`, results in `results/`).

Registered run: `20261204-105013-C-gripper-sim-checks` (tag `run/20261204-105013-C-gripper-sim-checks`; summary in `results/sim_checks.json`).

| Check | Bar | Result |
| --- | --- | --- |
| C1 tip | ≤ 1.5 mm, 10–15° included | PASS: 1.01 mm, 12.0° (measured on the exported STL) |
| C2 give | 3 mm below the table stalls no gripper or wrist servo | PASS (MuJoCo, 16 presses at the measured pitches, open and closed): no cap reached; `wrist_flex` ≤ 0.23 of stall, gripper ≤ 0.007; lower flexure 1.6–3.7 mm of 4.5; table 4.8–7.1 N (rigid fingers: 7.4–12.8 N, `wrist_flex` ≤ 0.32) |
| C3 pads | TPU/silicone, µ ≥ 1.2 vs cotton, close to 0 | geometry PASS (TPU 95A, 2 mm, pads meet at 0 mm); µ UNVERIFIED (bench) |
| C4 grip force | 5–15 N under the cap | PASS for 0–5 layers of the training cloth (6.7–14.4 N, ≤ 10.2 % of the cap); bundles > 4.8 mm reach the flexure stop |
| C5 mass | ≤ today's jaws + 20 % | solid material +19.3 % PASS; print estimate (4 walls, 20 % infill) +65 % FAIL: question 1 of decision 031 |
| C5 wrist load | < 60 % of stall | static gravity, 20,000 poses: `wrist_flex` ≤ 0.116 (stock 0.111); in folds: Gate C |
| C6 printable | no supports on functional faces, M2/M3 | PASS: 0 mm² functional overhang in every part's print orientation; M3 only |
| C7 camera mount | if the camera is on the gripper | not applicable (decision 008: fixed platform) |
| C8 sim model | ≤ 8 primitives per link, visual mesh, CAD inertia | PASS: 8 and 7 primitives; the rig variant holds park with no contact |
| Tier-1 pick pitches | measure | 272 of 272 picks solved with the tip on the table; steepest pitch 90° for 204, down to 50° (hem centre) |
| Tilted pinch (Gate C, 4 Dec) | grasp zone reaches one layer at every measured pitch | PASS: a 0.8 mm plate overlaps the grasp volume at all 272 pick poses; the volume's floor is ≤ 0 mm at 45–90° (stock jaw: 3.2 mm at 80°, robot-sim #58) |
| R1–R8 | END-EFFECTOR-REQUIREMENTS | R1, R2, R5, R6, R7 PASS; R3 by the 48 mm opening; R4 durometer deviation (95A vs 30–50A) and µ UNVERIFIED; R8 servo 7 on the same bus, the profile entry read for a slide (question 2) |

Gate C's cloth checks (500 sim grasps, top layer only, servo load over Tier-1 episodes, C5's wrist load in
every simulated fold) are not run here: their protocol is in decision 031 and `docs/paper/experiments.md`.

## Sim model (C8)

`models/am-arm200-left-cloth/` and `models/am-arm200-right-cloth/` are the stock URDFs with the two jaw links
replaced and the camera link removed (C7 does not apply: decision 008 put the camera on a fixed platform).
The gripper joint is prismatic: q is the upper finger's closing travel in metres, 0 = 48 mm open,
0.048 = pads touching, 0.052 = the closing command. Each jaw link has explicit primitive collisions (8 and
7 boxes or cylinders), a visual mesh exported from the CAD, and an inertial from the CAD: solid PETG
(1.27 g/cm³) and TPU (1.22 g/cm³) from the data sheets, the heavier bound (a print at 20 % infill is
lighter), plus every screw and nut at a steel density prior. `models/rig-cloth/rig.json` is the rig
manifest with these arms; `models/rig` is unchanged.

The profile's gripper entry keeps the robot-sim v2 keys but reads them for a slide: `ticksPerRadian`
holds encoder ticks per metre of travel (651.9 / 0.0125 m = 52152), `simJointRange` is in metres, `kp` is
the grip flexure's stiffness (1679 N/m; the position servo then models the series spring) and `forcerange`
is the torque cap over the pitch radius (141.2 N). Whether Simulo and the bridge accept a slide gripper
under these keys is an open question for Connor (decision 031).

## Bench list (hardware phase)

- µ of the pads on the calibration shirt (C3 asks ≥ 1.2; no fetched source gives TPU or silicone on cotton:
  UNVERIFIED).
- Pad durometer: R4 asks 30-50A; printed TPU 95A is much harder. Alternative: 40A silicone sheet bonded to
  a carrier (not priced).
- Horn screws: an M3×20 reaches 6.3 mm into the horn; check the horn's thread depth (UNVERIFIED).
- Pull-out of the deck's M3 machine screws thread-formed into the 2.6 mm pilots in printed PETG.
- The grip flexure's force (spring scale at 4 mm overtravel: 6.7 N predicted) and its stop: bundles thicker
  than 4.8 mm reach the stop, after which the force is set by the servo's position loop up to the cap.
- Flexure fatigue over repeated presses.
