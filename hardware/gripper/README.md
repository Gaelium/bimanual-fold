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

A rebuild reproduces every committed file byte for byte (checked 4 Dec 2026), with one exception: two
bytes of the turntable's H.264 stream, inside the encoder's SEI user-data unit, change with each encode.
The frames and the container's time fields (all 0) reproduce. STEP files carry a fixed `FILE_NAME` time
stamp (`cad/export.py`).

| Path | What |
| --- | --- |
| `cad/params.py` | all dimensions, materials (cited), flexure formulas, bought parts with fetched prices |
| `cad/upstream.py` | the upstream gripper body (Apache-2.0, `upstream/`), registered in the arm's jaw frame and cut at z = 35 mm |
| `cad/parts.py` | the parts; `cad/export.py` STEP/STL and every image; `cad/render.py` the MuJoCo offscreen renderer |
| `step/`, `stl/` | each part in the jaw frame F (mm; moving parts at gap 0) |
| `renders/` | each part, the assembly closed/half/open/side, the exploded view, six assembly steps |
| `model.py` | the arm model variants (C8) |
| `checks.py`, `sim_checks.py` | the cloth-free checks (below) |
| `servo_load.py` | the per-step servo-load check of C2 and Gate C (a servo at its force cap fails) |
| `bom.csv` | bought parts with fetched prices; printed parts with filament mass |
| `results/sim_checks.json` | the registered MuJoCo run's summary |
| `results/hem_pair.json` | the hem fold with both arms at once (its own run, `sim_checks --hem-pair`) |

Frame F is the stock arm's `<side>_Fixed_Jaw` link frame: +z is the approach axis (fingertips at
z = 104 mm), +x the closing axis from the fixed lower finger to the moving upper finger, y the servo shaft.
The gap g is the distance between the pads: 48 mm open, 0 at contact.

## How it works

- **Transmission.** The stock gripper servo, horn and body stay. The body is cut below its fixed finger
  (z = 35 mm). A 20-tooth, module 1.25 pinion (pitch radius 12.5 mm) screws to the servo horn and drives a
  rack on a carriage that slides along the edges of a deck screwed to the body. 1 rad of servo = 12.5 mm of
  gap; the 48 mm stroke plus 4 mm of closing command is 4.2 rad, inside one servo turn.
- **Lower finger.** A wedge on a pair of parallel 1.0 mm blades (z-flexure, 1.37 N/mm, 4.5 mm travel, stop
  on the deck) held to the deck's tower by two M3 screws. The blades also carry the grip force end-on: with
  the force at the fingertips the more compressed one carries 0.92 of its Euler load at 15 N, over the 0.6
  bar made here (decision 031, question 6). Its last 10 mm are bare PETG; above that a TPU pad sits
  flush in a dovetail. A pocket and cable path for an optional time-of-flight board sit below the pad
  (z 59–78 mm). Across the gap that pocket faces the upper finger's grip-flexure blade, not the pinch region:
  a board there reads the gap plus about 5 mm unless cloth hangs in front of it (decision 031, for decision 033).
- **Upper finger.** Screwed to the carriage's bridge. Two flexure stages: x-blades (the grip flexure,
  1.68 N/mm, 8.8 mm to its hard stop) and z-blades (1.0 mm thick, 1.48 N/mm, 3.5 mm travel). The fingertip
  block hangs from the post by the two z-blades only, so they carry the grip force along their length
  (0.8 mm as first drawn: that pair would buckle sideways at 14.3 N; decision 031). Its pad sits 0.5 mm proud
  on a replaceable carrier that slides into a dovetail; a second carrier takes a magnetometer board under a
  magnetic-elastomer pad (sensor option of decision 033). The base design depends on neither sensor. The
  carrier's 20 × 13 mm board allowance is UNVERIFIED: neither Adafruit's product page nor its Learn guide states
  the board's size in text (the guide's dimension drawing is an image, not read; fetched 2026-12-04), so the
  board may not fit; confirm from that drawing or the board's fabrication files first.
- **Grip force.** The servo closes 4 mm past pad contact. The grip flexure takes that overtravel, so the
  pads press with k·(4 mm + bundle thickness): 6.7 N empty, 8.3 N on one layer of the training cloth,
  12.9 N on four layers. The servo then carries 0.08-0.16 N·m, 4.8-9.1 % of the 1.765 N·m torque cap.
  Both fingers' z-flexures carry this force end-on (the lower one from the finger to the tower, the upper
  one from the fingertip block to the post). At 15 N each pair is at most 0.54 of its sway load. With the
  force at the fingertips (where a layer held between the bare tips puts it, the worst case) the upper pair's
  more compressed blade carries 0.40 of its Euler load and the lower pair's 0.92 (`checks.z_blades_under_grip`).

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
  grip, wedge, pad, dovetail, gear-tooth and rail faces of every new part in these orientations. The base is
  not checked: it is the upstream body cut at z = 35 mm, printed with upstream's orientation and supports; its
  new features (the deck seat on the cut and the three 2.6 mm pilots) are not in the check. The remaining
  overhangs are bridges, printed without support (patches listed from the STLs in these orientations, review
  round 4): the tops of the horizontal M3 holes (deck 25 mm², two 2.3 × 5 mm; lower finger 15 mm² at its
  tower screws; upper finger 20 mm² at its carriage screws); the lower finger's ToF pocket ceiling (66.5 mm²,
  3.5 × 19 mm and open on the grip face, so a 19 mm bridge between the pocket's ends) and its cable path's
  ceiling (21.5 mm², 2.5 × 13 mm); the ceilings of the carriage's four rack windows (183 mm², 5.5-6 mm spans);
  and two kinds of screw seat. The pinion's four counterbore floors (70 mm², 5.7 mm bridges 1.5 mm above the
  bed) are where the horn screws' heads clamp the pinion to the horn, and the carriage's two nut-trap floors
  (38 mm², hex 5.7 mm across flats, 2.5 mm above the bed) hold the upper finger's nuts. `checks.c6_overhangs`
  does not count seats as functional faces (its mask is grip, wedge, pad, dovetail, tooth and rail faces), so
  check these after printing: trim any sagging bridge strands so the heads and nuts seat flat.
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
checks are one registered run (`python -m hardware.gripper.sim_checks`, results in `results/`), plus the hem fold with
both arms at once, its own run (`python -m hardware.gripper.sim_checks --hem-pair`, review round 4).

Registered run: `20261204-165917-C-gripper-sim-checks` (tag `run/20261204-165917-C-gripper-sim-checks`; summary in `results/sim_checks.json`). It supersedes
`20261204-163128-C-gripper-sim-checks` (a trial of 1.2 mm lower z-blades, not kept: decision 031, question 6), which
superseded `20261204-133148-C-gripper-sim-checks` (servo loads read over the hold only), `20261204-121248-C-gripper-sim-checks`
(0.8 mm upper z-blades, left arm only) and `20261204-105013-C-gripper-sim-checks`, whose C2 press only commanded the 3 mm
(5 of 16 presses got that deep). The hem fold with both arms at once: run `20261204-180630-C-gripper-hem-pair` (tag
`run/20261204-180630-C-gripper-hem-pair`; `results/hem_pair.json`), which supersedes `20261204-175738-C-gripper-hem-pair`.

| Check | Bar | Result |
| --- | --- | --- |
| C1 tip | ≤ 1.5 mm, 10–15° included | PASS: 1.01 mm, 12.0° (measured on the exported STL) |
| C2 give | 3 mm below the table stalls no gripper or wrist servo | PASS (MuJoCo, both arms, 34 presses at every measured pitch, open and closed, each driven until the rigid fingertip point sits 3 mm below the table: 2.95–3.05 mm reached, or 3.07 mm where table friction makes the depth jump over that band; the servos sag and give, so the command was −0.39 to 14.2 mm): the per-step servo-load check (`servo_load.py`: a servo at its force cap fails) passes at every step of every press, in all three variants; `wrist_flex` ≤ 0.43 of stall at any step (0.45 at four times the servo gains, 0.27 with stiffer contacts), gripper ≤ 0.037 with its preload; only the sprung tips touch the table; lower flexure 2.4–3.8 mm of 4.5, upper 0–2.9 of 3.5, none at a stop; table 3.5–10.1 N. The press's contact (2 ms at a 1 ms step) lets the tips sink 0.08–0.15 mm into the table at 50–60° and 90°, and 0.50–0.62 mm at 65–85°, where the table's friction (1.6–4.3 N, MuJoCo's default µ = 1, a prior) holds the tip and sets most of the wrist load. With stiffer contacts (0.5 ms at 0.25 ms) the sink is ≤ 0.017 mm and `wrist_flex` ≤ 0.26 in the hold (≤ 0.09 at 65–85°). Where the friction stays below 0.5 N, the loads agree within 0.04 of stall across gains and contact models. Rigid fingers at the same commands: 7.2–21.7 N, `wrist_flex` at its cap, and the per-step check fails 5 of 34 presses (demand up to 1.14 of stall). With 1.2 mm lower blades (the trial, not kept) 6 presses at 50–55° stop short of 3 mm |
| C3 pads | TPU/silicone, µ ≥ 1.2 vs cotton, close to 0 | geometry PASS (TPU 95A, 2 mm, pads meet at 0 mm); µ UNVERIFIED (bench) |
| C4 grip force | 5–15 N under the cap, including the C2 compliance | PASS for 0–5 layers of the training cloth (6.7–14.4 N, ≤ 10.2 % of the cap), with both z-flexures, which carry the force along their blades, at ≤ 0.54 of their sway loads at 15 N; with the force at the fingertips the lower pair's more compressed blade is at 0.92 of its Euler load (the upper's 0.40), over the 0.6 per-blade bar: a stated margin (question 6 of decision 031); bundles > 4.8 mm reach the grip flexure's stop, and the servo's loop could then buckle the lower z-blades (16.2 N at the tips) |
| C5 mass | ≤ today's jaws + 20 % | solid material +19.4 % PASS, with 0.72 g of margin (136.28 g against 137.00 g) that rests on UNVERIFIED screw-mass priors (11.4 g); print estimate (4 walls, 20 % infill) +65 % FAIL: question 1 of decision 031 |
| C5 wrist load | < 60 % of stall | static gravity, 20,000 poses: `wrist_flex` ≤ 0.116 (stock 0.111); in folds: Gate C's servo-load row, checked at every step (`servo_load.py`: a servo at its force cap fails) |
| C6 printable | no supports on functional faces, M2/M3 | PASS for every new part: 0 mm² functional overhang in its print orientation; M3 only. The base (the upstream body, cut) is printed as upstream prints it and not checked |
| C7 camera mount | if the camera is on the gripper | not applicable (decision 008: fixed platform) |
| C8 sim model | ≤ 8 primitives per link, visual mesh, CAD inertia | PASS: 8 and 7 primitives; the rig variant holds park with no contact |
| Interference | none | PASS: 0 mm³ at gaps 0, 24, 48 mm and at the closing command (carriage, pinion and the upper finger's root 4 mm past pad contact) |
| Blade pairs loaded along their blades | at 15 N, on every line where the grip force can act (the upper pad's centroid z 94.0 and top edge z 100.85, measured on the STLs, and the fingertips z 104): axial load ≤ 0.6 of the pair's sway load, and the more compressed blade ≤ 0.6 of its Euler load (design bars, decision 031) | analytic (`checks.grip_force_lines`, `checks.z_blades_under_grip`): upper z-flexure 0.54 of 28.0 N sway (it was 1.05 of 14.3 N with 0.8 mm blades), its blades ≤ 0.40 of 56.0 N, both bars met; lower z-flexure 0.51 of 29.2 N sway, its more compressed blade 0.76 (pad centroid), 0.87 (pad top) and 0.92 (tips) of 58.4 N: over the per-blade bar, a margin stated (decision 031, question 6; 1.2 mm blades meet it but cost C2 at 50–55°). The grip flexure's x-blades carry the upper finger's table load, at most 4.46 N in the C2 presses, 0.12 of 38.7 N. Stresses ≤ 15.0 MPa against 47 MPa. Bench item |
| Tier-1 pick pitches | measure | 272 of 272 picks solved with the tip on the table; steepest pitch 90° for 204, down to 50° (hem centre). Nominal start and the zone's 16 corners; every pick's largest reach over a fine grid of the zone is at one of them. Each pick is solved with the other arm parked; for the hem fold with both arms at once (decision 020) the two solo corner poses clear each other on only 9 of 17 starts (none of the eight ×0.9 ones), but every start has a pair that clears (≥ 13.2 mm) with the jaws fully open, at the same pitches and other headings (run `20261204-180630-C-gripper-hem-pair`) |
| Tilted pinch (Gate C, 4 Dec) | grasp zone reaches one layer at every measured pitch | PASS: a 0.8 mm plate overlaps the grasp volume at all 272 pick poses and the 34 both-arms hem-corner poses; the volume's floor is ≤ 0 mm at 45–90° (stock jaw: 3.2 mm at 80°, robot-sim #58) |
| R1–R8 | END-EFFECTOR-REQUIREMENTS | R1, R2, R5 (up to 4.8 mm bundles), R6, R7 PASS; R3 by the 48 mm opening; R4 durometer deviation (95A vs 30–50A) and µ UNVERIFIED; R8 servo 7 on the same bus, the profile entry read for a slide (question 2) |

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
is the torque cap over the pitch radius (141.2 N). The slide also takes the profile's `defaultArmature` (0.1)
and `defaultFrictionloss` (0.1), as every joint does: Simulo's `actuatorConfig` has no per-joint armature or
friction. On a slide they are 0.1 kg and 0.1 N. The rotary values they stand for on the stock jaw (0.1 kg m²,
0.1 N m at the servo) would be 640 kg and 8 N reflected through the 12.5 mm pinion; neither fits this model,
whose `kp` is the soft grip flexure, not the servo's loop (640 kg would close the jaw 17 times slower than
the stock jaw, and 8 N would exceed the 6.7 N grip preload). With 0.1 kg the jaw closes on a step command
with ω_n = √(1679.3 / 0.139) = 110 rad/s, against the stock jaw's 28 rad/s; the friction leaves a 0.06 mm
deadband (0.1 N / 1679.3 N/m), 1.5 % of the empty grip force. `sim_checks.closing_study` measures both jaws
(results in `results/sim_checks.json`, `closing`). `tests/test_gripper_model.py` pins the slide's armature,
friction loss, damping and actuator gains. Whether Simulo and the bridge accept a slide gripper under these
keys and values is an open question for Connor (decision 031, question 2).

One known gap in the primitives: the `upper_tip` box (x −9.5 to −6 mm, z 102.5–104 mm in F) leaves out the
CAD's back bevel between x −6 and −2 mm, by up to 0.92 mm in z. The bevel is on the upper finger's back, which
faces away from the table at every measured pitch, so no table contact in the checks changes; a cloth run could
add it as the Moving_Jaw link's eighth primitive.

## Bench list (hardware phase)

- µ of the pads on the calibration shirt (C3 asks ≥ 1.2; no fetched source gives TPU or silicone on cotton:
  UNVERIFIED).
- Pad durometer: R4 asks 30-50A; printed TPU 95A is much harder. Alternative: 40A silicone sheet bonded to
  a carrier (not priced). *7 Dec 2026: Connor accepted 95A for the first print, with Gate C's sim on the printed
  pad's friction, and asked for the silicone pad to be designed and priced before the hardware phase (decision 047,
  answer 14).*
- *Added 7 Dec 2026 (decision 047, answer 12):* weigh the printed jaw, one gripper's new printed parts with its
  screws and nuts and without the servo. Compare it with decision 031's print estimate (110.19 g) and its solid
  mass (136.28 g). C5 is read on the printed basis, and Connor accepted the overrun.
- Horn screws: an M3×20 reaches 6.3 mm into the horn; check the horn's thread depth (UNVERIFIED).
- Pull-out of the deck's M3 machine screws thread-formed into the 2.6 mm pilots in printed PETG.
- The grip flexure's force (spring scale at 4 mm overtravel: 6.7 N predicted) and its stop: bundles thicker
  than 4.8 mm reach the stop, after which the force is set by the servo's position loop up to the cap.
- Flexure fatigue. The grip flexure bends at 1.2 % strain on every empty close (4 mm), 2.35 % on four layers
  of the training cloth and 2.7 % at its stop, against 3.1 % at yield (data sheet); the lower z-flexure at up
  to 1.9 % per 3 mm press at 45° (2.0 % at its stop). No fetched PETG fatigue data: cycle the grip flexure at its four-layer
  strain for at least the closes the hardware phase plans (about 8 per arm per Tier-1 fold, the fold plan's
  picks, times the 20 real trials and their practice runs), and the lower flexure at its press strain.
- Both fingers under grip force: the pads' force runs along both z-flexures' blades (the lower finger's to
  its tower, the upper fingertip block's to its post). At the 15 N top of C4 they are at 0.51 (lower, 29.2 N
  sway load) and 0.54 (upper, 28.0 N) of their sway loads, so each finger's z stiffness roughly halves while
  it holds. The force's moment also pushes one blade of each pair and pulls the other: with the force at the
  fingertips (a layer held between the bare tips) the more compressed blade carries 53.9 N of its 58.4 N
  Euler load (lower, 0.92; 44.5 N, 0.76, at the pad's centroid) and 22.2 N of 56.0 N (upper, 0.40)
  (`checks.z_blades_under_grip`; the design bars are 0.6, and the lower blade's is not met: decision 031,
  question 6). Check on the bench, at 15 N held at the pads and at the tips, that neither finger buckles or
  twists (both blade pairs sit at one side: y −12 to −4 mm and −12 to −6 mm), measure the blades' printed
  thickness (a blade 0.05 mm thin loses 14 % of its buckling loads; at the data sheet's lower modulus the
  lower blade would then buckle at 15 N held at the tips), and never close on more than 4.8 mm of cloth
  while the servo's torque limit allows more than about 16 N at the pads. Also measure, at 15 N held at the
  tips, the lower fingertip's deflection and whether the jaw still closes parallel (review round 4): at 0.92
  of its Euler load the compressed lower blade's axial compliance grows by about 1/(1 − 0.92), some 12 times,
  and any bow in the printed blade is amplified by the same factor, so the lower finger can tilt away from
  the pinch and the faces stop meeting parallel well before the blade buckles.
  *7 Dec 2026: Connor kept the 1.0 mm blades and asked for the gripper servo's torque limit to be lowered so the
  grip force tops out near 10 N, only if Gate C's sim grasps hold at that force (decision 047, answers 15 and 17).
  Not set yet.*
- The press's table friction: the C2 hold loads at 65–85° come mostly from the table's friction on the stuck
  tip, at MuJoCo's default µ = 1 (a prior). Measure the wrist load of a 3 mm press on the real table.
