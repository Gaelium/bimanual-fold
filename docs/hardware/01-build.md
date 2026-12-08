# Session 1: Build (spec 11, step 1)

Connor builds the second arm, prints and assembles both grippers and the camera platform, fits sensors if one is
recommended, sets the arms on the template and mounts the camera. No arm moves under its own power in this session: an
arm is powered only to set servo IDs and to read positions with torque off.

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
at `de51b86` on 5 Dec 2026) or `AM-ARM:` (upstream, commit `5b03af1ef6c80595bd988e0137cf8e7c35811eb6`, read on 5 Dec
2026 through the GitHub contents API).

## 1. Before printing: Connor's choices

**Gate C's sim rows first.** Spec 7: "Print only a design that has passed the sim checks in Gate C." Those rows are
pending (decision 031's status: the 500 sim grasps, top layer only, the tilted pinch on cloth, and servo load over
Tier-1 episodes wait for Gate B's cloth and Phase D's expert). No gripper part is printed until they pass for the
design being printed (the Gate C cell of the cloth gripper's row in `docs/report.md`, now **pending**).

Decision 031 leaves six questions to Connor. Answer them before printing: four can change a print file (questions 1, 3,
4 and 6, below). No new CAD is drafted here, so where an answer needs a file that does not exist, the print waits for a
design item to make it.

**Connor answered all six on 7 Dec 2026** ([decision 047](../decisions/047-connor-answers-7dec.md), answers 12–17): the
table's last column. None of his answers changes a print file: the first print uses the files as they are,
`hardware/gripper/stl/lower_pad.stl`, `hardware/gripper/stl/upper_pad.stl` and the 1.0 mm
`hardware/gripper/stl/lower_finger.stl` among them. Still to come from the design phase: the silicone pad, designed and
priced (answer 14, not yet done), and the lowered gripper torque limit, which Gate C's sim item sets only if the grasps
hold at about 10 N (answers 15 and 17, not yet done).

| # | Question (decision 031) | Options | Print files it changes | Do both versions exist? | Connor's answer (7 Dec 2026, decision 047) |
| --- | --- | --- | --- | --- | --- |
| 1 | C5's basis: CAD solid mass (+19.4%, PASS) or printed mass (+65% on the 4-wall, 20%-infill estimate, FAIL) | (a) solid basis; (b) printed basis, accept the overrun given the wrist margin; (c) printed basis, a lighter rack design | (a), (b): none. (c): `hardware/gripper/stl/deck.stl` and `hardware/gripper/stl/carriage.stl` (36 g of the 110 g printed estimate) | no: only the current deck and carriage exist | (b): "Printed basis; accept the overrun, since the wrist only goes from 0.111 to 0.116 of stall. Weigh the printed jaw on the bench." No file changes; weigh it (section 2) |
| 2 | A slide (prismatic) gripper in the profile, Simulo and the bridge; the slide's armature 0.1 kg or a new per-joint key | keep the slide; or a revolute model | none (the model and profile only: `models/profiles/am-arm200-left-cloth.profile.json`, `models/profiles/am-arm200-right-cloth.profile.json`) | n/a | the slide: "Use the slide in Phase C, Phase D and Simulo. Keep 0.1 kg and limit closing to the servo's no-load speed." |
| 3 | R4's durometer: printed TPU 95A pads instead of 30–50A | (a) TPU 95A for the first print, (b) a bonded 40A silicone pad on the same carrier | (a): `hardware/gripper/stl/lower_pad.stl`, `hardware/gripper/stl/upper_pad.stl` (exist). (b): the silicone sheet goes on `hardware/gripper/stl/carrier.stl` | (a) yes. (b) no: decision 031 gives no silicone geometry, no price, and nothing for the lower finger, whose pad sits in a dovetail in `lower_finger.stl` | (a) for the first print: "Accept 95A for the first print, as long as Gate C's sim uses the printed pad's friction. Design and price the silicone pad before the hardware phase." The silicone pad (both fingers) is to be designed and priced: not yet done |
| 4 | Closing on bundles thicker than 4.8 mm | (a) the expert closes by a bundle-dependent command, (b) a lower gripper torque limit, (c) a stiffer or longer grip flexure | (a), (b): none. (c): `hardware/gripper/stl/upper_finger.stl` | no | (b), with question 6: "Keep the 1.0 mm blades and lower the gripper servo's torque limit so tip force tops out near 10 N. That puts the blade near 0.6 of buckling and also caps thick bundles. Only if Gate C's sim grasps hold at that force; otherwise report back." Set by Gate C's sim item: not yet done |
| 5 | Gate C's 500 sim grasps gated with spec 6's miss and slip randomization off | as written, or with it on | none | n/a | as written: "Agreed: gate with the randomization off and report both." |
| 6 | Lower z-blades: 1.0 mm (0.92 of the Euler load at 15 N at the tips) or 1.2 mm (meets the 0.6 bar; 6 of 34 C2 presses at 50–55° stop short of 3 mm) | (a) 1.0 mm and test it on the bench, (b) 1.2 mm, (c) a redesign | `hardware/gripper/stl/lower_finger.stl` | no: only the 1.0 mm finger exists (`BLADE["lower_z"]["t"] = 1.0` in `hardware/gripper/cad/params.py`); run `20261204-163128-C-gripper-sim-checks` was a trial whose files were not kept | (a), with question 4: the 1.0 mm blades stay, with the gripper's torque limit lowered for about 10 N if Gate C's sim grasps hold (answer above) |

Other checks before printing (spec 7 and the source READMEs):

- [ ] **Gate C's sim rows passed** (sim grasps, top layer, tilted pinch, servo load) for the gripper design being
      printed (spec 7; decision 031, Gate C pending). Until then, print no gripper part.
- [ ] **Horn screws** (gripper bench list): an M3 × 20 through the pinion reaches 6.3 mm past the horn face
      (`HORN_CBORE_DEPTH` in `hardware/gripper/cad/params.py`). Check the horn's thread depth first (UNVERIFIED).
- [ ] **The magnetometer carrier** (only if decision 033 recommends the magnetic pad): the 20 × 13 mm board allowance
      of `hardware/gripper/stl/carrier_sensor.stl` is UNVERIFIED against the board (gripper README).
- [ ] **The camera cradle's M2 holes** against the camera in hand (camera-platform README, Print): 56 mm apart, on the
      face the cradle wall takes; the 6.9 mm from the back face was scaled off a drawing (UNVERIFIED). If it differs,
      the cradle is rebuilt before printing (a CAD change: ask the agent).
- [ ] **One slot key first** (camera-platform check H5): a KIT-051 nut drops into its pocket and does not turn; the
      key slides into the bought extrusion. Only then print the other 99.
- [ ] **The printer's bed** takes the largest parts. Platform: the gussets `gusset_F_hi_top` and `gusset_B_lo_top`,
      226.9 × 90.0 mm (`hardware/camera-platform/results/parts.json`), fit a 198.3 mm square bed turned on the
      diagonal; a 200 mm bed leaves 1.7 mm, so print them without a brim or skirt there (platform README, check 5).
      Arm: upstream's shoulder and elbow parts (`AM-ARM:am-arm200/3d-print.md` recommends a Bambu Lab P2S or better).
      The printer's bed size is UNVERIFIED.

## 2. Grippers, both arms (decision 031)

**Which files.** Both arms take the same parts: the right arm is a renamed copy of the left (decision 002), and its
cloth jaw meshes are byte-identical to the left's (`models/am-arm200-left-cloth/assets/left_cloth_Fixed_Jaw.STL` and
`models/am-arm200-right-cloth/assets/right_cloth_Fixed_Jaw.STL`, likewise `*_cloth_Moving_Jaw.STL`; compared on 5 Dec
2026). Print each file below twice, one set per arm. The STLs are in the jaw frame F of `<side>_Fixed_Jaw`; the
gripper README gives each part's orientation on the bed.

| Part | File | Per gripper | Both | Material | Link | Expected mass, CAD solid (g) | Expected mass, print estimate (g) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base (upstream body cut at z = 35 mm) | `hardware/gripper/stl/base.stl` | 1 | 2 | PETG | Fixed_Jaw | 51.12 | 32.7 |
| deck | `hardware/gripper/stl/deck.stl` | 1 | 2 | PETG | Fixed_Jaw | 22.39 | 18.0 |
| lower finger | `hardware/gripper/stl/lower_finger.stl` | 1 | 2 | PETG | Fixed_Jaw | 9.23 | 8.6 |
| lower pad | `hardware/gripper/stl/lower_pad.stl` | 1 | 2 | TPU 95A | Fixed_Jaw | 0.83 | 0.8 |
| pinion | `hardware/gripper/stl/pinion.stl` | 1 | 2 | PETG | Fixed_Jaw | 4.86 | 4.4 |
| carriage | `hardware/gripper/stl/carriage.stl` | 1 | 2 | PETG | Moving_Jaw | 19.22 | 17.6 |
| upper finger | `hardware/gripper/stl/upper_finger.stl` | 1 | 2 | PETG | Moving_Jaw | 14.85 | 14.2 |
| carrier | `hardware/gripper/stl/carrier.stl` | 1 | 2 | PETG | Moving_Jaw | 1.54 | 1.6 |
| upper pad | `hardware/gripper/stl/upper_pad.stl` | 1 | 2 | TPU 95A | Moving_Jaw | 0.84 | 0.8 |
| sensor carrier (optional, decision 033) | `hardware/gripper/stl/carrier_sensor.stl` | (1) | (2) | PETG | Moving_Jaw | — | 0.8 |

The solid masses are `hardware.gripper.checks.c5_mass` (the CAD volume at the data sheets' densities, PETG 1.27 and TPU
1.22 g/cm³); the print estimates are `hardware/gripper/bom.csv`'s filament column (4 walls of 0.45 mm, 20% infill).
Assembled, one gripper's new parts and its screws and nuts (11.4 g at a steel prior) come to **136.28 g** solid and
**110.19 g** on the print estimate, against 114.17 g solid for the stock jaws (C5, decision 031). The servo is not
included. Weigh every printed part before assembly and record it: the refit and C5's question 1 use the real masses;
no tolerance is set. The STEP files beside the STLs (`hardware/gripper/step/`) are the same parts.

- [ ] **Weigh the printed jaw** (Connor, 7 Dec 2026: C5 is read on the printed basis and its overrun accepted; "Weigh
      the printed jaw on the bench", [decision 047](../decisions/047-connor-answers-7dec.md), answer 12). One gripper's new printed parts with its
      screws and nuts, the servo excluded: the basis of the two numbers above. Compare it with the print estimate
      (110.19 g) and the solid mass (136.28 g), and record it in the bench log ([Calibrate](03-calibrate.md), step 6).
      *The agent's suggestion, not his words:* the stock gripper body and moving jaw come off the built arm in
      assembly step 1 below; weigh them too, since C5's printed-basis comparator for them (66.62 g) is also an estimate.

**Print settings** (gripper README, Print, C6): PETG, 0.4 mm nozzle, 0.15 mm layers, 4 perimeters of 0.45 mm (upstream
asks 4–6), 20% infill, the filament maker's temperatures. The flexure blades are 0.8 and 1.0 mm walls: slice with
variable-width perimeters (Arachne) so each blade is two solid perimeters with no gap, and check the preview. TPU 95A
pads at 100% infill. No supports on any functional face; the base takes upstream's orientation and supports
(`AM-ARM:am-arm200/3d-print.md`). After printing, trim any sagging bridge strand at the screw seats (the pinion's
counterbores, the carriage's nut traps) so heads and nuts seat flat.

**Bought parts**: M3 × 20, M3 × 12 and M3 × 8 screws and M3 nuts, one 25-pack of each covers both grippers
(`hardware/gripper/bom.csv`; USD 11.04 for both grippers, under spec 2's $25 for other gripper parts).

**Assembly**, per gripper (gripper README, Assemble, with its step renders `hardware/gripper/renders/assembly_step1.png`
to `assembly_step6.png`). Each step ends with its fit check.

1. **Servo into the base, base onto the wrist-roll horn**, as upstream assembles its gripper body. On the built arm
   (unpowered), first take off its stock gripper body and moving jaw, keeping servo 7 and its horn: spec 2 allows new
   jaws on the existing gripper servo. If it carries upstream's wrist camera mount (`OB_F_Camera`; whether it does is
   UNVERIFIED, decision 003), take that off too, or tell the agent: the cloth arm models have no camera link
   (decision 031).
   *Check:* the base sits on the horn with no rocking; the servo-7 cable is free through the wrist's full roll.
2. **Pinion onto the gripper servo's horn**: 2 × M3 × 20 through the counterbores into the horn.
   *Check:* the heads sit flat in the counterbores; the screws stop before the horn's thread runs out (6.3 mm
   engagement, above); the pinion runs true when the horn turns.
3. **Deck onto the base**: 3 × M3 × 12, thread-forming into the 2.6 mm pilots.
   *Check:* the deck sits flat on the cut face; each screw tightens without stripping (the bench list measures
   their pull-out; no number is set).
4. **Lower pad into its dovetail; lower finger onto the deck's tower**: 2 × M3 × 12 and nuts.
   *Check:* the pad sits flush (the pocket is flush by design, `LOWER_PAD_Z`); the wedge's tip is at most 1.5 mm
   thick (C1; the STL measures 1.01 mm at 12.0°); measure the two lower z-blades: 1.0 mm each (a blade 0.05 mm thin
   loses 14% of its buckling loads, bench list); the finger springs back along z when pressed by hand and stops on
   the deck at 4.5 mm.
5. **Carriage onto the deck edges from +x, with the servo at the open position**, so the rack meshes the pinion at
   48 mm open.
   *Check, before meshing:* the carriage slides along the deck edges without binding.
   *Check, the open position:* the gripper's stroke must fit inside one turn of servo 7's encoder from where the
   jaw is open. The stroke to the closing command is 52 mm (48 mm + 4 mm of overtravel), 52 / 12.5 mm = 4.16 rad on
   the 12.5 mm pitch radius, **2712 ticks** at 651.9 ticks/rad (the profile's 52152 ticks/m × 0.0125 m). Simulo maps
   a target to ticks as `clamp(zeroOffsetTicks + sign · q · ticksPerRadian, minTick, maxTick)` with the profile's
   `minTick` 0 and `maxTick` 4096 (`robot-sim:src/types/robotProfile.ts`: 4096 ticks per turn of the 12-bit encoder,
   whose readings therefore run 0–4095), and the wizard's zero is the reading with the jaw open (q = 0). So the
   open reading must leave 2712 ticks before the encoder's last reading in the closing direction: **at most 1383 if
   the reading rises as the jaw closes (1383 + 2712 = 4095), at least 2712 if it falls (2712 − 2712 = 0).** The
   profiles' placeholder zero, 2048 (`models/profiles/am-arm200-left-cloth.profile.json`), would not: the closing
   command would clamp at 4096 after 2048 ticks, 39.3 mm of travel, and the jaw would stop 8.7 mm open. Read servo
   7's position with torque off (Simulo's Real Robot panel, or upstream's Feetech debug tool), turn the horn by hand
   to a reading in range before the rack meshes, and note which way the reading moves as the jaw closes. How the
   wizard's zero capture treats a slide gripper is part of decision 031's question 2.
6. **Upper finger**: two M3 nuts into the bridge's hex traps; the upper finger onto the bridge with 2 × M3 × 8; the
   carrier and the upper pad slid in along y.
   *Check:* the upper pad stands 0.5 mm proud of the finger (`UPPER_PAD_PROUD`), so the pads meet at gap 0 before
   the PETG tips do; measure the grip flexure's two x-blades (0.8 mm) and the upper z-blades (1.0 mm); with the
   carriage moved by hand (torque off) the gap reads 48 mm fully open and the pads meet flat across their faces.

The rest of the gripper bench list (pad friction, the grip flexure's 6.7 N at 4 mm of overtravel, fatigue, both fingers
under 15 N, the press's table friction) needs the servo powered or a force gauge: it runs in [Calibrate](03-calibrate.md),
before the 20-grasp test.

## 3. Camera platform (decision 032)

Everything is in `hardware/camera-platform/README.md`: the print table (PETG, 0.2 mm layers, 4 walls, 5 top and bottom
layers, 40% gyroid, no supports, STLs already in their print orientation), the cut list (`results/parts.json`), and
assembly steps 1–9. The parts: `hardware/camera-platform/stl/` (16 gussets, each different; the slot key ×100; four
saddles; the adapter plate and two cheeks; the cradle), `hardware/camera-platform/step/`, and `hardware/camera-platform/bom.csv`.

1. [ ] Print the test slot key and run **H5** (above). Then the rest.
2. [ ] Assembly steps 1–6 of the platform README (cut, side walls, tower, adapter, boom).
3. [ ] **H4** (magnets): the cradle with the camera pulls off its seats at ≥ 3.9 N (three times its weight).
4. [ ] **H6** (table): the clamps reach the base side rails between their bottom gussets (y = 650–765 mm) from a table
       edge; else use the weighted base.
5. [ ] Steps 7–9 (camera on the cradle, cradle on the vees, stand on the table): section 5 below.

The platform's other checks run later: H2 (re-mount, ten cycles) in [Measure](02-measure.md), once the camera service
runs; H3 (arms running) in Calibrate's servo step and the first trial; H7 (drift) at calibration, after 24 h and after
7 days; H1 (tap test) needs the ZED Mini's IMU, which E1's camera service does not read (it takes the UVC video only):
reading it is UNVERIFIED (the ZED SDK on the NVIDIA Linux laptop is one way). Without H1, run H3, which H1 stands in for
(platform README, H1).

**Not yet confirmed for the cloth gripper:** decision 008's camera pose, footprint and park poses, and decision 032's
clearance checks, were computed with the stock jaws, and the cloth jaws have not been re-run against them (decisions
031 and 032). Build the stand, but do not clamp it in place until the agent has re-run that check.

**Buy or build (Connor, 7 Dec 2026; [decision 047](../decisions/047-connor-answers-7dec.md), answer 18):** "Don't buy anything, but I am willing to spend that
additional money on the platform parts or build my own for a lesser price that matches the specs. So continue using it
in sim". Nothing is bought now. Later he may buy decision 032's parts (the [shopping list](shopping-list.md): CAD 281.50
on the priced rows at the 4 Dec sale prices, which end on 10 Dec 2026, CAD 311.40 at regular prices, plus the steel
balls, clamps and glue, which are not priced), or build his own stand for less, if it meets the requirements below.
The designed stand stays the sim's model either way.

### Building your own stand

A substitute stand must meet each of these. Each comes from the spec or the decision named.

| Requirement | What it must do | Source |
| --- | --- | --- |
| Camera pose | The ZED Mini centred at (−0.005, 0) m in the zone frame, with its optical centres 0.94 m above the table and its baseline along the base-to-base line (`models/rig/camera.json`: left (−0.0365, 0), right (0.0265, 0)), looking straight down, within ±10 mm in position and ±1° in rotation; HD2K. *(Corrected 7 Dec 2026, from PR #38's merge note: this cell put both optical centres at (−0.005, 0, 0.94) m.)* The camera covers the fold area at every corner of that tolerance; the real pose then comes from E3's calibration | decision 008; spec 5, 9 (E3) |
| Clear of both arms | Every part of the stand, the camera and its cable stays outside both arms' guaranteed envelope plus the 30 mm margin, at any joint angles. With the stock jaws the envelope is 606.4 mm from each pan axis and 696.6 mm high. With the cloth jaws, decision 045 computed 0.661 m and 0.752 m by the same method, and the clearance re-run above decides. By arithmetic on those records (decision 047, answer 18), decision 032's front base gussets, 665.5 mm from the left pan axis, would sit about 25.5 mm inside the cloth envelope's 30 mm margin, though outside the envelope itself | decisions 008, 032, 045 |
| Decision 008's keep-out | Decision 008 reserved this volume for the platform (`models/rig/camera.json`, `platform_keepout`): the camera and its clamp, a boom along the shirt's axis at z 1.036–1.096 m, a post at (0, 0.60) m and a footprint column x ±0.15 m, y 0.55–0.85 m, beyond the collar. Every reserved box clears the stock jaws' envelope by the 30 mm margin. Decision 032's stand lies inside it except its two USB plug allowances, 245 mm above the arms' height bound. A part outside it is allowed only if the clearance row holds on that part's own boxes. Nothing hangs below the lens face (the platform README's cable route) | decisions 008, 032 |
| Sway, arms running (H3) | The ChArUco board's corners shift ≤ 1 px while both arms run a fold and when they park | decision 032; spec 7 ("must not sway when the arms move") |
| First mode (H1) | Decision 032's tap test, first mode ≥ 11 Hz with the ZED Mini's own IMU. That bar was derived on decision 032's frame model; for another stand it is recomputed on that stand's model, or H3 decides on its own | decision 032 (platform README, H1) |
| Re-mount (H2) | Ten remove-and-replace cycles of the camera: the board's corners move ≤ 1 px (p95) at HD2K | decision 032 |
| Drift (H7) | The board's corners within 1 px of the calibration image after 24 h and after 7 days, loaded and untouched | decision 032 |
| Held down | Clamped to the table, or ballast enough that it does not tip under decision 032's load case, a 10 N push toward the shirt at the boom (2.47 kg on the back rail for the designed stand; recomputed for another) | decision 032 |
| No actuator | A fixed stand, no motors | spec 7 |

A stand whose geometry differs from decision 032's model is measured (its members, its camera mount and its cable
route) and the sim model refit before any result rests on it. The clearance checks re-run on its boxes, the
placeholder keep-out is checked, and the camera pose comes from E3's calibration as it does for any stand.

## 4. Sensors (decision 033: Proposed, nothing recommended)

Spec 7: Connor buys a sensor only if one is recommended, and decision 033 has not recommended one: its paired
comparison over 500 seeds waits for Phase D's executor and expert. The free baseline (servo 7's position and load
after closing) needs nothing bought. The candidates, priced on 4 Dec 2026 and optional, are in the
[shopping list](shopping-list.md) and `hardware/sensors/cost-table.csv`: VCNL4040 USD 52.20, VL6180X 70.20,
VL53L4CD 72.20, magnetic pad 89.85, gap gauge 68.05 for both grippers; AnySkin's price is UNVERIFIED. The gripper's own
sensor provisions (a pocket for Pololu #2490, VL53L0X, and the magnetometer carrier, with their parts in
`hardware/gripper/bom.csv`) are not decision 033's candidates (open question 4 in the [index](README.md)). If one is
recommended, the agent writes the reader firmware, the sim model and the hardware-phase test first (spec 7).

## 5. Placement template, arms and camera

The template is Phase A's, unchanged: `hardware/template/placement-template-letter.pdf` or
`hardware/template/placement-template-a4.pdf` (and `placement-drawing.pdf` for the dimensions), generated from
`models/rig/placement.json` (status `Accepted (decisions 007 and 020)`, run `20261202-112528-A-arm-placement`). It is
already tiled for printing at 1:1, so this kit adds no file.

1. [ ] Check that `models/rig/placement.json`'s status starts with `Accepted`, and that no newer placement has been
       accepted since (the template README: the side folds may still move the bases).
2. [ ] Print, verify every page's 100 mm scale bar (100 ± 1 mm), cut, align and tape the pages, and check two
       far-apart registration crosses (within 2 mm), as `hardware/template/README.md` says. Tape the sheet flat.
3. [ ] **Each base on its solid outline**, the four Ø5.0 mm mounting holes (80.2 × 60.0 mm pattern) over their circles.
       Nothing under a base: the calibration's grid fit assumes the base origin at table level
       ([calibration.md](calibration.md), Before the session). How the bases are fixed to the table is UNVERIFIED
       (upstream gives no fastener); a clamp that does not lift the base works.
4. [ ] The built arm on the left outline, the second arm on the right (labelled on the sheet; section 6).
5. [ ] **The camera platform's base** on the hatched footprint beyond the collar, its post on the white square (posts
       at x = ±110 mm, y = 580 / 835 mm from the shirt centre; platform README step 9). Clamp it only after the cloth-jaw
       clearance re-run (section 3).
6. [ ] **Mount the camera** (platform README steps 7–8): photograph the serial-number label first ([Measure](02-measure.md),
       step 5); two M2 × 10 into the cradle wall, lenses down, no longer screws (2.0 mm of thread); tie the USB-C cable
       to the cradle's end tab within 25 mm of the plug, a service loop to the left cheek, then along the boom, back
       rail and back-left post, nothing hanging below the lens face; offer the cradle up under the vees.

## 6. The second AM-ARM200

Spec 2: the second arm is the same stock kit (links, servos, wiring, controller board and base unchanged), with the
cloth gripper in place of the stock jaws. Its parts are in `hardware/second-arm/bom.csv` (upstream's follower BOM;
why each price is what it is: `hardware/second-arm/README.md`). Both arms are identical builds (decision 002), and
each is calibrated where it stands, so either could go on either outline. The kit puts the built arm on the left
outline because the left profile's joint signs were set on it (decision 002); the second arm's signs, on the right,
are then a prior that its calibration checks. Leave the built arm's servos, EEPROM gains, profile and calibration as
they are while building this one: on it only the jaws change (section 2).

**What robot-sim documents about the built arm** (read only):

- `robot-sim:public/models/am-arm200/profile.json`: servo IDs 1–7 (shoulder pan, shoulder lift, elbow on STS3095;
  wrist flex, wrist yaw, wrist roll, gripper on STS3215), 1 Mbaud.
- `robot-sim:packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`: the built arm's signs (servos 2 and 3 are −1), its
  EEPROM gains (P = 32, D = 64 on all servos, D = 128 on servos 2–3, I = 0), a healthy target stream of about 26
  writes/s, and the working bring-up configuration. That configuration's `--torque-limit 0.9` is above this project's
  0.6 cap: do not copy it.
- `robot-sim:packages/robot-sim-bridge/bridge/README.md`: the gain flags (EEPROM, persistent), the 12 V supply's
  headroom (about 8–10 A for a 7-servo arm), 1000–4700 µF of bulk capacitance at the bus entry, the 9.5 V sag warning.
- `robot-sim:packages/robot-sim-bridge/docs/profiles-and-calibration.md`: the calibration wizard (range sweep with
  torque off, zero at the model's home pose, travel limits from the joint's range around that zero, homing-offset
  fingerprint that blocks mirroring after a servo's zero moves).
- `robot-sim:training/rl/artifacts/reach-v1/hardware_session.json`: the built arm's T2 hardware session (rail
  11.7–12.5 V, peak 27 °C).
- `models/profiles/am-arm200-right-cloth.profile.json` is the second arm's template profile: the first arm's servo map
  renamed, signs (1, −1, −1, 1, 1, 1, 1) a prior until its own calibration (decision 002).

**Questions first** (the [index](README.md), Open): the 12 V supply's current (upstream's 4 A against robot-sim's 8–10 A
advice) and whether to match the built arm's EEPROM gains.

**Print** (`AM-ARM:am-arm200/3d-print.md`): the follower parts in PLA, PETG or ABS, 4–6 walls ("6 walls are strongly
recommended"), 15–20% infill, the STLs' default orientation; the shoulder and elbow parts flat for strength, or upright
if they warp. Of the 14 follower STLs (`AM-ARM:am-arm200/stl/follower/`), print all except `OB_F_J7_Gripper.stl` and
`OB_F_J7_Jaw.stl` (replaced by the cloth gripper, whose `base.stl` is the upstream body cut at z = 35 mm) and
`OB_F_Camera.stl` (no wrist camera, decision 031); print one of `OB_F_J5_Pin_Bearing.stl` (with two 12 × 18 × 4 mm
bearings) and `OB_F_J5_Pin_No_Bearing.stl`, matching the built arm (which one it has is UNVERIFIED).

**Servo IDs** (`AM-ARM:am-arm200/hardware_assembly.md`, Servo ID Setup): one servo on the bus at a time, IDs 1–7 in the
profile's order, with upstream's `lerobot_alohamini` debug command or Feetech's FD debug tool at 1 000 000 baud. Label
each servo. Only the controller's 12 V supply and USB are connected; no bridge is running.

**Assemble** (upstream's follower steps, `AM-ARM:am-arm200/hardware_assembly.md`, Follower Arm (12V)): 1 label the
servos; 2 base and shoulder; 3 elbow (bearing and spacer, or the no-bearing pin); 4 the four heat-set inserts, straight
and flush; 5 wrist and the gripper linkage, with the cloth gripper of section 2 in place of the stock jaw; 6 **skip**
(the camera mount); 7 **skip** (upstream's optional friction pads: the cloth gripper has its own); 8 the controller in
its printed cover, slid into the base; 9 the final check: "each joint can rotate through its expected range without
cable tension or mechanical interference", by hand, unpowered.

**First power-up, torque off**: the arm's own 12 V supply and controller (spec 2), USB to the Mac. Connect it in Simulo's
Real Robot panel (one bridge per arm, `--watchdog-ms 450`, decision 039) with torque off and check that all seven IDs
answer, with no `VOLTAGE SAG` line in the bridge's terminal (it warns below 9.5 V; the built arm's rail read
11.7–12.5 V). Its calibration is the first step of
[Calibrate](03-calibrate.md).
