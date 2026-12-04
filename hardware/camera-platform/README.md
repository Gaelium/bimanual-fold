# Camera platform: fixed ZED Mini stand

A braced aluminium tower at the far (collar) end of the work surface, in the footprint the template prints for it,
carries a 2040 boom over the shirt; at the boom's
front end a printed adapter holds the ZED Mini through a three-groove kinematic mount, looking straight down from
0.94 m at the pose decision 008 chose. Printed PETG parts, bought 2020/2040 extrusion and M3 hardware; no actuators.
Decision: [032](../../docs/decisions/032-camera-platform.md). **Nothing has been printed or bought: the BOM waits
for Connor's approval (spec 7).**

![stand](renders/stand_iso.png)

| | |
| --- | --- |
| ![camera end](renders/camera_end.png) | ![exploded](renders/camera_end_exploded.png) |
| ![tower top](renders/tower_joints.png) | ![in the rig](renders/stand_in_rig.png) |

Turntable: `media/clips/camera-platform-turntable.mp4` (Git LFS). Printed parts in print orientation:
`renders/print_sheet.png`. The renders and the turntable come from the first run (`20261204-123936-C-camera-platform`);
the geometry they show is unchanged since, except inside the cheeks' nut slots (0.1 mm higher and 0.28 mm longer
since review round 3), which no render shows.

## Rebuild

```
.agent/bin/heavylock .venv/bin/python hardware/camera-platform/build.py                       # CAD, BOM, renders, turntable
.agent/bin/heavylock .venv/bin/python hardware/camera-platform/build.py --checks --record     # + every check, registry line
.venv/bin/python -m pytest -q tests/test_camera_platform_stand.py
```

`build.py` is the one entry point (paths from the repo root; `--no-media` skips the renders, `--skip-motions` the
~20 min fold-motion check). Sources in `stand/`: `params.py` (every number, each with its fetched source or labelled
PRIOR / UNVERIFIED), `geometry.py` (members, gussets, keep-out and clearance boxes), `parts_dims.py` and `parts.py`
(build123d solids), `frame.py` (3-D frame finite elements), `structure.py` (the stand's model), `mount.py` (the
kinematic coupling), `optics.py` (image shift at HD2K), `clearance.py`, `checks.py`, `render.py`.

Outputs: `step/` (each printed part in place, zone frame, mm; `stand_assembly.step` with every solid),
`stl/` (each printed part in its print orientation, z up, on the bed), `renders/`, `bom.csv`,
`results/parts.json` (volumes, filament, print boxes, cut list) and `results/checks.json` (every check below).

## Design

Zone frame (decision 008): origin at the nominal shirt centre, +x from the left arm's side to the right's, +y toward
the collar, z up from the table.

- **Tower.** Four 2020 posts (1000 mm) at x = ±110 mm, y = 580 and 835 mm, inside the footprint column decision 008
  reserved (x ±150 mm, y 550–850 mm). Base and top frames of 2020 (side rails 275 mm cut from 330 mm stock, cross
  rails 200 mm), one full-height 2020 diagonal in each of the four walls, ending at z = 970 mm just under the top frame.
  Joints: flat 4 mm PETG gussets screwed to the walls' outer faces with M3 screws into printed sliding slot keys that
  carry M3 nuts. The diagonals turn the posts' bending into axial load: without them (a portal frame) the first mode
  drops from 20.9 Hz to 3.2 Hz with rigid joints (screening, decision 032). Each diagonal's ends are cut to clear the
  members they meet, so the bracing load passes through the gussets and their screws alone (section 2).
- **Boom.** 2040 on edge, 865 mm cut from 1060 mm stock, from the back of the tower to 20 mm past the camera, resting
  on the two top cross rails, held by four printed L saddles (one each side of the boom on each rail).
- **Camera end.** The adapter (an 11 mm vee plate and two 14 mm cheeks that clamp the boom's side slots with four M3
  each) carries the three vees. The cradle (a 10 mm plate and an 8 mm wall) holds the ZED Mini by its two top-face M2
  holes (datasheet: 56 mm apart, at most 2.3 mm of thread; M2 × 10 through the 8 mm wall leaves 2.0 mm), with the
  lenses pointing down. The holes' distance from the camera's back face (the face opposite the lenses), 6.9 mm in the
  CAD (`parts_dims.cradle()`), was scaled off the datasheet drawing (page 4), which does not dimension it (around the
  holes its top view gives 14.44 mm, 13 mm and the 56 mm spacing); which face the holes are meant for is also
  UNVERIFIED (`models/rig/camera.json`).
  The cradle's 2.4 mm holes leave M2 only 0.2 mm of radial clearance, so check both on the camera before printing the
  cradle (Print). Three 1/4 in steel balls in the cradle's top face sit in the adapter's three vees.
- **Kinematic mount.** A Maxwell three-groove coupling [Slocum 2010]: each vee is two 1/4 in balls 9.0 mm apart in the
  vee plate (45° contact normals), each vee's axis points at the incentre of the ball triangle (Slocum's rule for
  stability), and a 10 × 5 mm N52 magnet above each vee pulls the cradle up into its seats, as in the magnet-preloaded
  steel-ball coupling of Kim, Slocum and Scott 2022. Six contacts, rank 6 (exactly constrained), condition number 66.
  The camera comes off with the cradle and goes back to the same pose without tools; a cable tie through the cradle's
  middle tie slot and the left cheek tethers it.
- **USB-C strain relief.** The cable is tied to the cradle's end tab within about 25 mm of the plug (the tie, not the
  plug, takes any pull), loops slack to the left cheek's tie slot (the service loop lets the cradle come off), then runs
  tied along the top of the boom, the back top rail and down the outer face of the back-left post. Which camera end
  carries the port is UNVERIFIED on the drawing, so both ends have a tab and a reserved plug volume. The service loop
  is not one of the cable boxes: keep it short and tied up between the end tab (z ≈ 0.97 m) and the cheek's slot
  (z ≈ 1.04 m), above the camera's lens face (z = 0.94 m), so it cannot sag into the image edge.

## Requirements and checks

All numbers from `results/checks.json` (run in the registry, see decision 032); priors and design inputs say so.

**1. Clear of both arms.**
- *Guaranteed envelope* (no sampling): decision 008's bound says every point of an arm with the stock jaws, at any
  joint angles, lies within 606.4 mm of its pan axis and below 696.6 mm. Every one of the stand's 50 boxes (members,
  gussets, printed parts, camera, plug allowances, cable route; the diagonals uncut, which is conservative) lies above
  726.6 mm or more than 636.4 mm from both pan axes: clear by the 30 mm margin plus at least 29.1 mm (the front base
  gussets, to the left arm).
- *Fold motions:* decision 006's exact box–box distance on every verified `from_above` fold motion of the placement
  run (`training/studies/camera/motions.py`, park → above pick → … → park at every Tier-1 zone sample), with the
  stand's boxes as the platform: none of the 5,313 motions (4,281,085 sampled arm configurations) comes within the 30 mm; the closest approach is at least 118.8 mm (a lower bound: the code's distance is exact only below 50 mm). The 384 motions that fail do so for the reasons decision 008 reported, none at the platform: 375 two-arm hem folds as straight joint-space paths (arm against arm) and 9 that dip under the table margin. Those 375 are not Gate A's planned two-arm hem fold (run `20261202-204552-A-two-arm-motion`), which this sampled check does not include; the guaranteed envelope above covers that fold, as it covers every motion at any joint angles.
- *Placeholder:* 48 of the 50 boxes lie inside decision 008's keep-out boxes (5 mm grid). The two that do not are the
  USB plug allowances, 45 mm beyond each camera end, which leave the `camera_and_clamp` box by up to 30.4 mm in x, at
  z ≥ 0.942 m: 245 mm above the arms' height bound. `models/rig/` is unchanged; the placeholder in `rig.xml` stays as
  it is and this stand is the difference.
- With Phase C's new jaws the envelope changes, and this check re-runs (decision 008).

**2. No sway.** A 3-D frame model of every member (Euler–Bernoulli beams; item profile 5 sections, 2020: A 1.8 cm²,
I 0.72 cm⁴, J 0.07 cm⁴; 2040: I 5.14 / 1.41 cm⁴, J 0.62 cm⁴; 6063 aluminium E 69 GPa, G 26 GPa; sources in
`params.py`), the camera-end masses from the CAD volumes (PETG 1.27 g/cm³ at a PRIOR 60 % fill) and the ZED Mini's
62.9 g (datasheet). Base corners pinned (the clamped base).

*The joints are the unknown.* Neither the rotational nor the translational stiffness of a printed gusset on M3 screws
and printed slot keys is known (no source, not measured). Each diagonal's ends are cut to clear the members they meet,
so all the bracing load passes through the gussets. An order-of-magnitude estimate of that path (not a measurement:
the 4 mm plate as a 20 mm strip in tension between the diagonal's and the post's screw pairs, 67–136 mm apart, PETG
1.5 GPa, k = E t w / L) gives 0.9–1.8 × 10⁶ N/m. The screws' bearing and the printed keys soften that path and a load
path in the plate wider than the strip stiffens it, so the estimate bounds neither side. The model runs over a grid
that spans both sides of it (PRIOR ranges): joint translation 10⁹ (stiff: the ASSUMPTION behind the rotational sweep),
10⁷, 3 × 10⁶, 10⁶ and 3 × 10⁵ N/m; joint rotation rigid, 1000 and 100 Nm/rad; and two models of the boom
saddles: a 30 mm aluminium 2020 link (the baseline ASSUMPTION: the boom bears on the front rail with 22.5 N) and the
printed flanges each bending on its own (a soft bound; taken as one section, they give 20.6 Hz, as aluminium does).

| | rigid joints | rotation 100 Nm/rad | translation 10⁶ N/m, rotation 100 Nm/rad | softest model (3 × 10⁵ N/m, 100 Nm/rad, PETG saddles) |
| --- | --- | --- | --- | --- |
| first mode (camera sideways + boom twist) | 20.9 Hz | 14.1 Hz | 7.7 Hz | 5.2 Hz |
| image shift, 1 m/s² table acceleration along x | 0.35 px | 0.62 px | 1.68 px | 3.47 px |
| image shift, 1 N at the camera along x | 1.36 px (5.8 N/mm) | 4.13 px | 5.38 px | 9.80 px |

Over all 32 models: first mode 5.2–20.9 Hz, 0.35–3.47 px per 1 m/s² and 1.36–9.80 px per 1 N sideways. With rigid
joints the shifts along y and z are 4–26 times smaller than along x: per 1 N, 0.05 and 0.16 px against 1.36 px (26 and
8.6 times smaller); per 1 m/s², 0.019 and 0.081 px against 0.35 px (18 and 4.3 times). The joints' translation matters
as much as their rotation: at the estimate's 10⁶ N/m the first mode is 7.5–11.0 Hz. Every model with a first mode of
at least 11 Hz keeps 1 m/s² under 1 px (the worst 0.87 px); the 12 that do not all lie at or below 10.3 Hz. That sets
the tap test's bar (H1). The stand sags 0.17 mm and tilts 0.34 mrad under its own weight (0.79 px, rigid joints); the
camera is calibrated on the loaded stand, so this is static. The disturbances (1 m/s², 1 N) are design inputs, not
measurements of the arms' effect on the table, and the model applies them quasi-statically. If the arms shake the
table near the stand's first mode, the response grows by up to 1/(2ζ): 10–50 times at the PRIOR damping below
(`resonant_amplification` in `results/checks.json`). The model cannot bound that; H3, with the arms running, does.
After a disturbance, at an unsourced PRIOR damping ratio of 1–5 %, the sway decays to 1 % in 1.3–6.7 s at 11 Hz
(0.7–3.5 s with rigid joints).

*The back saddles hold the boom down.* The camera end overhangs the front rail, so the back rail's reaction is
negative: the two back saddles carry 11.9 N of tension through their printed flanges. PETG creeps under a sustained
load, so the camera could pitch slowly after calibration: H7 checks for drift. A 1.2 kg weight on the boom's back
end, over the back rail, would bring that tension to zero.

*Clamp or weight:* free-standing, the stand's 6.27 kg resists tipping forward (the boom overhangs the front edge by
590 mm) with a static safety factor of 2.33, but a 10 N push toward the shirt at the boom needs 2.47 kg of ballast
on the back rail. **Clamp the two base side rails to the table** (two clamps; the stiffness above assumes a clamped
base). Put one clamp on each side rail between its two bottom gussets (y = 0.65–0.765 m), where the rail's top and
outer face are free. The clamps are not among the stand's 50 clearance boxes. Taken as a box 60 mm either side of
the rail and 100 mm tall over that length, each clamp clears both arms' guaranteed envelope by the 30 mm margin plus
at least 94.5 mm (`test_base_clamps_go_between_the_side_rails_bottom_gussets`). Not at the rails' front ends: the front base
gussets clear the envelope by only 29.1 mm beyond the margin, and a clamp body there, reaching to y = 0.51 m, would
come about 40 mm inside it. Not at the back ends either: the back posts, the back bottom gussets (155 mm up the outer face)
and the side diagonals' feet occupy them. The frame model pins the base's four corners; two clamps between the gussets
approximate that, and H1 measures the stand as it is clamped. A weighted base (≥ 2.5 kg on the back rail, rubber
feet) is the fallback if no table edge is within reach; whether one is depends on the real table, which is
UNVERIFIED.

**3. Repeatable re-mount.** Hertz contact of steel balls (E 200 GPa, ν 0.29, Kim 2022 table 2) at a design preload of
3 N per ball: 6.2 N/µm per contact, so the coupling's own compliance is negligible. Repeatability maps to the image as
(p95 over 2,000 Monte Carlo trials of independent contact errors):

| per-contact seating error | 1 µm | 3.74 µm | 10 µm | 50 µm |
| --- | --- | --- | --- | --- |
| image shift (max over the table, p95) | 0.16 px | 0.58 px | 1.56 px | 7.79 px |

Cited repeatabilities: Kim, Slocum and Scott measured 3.06 µm (horizontal) and 3.74 µm (vertical) RMS on a
magnet-preloaded steel-ball headplate; Slocum's review reports sub-micron for steel on steel at first and about
10 µm after several hundred cycles, and tens of µm for compliant (sheet-metal) vees. Here the balls are steel on
steel but seated in printed sockets: **this coupling's repeatability is UNVERIFIED** until H2. The ball triangle is
small (32 mm across in y) on a cradle sized to the camera body, which is only 26.5 mm wide across it (y): that is the
26.5 mm of the datasheet's 124.5 × 30.5 × 26.5 mm (`models/rig/camera.json` `body.size_m`; 30.5 mm is the body's depth
along the optical axis). So rotation dominates: at 10 µm the camera tilts 0.78 mrad (p95).

**4. USB-C strain relief:** above. **5. Printable:** every printed part has, in its print orientation, no downward
face steeper than 45° from vertical outside its declared bridges (hole and pocket roofs, widest 11.6 mm: the magnet
pockets), and the largest parts (gussets F_hi_top and B_lo_top, on the diagonal) need a 198.3 mm square bed (the
printer is UNVERIFIED). A 200 mm bed leaves 1.7 mm, no room for a brim or skirt: print those two without one, or on
a larger bed. Fasteners are M3 except the camera's own M2 holes.

## Bill of materials

`bom.csv`: every bought part with link, vendor, price, currency and fetch date (BC Robotics, CAD, fetched 2026-12-04),
plus filament per printed part. Priced total CAD 281.50 at the prices fetched (taxes and shipping not included).
Five of the priced rows were on sale on the fetch date: the 330 mm and 200 mm 2020 (CAD 5.50 and 5.25 each, regular
7.15 and 6.15), the M3 screw set (11.50, regular 14.95), the M3 nut pack (1.00, regular 1.95) and the cable ties (0.75,
regular 0.95). Each page's offer data end its sale on 2026-12-10. **At the regular prices the priced total is CAD
311.40** (281.50 + 13.80 + 6.60 + 3.60 + 0.20 + 5.70; `build.bom_totals`); each sale row's note gives its regular
price. Unpriced: the nine 1/4 in steel balls (UNVERIFIED: every vendor tried refused an automated read or listed no
price; tried list in `params.py`), two clamps and glue. The 1000 mm 2020, the 1060 mm 2040, the M3 screw sets and the
magnets were on back order on the fetch date ('Temporarily Out Of Stock'). Four M3 sets give exactly the 80 M3 × 10
the gussets take, none spare: a fifth set (CAD 11.50 at the sale price, 14.95 regular; in neither total) would give
20 spares, which is Connor's call with the BOM. The ZED Mini's box includes a 4 m and a 1.5 m USB-C cable
(Stereolabs store page).

*Nuts.* The 104 nuts in the printed pockets (100 slot keys, 4 cheek slots) are bought on their own: six packs of
BC Robotics' M3 Nut - 20 Pack (KIT-051; in stock, CAD 1.00 a pack on sale on the fetch date, regular CAD 1.95). Its
page says 'The nuts measure 5.5mm in diameter and 2.5mm thick'. The pockets read
5.5 mm as across flats: it is the spanner size of a DIN 934 M3 nut (Wikipedia, 'ISO metric screw thread', fetched
2026-12-04); read as across corners, the flats would be 4.76 mm. The reading is UNVERIFIED until H5. The M3 screw
set's own 160 nuts are not used in the pockets: its page says 'The nuts are 6mm diameter and 2.3mm thick' without
saying across flats or across corners, and 6.0 mm across flats would not go into a 5.7 mm pocket. URLs, fetch dates
and checksums in `params.py` (`bc_m3_nut`, `bc_m3_set`, `wiki_iso_metric`).

## Print

PETG (Prusament datasheet: 250 °C nozzle, 80 °C bed), 0.2 mm layers, 4 walls, 5 top / bottom layers, 40 % gyroid,
no supports. Orientation (the STL are already in it):

| part | qty | on the bed |
| --- | --- | --- |
| gussets (16, each different) | 16 | inner face (the face on the extrusions) |
| slot keys | 100 | flange; the nut pocket (5.7 mm across flats, 2.6 mm deep, for the 5.5 × 2.5 mm nut) opens onto the bed, its roof bridges 5.7 mm |
| boom saddles | 4 | horizontal flange; the two boom holes bridge |
| adapter vee plate | 1 | in-use top face: the vee face up, ball sockets print as bowls; magnet pockets bridge |
| adapter cheeks | 2 | outer face: the boom screw counterbores print vertical; plate-screw holes and nut slots (5.9 × 2.7 mm, ending 3.28 mm past the screw axis) bridge |
| cradle | 1 | the wall's outer face: the M2 holes print vertical; ball sockets and tie slots bridge |

Print one slot key first and slide it into the bought extrusion: its 5.6 mm neck and 9.6 mm flange are fitted to a
nominal 6 mm slot, and the bought profile's slot cavity is UNVERIFIED.

Before printing the cradle, check its M2 holes against the camera in hand: that the two holes are on the face the
cradle wall takes (the top face in the datasheet's top view), 56 mm apart, and how far their centres lie from the
back face (the face opposite the lenses). The CAD's 6.9 mm was scaled off the drawing (UNVERIFIED). If the camera
differs, change `z_hole` (or the spacing) in `parts_dims.cradle()` and rebuild before printing: the 2.4 mm holes
leave M2 only 0.2 mm of radial clearance.

## Assembly

1. Measure the four 1000 mm posts and the four 200 mm cross rails, which go in uncut: the vendor publishes no length
   tolerance (UNVERIFIED), and the tower comes out square only if the four posts match and the four cross rails match.
   If a set differs, cut it together (clamped side by side, one pass) to its shortest piece; shorter posts lower the
   camera by as much, which the calibration measures. Cut the four diagonals (979.8 mm for the side walls, 971.8 mm
   for the front and back, both ends mitred as the STEP shows; `results/parts.json` lists every cut), the four side
   rails (275 mm) and the boom (865 mm from the 1060 mm 2040; an uncut boom would stand 195 mm past the back of the
   tower, outside decision 008's reserved volume), each set of equal pieces clamped together. Deburr.
2. Press an M3 nut (KIT-051) into each slot key. Build the two side walls flat on the bench: posts, base and top side rails, the
   diagonal, the eight wall gussets, keys slid into the slots, screws loose. Square each wall, then tighten.
3. Join the side walls with the four cross rails and the front and back walls' gussets and diagonals. Check the
   tower square (diagonals of the top frame equal) and tighten.
4. Glue the six vee-pair balls into the vee plate's sockets and a magnet into each magnet pocket (epoxy or
   cyanoacrylate). Slide a KIT-051 nut into each of the four cheek nut slots from the cheek's outer face, flats to the
   slot walls, until it stops: it is then on the screw axis to within 0.1 mm. Screw the vee plate to the two cheeks
   (four M3 × 16 from the vee face into those nuts).
5. Slide the cheeks' keys into the boom's side slots at its front end (the screws 22 mm and 52 mm behind the boom's
   front end, as the STEP places them); tighten the eight M3 × 12.
6. Lay the boom on the top cross rails with its back end flush with the back rail; fit the four saddles and tighten.
7. Glue the three cradle balls into the cradle's sockets. Screw the ZED Mini to the cradle wall (two M2 × 10, lenses
   down, 2.0 mm of thread: do not use longer screws). Tie the USB-C cable to the cradle's end tab within 25 mm of the
   plug, leave a short service loop to the left cheek's tie slot, tied up so no part of it hangs below the camera's
   lens face, and tie the cable along the boom, the back top rail and the back-left post. Tie the tether (cradle middle slot to the left cheek).
8. Offer the cradle up under the vees: the magnets pull it into its seats.
9. Set the stand on the table with its posts at x = ±110 mm, y = 580 / 835 mm from the template's shirt centre, and
   clamp both base side rails to the table, one clamp on each rail between its two bottom gussets (y = 650–765 mm;
   never at the rails' front ends, toward the arms: section 2).

## Hardware-phase checks

None of these has been run. Each is a pass/fail with the expected value from this design; H3's settling time is a
measurement, not a bar.

- **H1 Tap test:** record the ZED Mini's own IMU while tapping the boom tip sideways. The datasheet (Rev1.4) lists a
  gyroscope and an accelerometer sampled at 800 Hz; they sit in the camera, whose 62.9 g the model already carries, so
  they add no mass. The rate at which the SDK delivers their samples is UNVERIFIED; it must exceed twice the highest
  modelled first mode (2 × 20.9 = 41.8 Hz). Do not tape a phone to the cradle: its mass is comparable to the 0.31 kg
  camera end and pulls the measured mode below the stand's own. On the frame model with a point mass at the camera
  centre (design arithmetic, not in the registered run; `test_h1_sensor_mass_on_the_cradle` checks it), 150–200 g, an
  illustrative phone mass (not cited), takes the lowest-frequency model above the bar from 11.9 to 9.9–9.4 Hz and the
  rigid-joint stand from 20.9 to 17.6–16.8 Hz: a stand that meets the bar would fail it. A separate accelerometer must
  weigh a few grams (5 g costs under 0.1 Hz); anything heavier needs the bar recomputed with its mass on the frame
  model. Bar: first mode ≥ 11 Hz, the lowest at which every modelled stand keeps 1 m/s² under 1 px (the model spans
  5.2–20.9 Hz over the joints' unknown stiffness and the saddles, section 2). Record the decay and its damping ratio
  (log decrement; the 1–5 % above is a PRIOR). The frequency alone does not say whether the joints are soft in
  rotation or in translation. Below 11 Hz: re-tighten every gusset screw and re-test; then run H3, the requirement H1
  stands in for, and keep the stand if H3 passes. If H3 fails too, stiffen the bracing path at the diagonals' ends
  first (a third M3 per member end, 6 mm gussets, or bought aluminium plates, in that order), re-test, and record it
  in decision 032.
- **H2 Re-mount:** a fixed ChArUco board on the table; ten remove-and-replace cycles of the cradle; the board's corners
  move ≤ 1 px (p95) at HD2K between cycles. This is the coupling's repeatability.
- **H3 Arms running:** the board's corners while both arms run a fold and when they park: shift ≤ 1 px. Also measure,
  as a quantity for the Phase D executor's capture delay after a park and not as a bar, the time from park until the
  corners stay within 0.1 px (a tenth of the budget) of where they come to rest. The design gives no expected value:
  at the PRIOR 1–5 % damping, decay to 10 % takes 0.67–3.3 s at 11 Hz and 0.35–1.8 s with rigid joints
  (`results/checks.json`, `settle_at_h1_bar` and `settle_rigid`); H1's damping ratio narrows it.
- **H4 Magnets:** the cradle with the camera pulls off its seats at ≥ 3 × its weight (≥ 3.9 N); else add a magnet or a
  stronger grade.
- **H5 Slot key and nuts** (before printing the other 99 keys): a bought KIT-051 nut drops into the test key's
  pocket, and it does not turn when an M3 screw is tightened into it (this checks the page's 5.5 mm read as across
  flats; if the nut does not go in, or turns, change `NUT_CLEAR_MM` in `params.py`, rebuild and print another test
  key). The key slides into the bought profile and holds an M3 × 10 tight through a 4 mm gusset. A fully tightened
  M3 × 10 comes out about 1.2 mm past the key's flange, about 6.0 mm below the profile face, and the bought profile's
  slot cavity is UNVERIFIED: the screw must not bottom out in it (if it does, an M3 × 8 from the set engages about
  1.8 mm of the 2.5 mm nut). After the cheeks are printed, a nut slides into each cheek slot and stops on the screw
  hole.
- **H6 Table:** the clamps reach the base side rails between their bottom gussets (y = 650–765 mm) from a table
  edge; else use the weighted base.
- **H7 Drift** (PETG creep at the back saddles, section 2): the fixed board's corners at calibration, after 24 h and
  after 7 days with the stand loaded and untouched: within 1 px of the calibration image. Else put a 1.2 kg weight on
  the boom's back end over the back rail (or bought metal brackets for the back saddles) and recalibrate.

## Not verified

The joints' rotational and translational stiffness and the saddles' (hence the range; the gusset-path estimate is
design arithmetic, not a measurement), PETG creep at the back saddles, the bought profiles' sections and alloy (item's
published sections and the 6063 datasheet stand in), the arms' real disturbance of the table, damping, the magnets'
pull, the coupling's repeatability, the steel balls' price, the plug's size and which end carries it, the slot key's
fit, whether the M3 nut page's 5.5 mm is across flats (H5), the cradle's M2 hole position (scaled off the drawing)
and which camera face carries the holes (checked before printing the cradle), whether the five sale prices still hold
when the BOM is ordered (the pages' offer data end them on 2026-12-10), the printer's bed size, the table's edge, the
bought posts' and cross rails' length tolerance, the rate at which the SDK delivers the ZED Mini's IMU samples. No
part was printed or bought.
