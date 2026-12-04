# Camera platform: fixed ZED Mini stand

A braced aluminium tower beside the far edge of the work surface carries a 2040 boom over the shirt; at the boom's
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
`renders/print_sheet.png`.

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
  drops from 20.9 Hz to 3.2 Hz (screening, below).
- **Boom.** 2040 on edge (1060 mm stock, uncut), from the back of the tower to 20 mm past the camera, resting on the two
  top cross rails, held by four printed L saddles (one each side of the boom on each rail).
- **Camera end.** The adapter (an 11 mm vee plate and two 14 mm cheeks that clamp the boom's side slots with four M3
  each) carries the three vees. The cradle (a 10 mm plate and an 8 mm wall) holds the ZED Mini by its two top-face M2
  holes (datasheet: 56 mm apart, at most 2.3 mm of thread; M2 × 10 through the 8 mm wall leaves 2.0 mm), with the
  lenses pointing down. Three 1/4 in steel balls in the cradle's top face sit in the adapter's three vees.
- **Kinematic mount.** A Maxwell three-groove coupling [Slocum 2010]: each vee is two 1/4 in balls 9.0 mm apart in the
  vee plate (45° contact normals), each vee's axis points at the incentre of the ball triangle (Slocum's rule for
  stability), and a 10 × 5 mm N52 magnet above each vee pulls the cradle up into its seats, as in the magnet-preloaded
  steel-ball coupling of Kim, Slocum and Scott 2022. Six contacts, rank 6 (exactly constrained), condition number 66.
  The camera comes off with the cradle and goes back to the same pose without tools; a cable tie through the cradle's
  middle tie slot and the left cheek tethers it.
- **USB-C strain relief.** The cable is tied to the cradle's end tab within about 25 mm of the plug (the tie, not the
  plug, takes any pull), loops slack to the left cheek's tie slot (the service loop lets the cradle come off), then runs
  tied along the top of the boom, the back top rail and down the outer face of the back-left post. Which camera end
  carries the port is UNVERIFIED on the drawing, so both ends have a tab and a reserved plug volume.

## Requirements and checks

All numbers from `results/checks.json` (run in the registry, see decision 032); priors and design inputs say so.

**1. Clear of both arms.**
- *Guaranteed envelope* (no sampling): decision 008's bound says every point of an arm with the stock jaws, at any
  joint angles, lies within 606.4 mm of its pan axis or below 696.6 mm. Every one of the stand's 50 boxes (members,
  gussets, printed parts, camera, plug allowances, cable route; the diagonals uncut, which is conservative) lies above
  726.6 mm or more than 636.4 mm from both pan axes: clear by the 30 mm margin plus at least 29.1 mm (the front base
  gussets, to the left arm).
- *Fold motions:* decision 006's exact box–box distance on every verified `from_above` fold motion of the placement
  run (`training/studies/camera/motions.py`, park → above pick → … → park at every Tier-1 zone sample), with the
  stand's boxes as the platform: none of the 5,313 motions (4,281,085 sampled arm configurations) comes within the 30 mm; the closest approach is at least 118.8 mm (a lower bound: the code's distance is exact only below 50 mm). The 384 motions that fail do so for the reasons decision 008 reported, none at the platform: 375 two-arm hem folds as straight joint-space paths (arm against arm) and 9 that dip under the table margin.
- *Placeholder:* 48 of the 50 boxes lie inside decision 008's keep-out boxes (5 mm grid). The two that do not are the
  USB plug allowances, 45 mm beyond each camera end, which leave the `camera_and_clamp` box by up to 30.4 mm in x, at
  z ≥ 0.942 m: 245 mm above the arms' height bound. `models/rig/` is unchanged; the placeholder in `rig.xml` stays as
  it is and this stand is the difference.
- With Phase C's new jaws the envelope changes, and this check re-runs (decision 008).

**2. No sway.** A 3-D frame model of every member (Euler–Bernoulli beams; item profile 5 sections, 2020: A 1.8 cm²,
I 0.72 cm⁴, J 0.07 cm⁴; 2040: I 5.14 / 1.41 cm⁴, J 0.62 cm⁴; 6063 aluminium E 69 GPa, G 26 GPa; sources in
`params.py`), the camera-end masses from the CAD volumes (PETG 1.27 g/cm³ at a PRIOR 60 % fill) and the ZED Mini's
62.9 g (datasheet). Base corners pinned (the clamped base).

| | rigid joints | joints 1000 Nm/rad | joints 100 Nm/rad |
| --- | --- | --- | --- |
| first mode (camera sideways + boom twist) | 20.9 Hz | 18.2 Hz | 14.1 Hz |
| image shift, 1 m/s² table acceleration along x | 0.35 px | 0.41 px | 0.62 px |
| image shift, 1 N at the camera along x | 1.36 px (5.8 N/mm) | 1.70 px | 4.13 px |

Along y and z the shifts are 10–20 times smaller (1 N: 0.05 and 0.16 px). The gusset joints' rotational stiffness is
not known (no source, not measured), hence the range; the tap test (H1) measures the first mode. The stand sags
0.17 mm and tilts 0.34 mrad under its own weight (0.79 px); the camera is calibrated on the loaded stand, so this is
static. The disturbances (1 m/s², 1 N) are design inputs, not measurements of the arms' effect on the table. After a
disturbance, at an unsourced PRIOR damping ratio of 1–5 %, the sway decays to 1 % in 0.7–3.5 s.

*Clamp or weight:* free-standing, the stand's 6.27 kg resists tipping forward (the boom overhangs the front edge by
600 mm) with a static safety factor of 2.33, but a 10 N push toward the shirt at the boom needs 2.47 kg of ballast
on the back rail. **Clamp the two base side rails to the table** (two clamps; the stiffness above assumes a clamped
base). A weighted base (≥ 2.5 kg on the back rail, rubber feet) is the fallback if the table edge is out of reach;
whether it is depends on the real table, which is UNVERIFIED.

**3. Repeatable re-mount.** Hertz contact of steel balls (E 200 GPa, ν 0.29, Kim 2022 table 1) at a design preload of
3 N per ball: 6.2 N/µm per contact, so the coupling's own compliance is negligible. Repeatability maps to the image as
(p95 over 2,000 Monte Carlo trials of independent contact errors):

| per-contact seating error | 1 µm | 3.74 µm | 10 µm | 50 µm |
| --- | --- | --- | --- | --- |
| image shift (max over the table, p95) | 0.16 px | 0.58 px | 1.56 px | 7.79 px |

Cited repeatabilities: Kim, Slocum and Scott measured 3.06 µm (horizontal) and 3.74 µm (vertical) RMS on a
magnet-preloaded steel-ball headplate; Slocum's review reports sub-micron for steel on steel at first and about
10 µm after several hundred cycles, and tens of µm for compliant (sheet-metal) vees. Here the balls are steel on
steel but seated in printed sockets: **this coupling's repeatability is UNVERIFIED** until H2. The small triangle
(the camera body is 28 mm deep) makes rotation dominate: at 10 µm the camera tilts 0.78 mrad (p95).

**4. USB-C strain relief:** above. **5. Printable:** every printed part has, in its print orientation, no downward
face steeper than 45° from vertical outside its declared bridges (hole and pocket roofs, widest 11.6 mm: the magnet
pockets), and the largest part fits a 198.3 mm square bed (the printer is UNVERIFIED; a 200 mm bed fits with 1.7 mm to
spare). Fasteners are M3 except the camera's own M2 holes.

## Bill of materials

`bom.csv`: every bought part with link, vendor, price, currency and fetch date (BC Robotics, CAD, fetched
2026-12-04), plus filament per printed part. Priced total CAD 275.50 (taxes and shipping not included). Unpriced:
the nine 1/4 in steel balls (UNVERIFIED: every vendor tried refused an automated read or listed no price; tried list in
`params.py`), two clamps and glue. The 1000 mm 2020 and the 1060 mm 2040 were on back order on the fetch date. The
ZED Mini's box includes a 4 m and a 1.5 m USB-C cable (Stereolabs store page).

## Print

PETG (Prusament datasheet: 250 °C nozzle, 80 °C bed), 0.2 mm layers, 4 walls, 5 top / bottom layers, 40 % gyroid,
no supports. Orientation (the STL are already in it):

| part | qty | on the bed |
| --- | --- | --- |
| gussets (16, each different) | 16 | inner face (the face on the extrusions) |
| slot keys | 100 | flange; the nut pocket opens onto the bed, its roof bridges 5.7 mm |
| boom saddles | 4 | horizontal flange; the two boom holes bridge |
| adapter vee plate | 1 | in-use top face: the vee face up, ball sockets print as bowls; magnet pockets bridge |
| adapter cheeks | 2 | outer face: the boom screw counterbores print vertical; plate-screw holes and nut slots bridge |
| cradle | 1 | the wall's outer face: the M2 holes print vertical; ball sockets and tie slots bridge |

Print one slot key first and slide it into the bought extrusion: its 5.6 mm neck and 9.6 mm flange are fitted to a
nominal 6 mm slot, and the bought profile's slot cavity is UNVERIFIED.

## Assembly

1. Cut the four diagonals (979.8 mm for the side walls, 971.8 mm for the front and back, both ends mitred as the
   STEP shows; `results/parts.json` lists every cut) and the four side rails (275 mm). Deburr.
2. Press an M3 nut into each slot key. Build the two side walls flat on the bench: posts, base and top side rails, the
   diagonal, the eight wall gussets, keys slid into the slots, screws loose. Square each wall, then tighten.
3. Join the side walls with the four cross rails and the front and back walls' gussets and diagonals. Check the
   tower square (diagonals of the top frame equal) and tighten.
4. Glue the six vee-pair balls into the vee plate's sockets and a magnet into each magnet pocket (epoxy or
   cyanoacrylate). Screw the vee plate to the two cheeks (four M3 × 16 from the vee face into the cheek nut slots).
5. Slide the cheeks' keys into the boom's side slots at its front end (the screws 22 mm and 52 mm behind the boom's
   front end, as the STEP places them); tighten the eight M3 × 12.
6. Lay the boom on the top cross rails with its back end flush with the back rail; fit the four saddles and tighten.
7. Glue the three cradle balls into the cradle's sockets. Screw the ZED Mini to the cradle wall (two M2 × 10, lenses
   down, 2.0 mm of thread: do not use longer screws). Tie the USB-C cable to the cradle's end tab within 25 mm of the
   plug, leave a service loop to the left cheek's tie slot and tie the cable along the boom, the back top rail and the
   back-left post. Tie the tether (cradle middle slot to the left cheek).
8. Offer the cradle up under the vees: the magnets pull it into its seats.
9. Set the stand on the table with its posts at x = ±110 mm, y = 580 / 835 mm from the template's shirt centre, and
   clamp both base side rails to the table.

## Hardware-phase checks

None of these has been run. Each is a pass/fail with the expected value from this design.

- **H1 Tap test:** an accelerometer on the cradle (a phone's will do) while tapping the boom tip sideways: first mode ≥ 14 Hz (the model gives 14.1–20.9 Hz over the joint-stiffness range); decay to 1 % within
  4 s. Below 14 Hz, the joints are softer than 100 Nm/rad: re-tighten, add gussets, or reconsider (decision 032).
- **H2 Re-mount:** a fixed ChArUco board on the table; ten remove-and-replace cycles of the cradle; the board's corners
  move ≤ 1 px (p95) at HD2K between cycles. This is the coupling's repeatability.
- **H3 Arms running:** the board's corners while both arms run a fold and when they park: shift ≤ 1 px, settled
  within 0.5 s of park.
- **H4 Magnets:** the cradle with the camera pulls off its seats at ≥ 3 × its weight (≥ 3.9 N); else add a magnet or a
  stronger grade.
- **H5 Slot key** (before printing the rest): slides into the bought profile and holds an M3 screw tight.
- **H6 Table:** the clamps reach the base rails from the table edge; else use the weighted base.

## Not verified

The joints' rotational stiffness (hence the range), the bought profiles' sections and alloy (item's published
sections and the 6063 datasheet stand in), the arms' real disturbance of the table, damping, the magnets' pull, the
coupling's repeatability, the steel balls' price, the plug's size and which end carries it, the slot key's fit, the
printer's bed size, the table's edge. No part was printed or bought.
