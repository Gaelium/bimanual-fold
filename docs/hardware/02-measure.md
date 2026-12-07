# Session 2: Measure (spec 11, step 2; no arms moving)

Spec 11: "weigh and measure the calibration shirt and an unseen second shirt, in solid colours that contrast with the
surface; cantilever bending length, a two-point hang and the friction angle; ZED Mini captures of the empty surface,
the flat shirt, a folded shirt and a calibration board; the camera's serial number." Both arms stay switched off for
the whole session.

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

Every expected value below is a **prior**: the model's input before the hardware phase (decision 026's material
priors in `models/cloth/material_priors.json`, decision 005's youth XS chart and the garment generator), not a
prediction of Connor's shirts. A reading outside a prior range is a result, not an error, unless a step says to stop.

## What each measurement refits

| Measurement | Refits (spec 6, spec 11 step 4) | Bar it feeds |
| --- | --- | --- |
| Shirt mass and flat dimensions | the shirt size, pinned to the measured shirts; areal density ρ_A = mass / fabric area | |
| Cantilever bending length | bending stiffness | Gate B real fit: sim within 20% of the measured bending length |
| Two-point hang (sag and elongation) | bending, stretch and mass together; stretch from the elongation | Gate B real fit: sim within 1.5 cm RMS of the measured hang |
| Friction angles | cloth-on-surface μ_cs (the table friction) and cloth-on-cloth μ_cc | |
| A filmed release (decision 026's recommended addition) | damping | |
| ZED Mini captures | E1's accuracy on real captures (plane ≤ 2 mm RMS, a 10 mm step within ±2 mm); the background for the cloth mask; real folded-shirt heights against the sim's (decision 036, Connor, 4 Dec: the depth render left Gate B and the hardware phase compares real folded shirts) | E1 (spec 9) |
| The camera's serial number | the factory calibration file `SN<serial>.conf` for rectification (decision 034) | |

After the refit, the randomization ranges are the fit ±30% unless the measured spread says otherwise (spec 6).

## Before the session

- [ ] The **calibration shirt** and the **unseen second shirt**: solid colours that contrast with the surface (spec 12).
      The calibration shirt is the target, a Gildan 5000B youth XS (decisions 005 and 020); the unseen shirt is another
      shirt of a size the zone covers (step 1's check). In decision 034's renders a perfectly solid shirt was the
      hardest case for stereo depth (cloth-height error 4.83 mm flat and 10.01 mm folded, against 2.75 and 6.72 mm for
      the sampled textures), dark solid shirts the worst; this may matter when the colour is chosen (spec 12 asks for a
      solid colour). How much texture a real jersey shows the camera is UNVERIFIED (decision 034). If the shirts are to be washed before the trials, wash them before this session: they are
      measured as they will be folded. Whether Connor has them is UNVERIFIED.
- [ ] Tools (Connor's own; none is in a BOM): a kitchen scale (note its resolution), a tape measure and a steel rule, a
      protractor or a phone inclinometer, calipers, masking tape, binder clips and a rigid straight bar, a stiff flat
      board at least as long as the shirt (for the friction angle), a sheet of plain printer paper, a background of known
      pitch for the hang photos (a cutting mat, squared paper, or a printed sheet whose 100 mm scale bar you have
      checked), the phone on a stand.
- [ ] The camera platform built and the ZED Mini on its cradle, its USB cable to the Mac ([Build](01-build.md)).
- [ ] `hardware/calibration/charuco-board-letter.pdf` (or `-a4`) printed at 100% on matte paper, its 100 mm scale bar
      measured (100 ± 1 mm).
- [ ] `<session>` is a new folder `../bimanual-fold-raw/hw/measure/<date>/`. The agent writes each reading Connor reads
      out into `<session>/measure.json`, with its unit, and registers the session in `experiments/registry.jsonl`
      (phase `HW`) afterwards. The camera's serial and its `.conf` stay in `<session>`.

## Step 1. Weigh and measure both shirts

1. [ ] Weigh each shirt (dry, labels on). Record grams and the scale's resolution.
2. [ ] Lay each shirt flat on the table, front up, smoothed by hand without stretching. Measure, to the nearest mm, the
       dimensions the garment generator uses (`training/garment/flat_shirt.py`, `ShirtParams`):

| Dimension (the generator's definition) | Model, youth XS ×1.0 (cm) | Model at ×0.9 – ×1.1 (cm) | Source of the model value |
| --- | --- | --- | --- |
| Body width: flat, across the chest 1 inch below the armhole | 40.6 | 36.6 – 44.7 | chart (decision 005: chest 16 in) |
| Body length: high point shoulder (HPS) to the finished hem | 52.1 | 46.9 – 57.3 | chart (body length at back 20 1/2 in) |
| Shoulder width: shoulder point to shoulder point | 36.0 | 32.4 – 39.6 | UNVERIFIED shape ratio × chart |
| Sleeve length: shoulder point to the sleeve hem along the sleeve's top fold | 16.3 | 14.6 – 17.9 | chart sleeve from centre back (13 1/2 in) minus half the shoulder width |
| Sleeve opening: flat, straight across the sleeve hem | 13.8 | 12.4 – 15.2 | UNVERIFIED shape ratio × chart |
| Armhole depth: vertical, HPS line down to the armpit | 15.5 | 13.9 – 17.0 | UNVERIFIED shape ratio × chart |
| Collar width: neck seam at one HPS to the other | 14.7 | 13.2 – 16.1 | UNVERIFIED shape ratio × chart |
| Front neck drop: HPS line to the neck seam at centre front | 6.3 | 5.7 – 7.0 | UNVERIFIED shape ratio × chart |
| Back neck drop: HPS line to the neck seam at centre back | 1.5 | 1.3 – 1.6 | UNVERIFIED shape ratio × chart |
| Flat span, sleeve tip to sleeve tip × HPS to hem | 66.8 × 52.1 | 60.1 × 46.9 – 73.4 × 57.3 | the generator's outline |

   **Stop and tell the agent** if either shirt's body width or body length lies outside the ×0.9 – ×1.1 column: the
   placement study, the Tier-1 zone and the policy cover sizes ×0.9 – ×1.1 of the youth XS only (decisions 007, 020
   and 027). This kit does not say what happens then. (Training also varies the proportions after the size scale,
   body length by ×0.95–1.05 and sleeve length by ×0.9–1.1 among others, `training/garment/garment_randomization.json`;
   the placement study's reach covered the size scale alone.)

3. [ ] Photograph each shirt flat from above with the steel rule beside it (a record of its outline and colour).

**Expected mass (prior):** the generator's two panels (front and back, sleeves included, seams, hems, collar rib and
label not modelled) have 0.4772 m² of fabric at ×1.0; at decision 026's 0.180 kg/m² (range 0.1225–0.234) that is
**85.9 g (58.5–111.7 g)**; over sizes ×0.9–1.1, 47.4–135.1 g. The real shirt carries seams and hems the model does
not, so it should weigh somewhat more than a shell of the same fabric (by how much is UNVERIFIED). The agent computes
ρ_A from the measured mass and the area of the generator's outline at the measured dimensions.

## Step 2. Cantilever bending length

**Standard.** ASTM D1388-23, *Standard Test Method for Stiffness of Fabrics*, Option A (cantilever): the bending
length is measured with the fabric bending under its own mass, and the flexural rigidity is calculated from it. Its
scope includes knitted fabrics, but it is "more suitable for testing woven fabrics than knit fabrics", and curl or
twist affects the result (ASTM product page, sections 1.1, 1.2, 5.1, 5.4; `https://store.astm.org/standards/d1388`,
fetched 2026-12-05; the standard's full text is paid and was not read). How the cantilever is run, from Kuijpers et al.
2020, section 2.2 (`https://pure.manchester.ac.uk/ws/portalfiles/portal/160056173/3DBP_Measurement_of_fabric_properties.pdf`,
fetched 2026-12-05), describing BS 3356:1990 and ASTM D1388-96 (2002): specimens on a horizontal platform are pushed
over its edge to bend under their own weight until the tip reaches a line at **41.5°** below the platform; five
specimens in each of the two fabric directions, **25 mm × 200 mm**; both faces are tested; the bending length C is
read from the overhang. Kuijpers et al. also note the method's limit with jersey, "which tend to curl up". The
bending length is half the overhang, c = l / 2 (decision 026's study, `docs/studies/cloth-material-priors.md`: section
5.1, an inextensible heavy strip makes a 41.49° chord at w l³ / B = 8; section 6 lists c = l / 2 as the fit target).

**Rig.** A stiff flat platform (a board or a hardback book) on the table with a straight, square edge; a ruler along
the platform to read the overhang from the edge; a card held upright beside the edge with a line drawn at 41.5° below
horizontal from the edge (set with the protractor), or the phone's inclinometer on a straight edge. A flat ruler laid
on the fabric pushes it forward, as a cantilever tester's slider does.

**The garment overhang (first, non-destructive).** Decision 026 keeps both shirts whole: a strip test cuts a shirt.
For each shirt:

1. [ ] Lay the shirt flat on the platform, front up, the hem parallel to the edge. Push it slowly over the edge until
       the middle of the hem touches the 41.5° line. Record the overhang l (cm).
2. [ ] Repeat with the back up; then with a side (the body's side seam) toward the edge, front up and back up.
3. [ ] Five readings of each configuration (the standard's five specimens per direction, here repeats on one garment).

What it measures: two layers (front and back) and a sewn hem or seam overhanging together, not a strip. Its equivalence
to the strip test is UNVERIFIED (decision 026), so the refit simulates this same overhang on the garment model; the
strip prior below does not apply to it.

**The strip test (optional; needs a third shirt).** Only if Connor approves buying an extra shirt of the same blank
and colour (decision 026): cut five strips 25 × 200 mm along the body and five across, away from seams and hems; test
each face up and face down as above. Jersey edges curl: Kuijpers et al. report CLO's workaround (pull the strip further
out, then roll it back until it hangs free) and that its effect on the reading is unclear.

**Expected (prior, for a strip of one layer):** bending length c = **0.64–1.93 cm, nominal 1.12 cm**, so an overhang
l = 2c of **1.27–3.86 cm (nominal 2.25 cm)** (`models/cloth/material_priors.json`, `bending_length`: derived from
decision 026's bending rigidity and areal density). No prior exists for the two-layer garment overhang. Kuijpers et al.
ask for tests under a standard atmosphere (ISO 139:2005, their section 5; for the Fabric Touch Tester they quote
20 ± 2 °C and 65 ± 2% relative humidity for at least 24 h). The bench cannot do that: record the room's temperature
and humidity if a meter is at hand.

## Step 3. Two-point hang, hang elongation and a filmed release

**Method.** No standard or paper describing a two-point hang of a garment was found (search on 2026-12-05); this
follows decision 026's fit-target definition (`docs/studies/cloth-material-priors.md`, section 6): "hold the flat-laid
shirt at two marked points a measured distance apart (e.g. both shoulder points); photograph the profile against a
grid". The hang elongation uses the same hold (decision 026: hang by both shoulders; the body length against the flat
length), after Li et al. 2015's garment hang (`https://arxiv.org/pdf/1512.06922`, fetched 2026-12-02 by decision 026;
how they held the garments is UNVERIFIED there).

1. [ ] With the shirt flat (step 1), mark the two shoulder points (where each shoulder seam meets the sleeve) with tape
       and measure the distance d between them (the model's shoulder width, 36.0 cm at ×1.0, is an UNVERIFIED ratio).
2. [ ] Clip the two marks to the rigid bar exactly d apart, the bar level, high enough that the hem hangs free.
3. [ ] With the grid background behind the shirt, photograph it from the front (phone level with the middle of the
       shirt, square to the grid) and from the side. Keep the grid and the shirt in one plane as near as possible; note
       the distance between them.
4. [ ] Measure the hanging body length, HPS to hem at the centre, and the drop of the neckline between the clips.
5. [ ] **Release (damping; recommended by decision 026, not listed by spec 11):** film at the phone's highest frame
       rate while one clip is opened, and once while the whole shirt is dropped flat from 20–30 cm onto the table.
6. [ ] Both shirts.

**Expected (prior):** no published value for the sag; the sim's value at the nominal priors has not been computed yet
(the refit simulates the same hold, the same two points and d). Hang elongation **0.77–4.03%, nominal 2.9%** of the
flat body length (Li et al. 2015's two long-sleeve T-shirts, widened by decision 026's range rule): on a 52.1 cm body, **0.40–2.10 cm, nominal 1.51 cm**.

## Step 4. Friction angles

**Method.** The inclined plane, as Li et al. 2015 measured garments on a table ("lift one side of the table until the
garment slides", angle = asin(H/L); fetched 2026-12-02 by decision 026), as Garcia-Camacho et al. 2024's protocol
measures cloth on printing paper fixed to the surface (μ = tan(asin(h/l)); `https://arxiv.org/pdf/2403.04608`, the
values from Dadgostar et al. 2026, Table I, `https://arxiv.org/pdf/2610.10801`; both fetched 2026-12-02 by decision
026), and as Mercier 1930 measured fabric on fabric (a fabric-covered block on a fabric-covered inclined plane, the
limiting angle after repeated slides; `https://nvlpubs.nist.gov/nistpubs/jres/5/jresv5n2p243_A2b.pdf`, fetched
2026-12-02 by decision 026). Each angle: H is how far the raised end has risen
when the cloth starts to slide, L the length from the hinged edge to the raised point along the board; μ = tan(asin(H/L)).

1. [ ] **Shirt on the work surface (μ_cs).** Tilt the actual work surface about one edge if it can be tilted (a
       removable top or board). If not, cover the board with the same surface material and record that; its
       equivalence is UNVERIFIED. The whole shirt lies flat on it. Raise one end slowly until the shirt slides.
2. [ ] **Shirt on printing paper.** Tape plain printer paper flat to the board; the same (comparable with
       Garcia-Camacho et al.).
3. [ ] **Shirt on shirt (μ_cc).** Tape one shirt flat on the board at its upper edge so it cannot slide; wrap a small
       flat block (a book) in a fold of the other shirt; raise until the block slides.
4. [ ] Five readings of each (a choice made here; no fetched source fixes the count for the incline), both shirts where
       it applies.

**Expected (prior):** cloth on surface μ_cs **0.237–0.884 (13.3°–41.5°), nominal 0.456 (24.5°)**, the mean of Li et
al.'s two long-sleeve T-shirts (24.3° and 24.7°); no fetched measurement exists for cotton jersey on wood, laminate, melamine, MDF or
paper (decision 026). On printing paper, Dadgostar et al. report 0.40–0.68 for wool, satin and chiffon (not cotton).
Cloth on cloth μ_cc **0.269–0.525 (15.0°–27.7°), nominal 0.404 (22.0°)**, Mercier's cotton broadcloth, a weak prior.

## Step 5. The camera's serial number and the ZED Mini captures

The arms stay switched off, out of the camera's view of the zone. E1's camera service (`real/camera/README.md`,
decision 034's addendum) reads the camera over UVC; it does not read the IMU.

1. [ ] **Serial number.** "The serial number of the camera is available on a printed label under the box" (Stereolabs
       support, `https://support.stereolabs.com/hc/en-us/articles/19540095753111-How-can-I-get-the-serial-number-of-my-camera`,
       fetched 2026-12-05). The same page names the ZED SDK's ZED Explorer tool with its `--all` launch option, which
       needs the SDK (not on the Mac, spec 2; the NVIDIA Linux laptop has it). Photograph the label into `<session>`.
2. [ ] **The factory calibration.** Connor downloads `SN<serial>.conf` from `https://calib.stereolabs.com/?SN=<serial>`
       (decision 034; `real/depth/calibration.py`) into `<session>`. The serial cannot be read over UVC, so check that
       the file's name and contents carry the label's serial (decision 034).
3. [ ] **Start the service** in its own terminal, from the repo with the project's Python. No camera pose exists
       before Calibrate, so `--pose nominal`. The device index has no default: a device that does not give the ZED
       Mini's 4416 × 1242 side-by-side frame is refused with `camera_mode`, so try the indices in turn. macOS may ask
       for the terminal's camera permission (UNVERIFIED, decision 034). It prints a pairing code and binds
       127.0.0.1:5310 only.

```sh
python -m real.camera serve --source uvc --device <index> --calibration <session>/SN<serial>.conf \
    --pose nominal --record-root <session>/captures
```

4. [ ] **The captures**, from a second terminal (the script asks for the pairing code at a hidden prompt and never
       prints it; before each scene it waits for Enter, or `skip`). `tests/test_hardware_kit.py` runs this block
       against a fake camera.

```python
from getpass import getpass

from real.camera.client import CameraClient

SCENES = ["empty-surface", "board-R0", *[f"board-R0-remount-{k:02d}" for k in range(1, 11)], "step-10mm",
          "calib-flat", "unseen-flat", "calib-folded", "unseen-folded"]

with CameraClient("ws://127.0.0.1:5310", getpass("pairing code: ")) as cam:
    input("The surface empty and nothing moving, then Enter: ")
    cam.request("set_background", frames=3)  # the empty surface: the cloth mask's reference (refused while recording)
    for name in SCENES:
        if input(f"Set up '{name}', step back, then Enter (or type skip): ").strip() == "skip":
            continue
        cam.request("record_start", trial=name)  # a trial log in <session>/captures/<name>
        for _ in range(3):
            cam.observe(["grid"])  # the log keeps every observed frame: its raw side-by-side PNG and its grid
        cam.request("record_stop")
```

   The scenes, in that order, each with the scene still and no shadow moving across it:

| Capture (`trial` name) | Scene | Used for |
| --- | --- | --- |
| `empty-surface` | the work surface as it will be in the trials, nothing on it (note whether the template sheet stays) | E1's plane residual (≤ 2 mm RMS) |
| `board-R0` | the ChArUco board at R0: its centre on the template's origin cross, page top toward the collar, taped flat ([calibration.md](calibration.md), step 2) | the rectification check (`real.depth.calibration.rectification_row_error`; decision 034 reads a row error well above 0.5 px as a wrong sign reading of the `.conf`); a first look at the camera pose against nominal |
| `board-R0-remount-01` … `-10` | the same board, untouched; before each, lift the cradle off its seats and put it back | the platform's H2: the board's corners move ≤ 1 px (p95) at HD2K between cycles (decision 032) |
| `step-10mm` (optional) | a flat rigid block about 10 mm high on the empty surface, its height measured with calipers (E1's sim used a 200 × 200 × 10 mm block, `real/depth/e1_sim.py`) | E1's step bar (measured within ±2 mm) |
| `calib-flat`, `unseen-flat` | each shirt flat at the nominal pose: centre on the origin cross, collar along the template's collar arrow | real flat-shirt masks and heights against the sim's |
| `calib-folded`, `unseen-folded` | each shirt folded by hand into the Tier-1 target (the fold plan's three folds, `training/garment/flat_shirt.py` `fold_plan`; 20.3 × 26.0 cm for the youth XS, decision 005), centred on the origin cross | real folded-shirt heights per layer count (decision 036) |

   **The work surface** (Connor, 7 Dec 2026: "I believe it's plain. The table is a smooth wood"; [decision 047](../decisions/047-connor-answers-7dec.md),
   answer 19). In decision 034's sim pre-checks, nearly plain tables are the stereo matcher's (SGBM's) weak case: 5 of
   9 meet E1's plane bar over the fold region, the worst at 12.72 mm, against 18 of 22 wood-like grain tables and 18 of
   19 speckle tables (run `20261204-095418-E-depth-eval`). How his table looks to the camera is UNVERIFIED until
   `empty-surface` is captured: E1's real empty-table captures decide. If they miss E1's bars (plane residual ≤ 2 mm
   RMS, the 10 mm step within ±2 mm), the options are spec 9's fallback, the ZED SDK on the NVIDIA Linux laptop
   streaming depth to the Mac, or a textured cover on the table whose appearance lies inside the randomization's table
   range (decision 034: speckle at contrast 0.15–0.6, or wood-like grain at 0.1–0.4). They are decided with Connor
   then. With a cover, step 4's friction angles are measured on the cover too. The depth pipeline stays frozen
   (decision 034).

5. [ ] Stop the service with Ctrl-C.

**After the session (the agent):** the row error of `board-R0`'s rectified pair; H2's corner shifts; the plane
residual and step error of `empty-surface` and `step-10mm`. A scorer for E1's real-capture bars is not written yet
(`real/depth/e1_sim.py` scores rendered scenes); it is part of the refit's work. E1's real check, H2 and the refit read
these files; none of them changes a frozen number.
