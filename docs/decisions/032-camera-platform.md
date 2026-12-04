# 032 — Camera platform: braced 2020 tower, 2040 boom, printed joints, magnet-preloaded three-groove mount

- **Date:** 2026-12-04
- **Phase:** C
- **Status:** Accepted (made in Connor's place) as the design. Nothing is printed or bought: the BOM (`hardware/camera-platform/bom.csv`) goes to Connor for approval, as spec 7 says.
- **Made in Connor's place:** yes. This record makes these choices: the stand's shape and members, the printed joints and the slot keys, the kinematic coupling and its size, the magnet preload, the cable route, the disturbances used to judge sway (1 m/s² of table acceleration, 1 N at the camera), the joint-stiffness ranges (rotation and translation) and the saddle models, the tap test's 11 Hz bar and what follows a miss, clamping over a weighted base, the vendor (BC Robotics) and PETG.
- **Commits / runs:** PR #24 (branch `design/camera-platform`); commit `6fa3ca8` (sources, tests), `1e45159` (records). Run `20261204-123936-C-camera-platform` (tag `run/20261204-123936-C-camera-platform`), superseded in review by run `RUNID_NEW` (tag `run/RUNID_NEW`): every check below. The review found the joints modelled stiff in translation without a label (the sway range covered rotation only), a cable box with a negative half-size in `stand_boxes.json`, and a boom the assembly notes left uncut.

## Context

Spec 7: "a fixed stand at the pose Phase A chose, designed in build123d from printed parts and off-the-shelf hardware, with no actuators. It must not sway when the arms move, must keep clear of both arms' paths, and must re-mount the camera repeatably so its calibration survives. Its BOM, with fetched prices, goes to Connor for approval."

Decision 008 fixed the pose: the ZED Mini's optical centres at (−0.005, 0, 0.94) m in the zone frame, looking straight down, HD2K. It reserved a volume for the platform (`models/rig/camera.json`, `platform_keepout`): the camera and its clamp, a boom along the shirt's axis at z 1.036–1.096 m, a post at (0, 0.6) and a footprint column x ±0.15 m, y 0.55–0.85 m. Every reserved box lies above the arms' guaranteed height bound (0.697 m) or beyond their radius bound (0.606 m from each pan axis), with 30 mm of margin; for the stock jaws.

## Options

**Stand.** All share the 2040 boom and the camera end; screened on the same frame model (`structure.screening()`, rigid joints, feet fully fixed for the simpler shapes, which is their best case):

| shape | first mode | image shift, 1 N at the camera (x) | image shift, 1 m/s² (x) | metal |
| --- | --- | --- | --- | --- |
| 1. one 2020 post at the placeholder's post (the placeholder's own shape) | 1.5 Hz | 63.9 px | 35.8 px | 1.0 kg |
| 1b. one 4040 post there (decision 008 reserved a 60 mm post section; item's Profile 8 40×40 light, I 9 cm⁴, It 1.36 cm⁴, fetched 2026-12-04) | 6.5 Hz | 4.31 px | 2.04 px | 2.4 kg |
| 2. portal: two 2020 posts and a top rail | 3.2 Hz | 16.3 px | 9.0 px | 1.6 kg |
| 3. **braced box tower in the footprint column (chosen)** | **20.9 Hz** | **1.36 px** | **0.35 px** | 5.5 kg |

With the same rotational joint springs (the 4040 post's foot joint; every joint of the tower; translation stiff), the gap widens: at 1000 Nm/rad the post falls to 3.5 Hz (5.03 px per 1 N) and the tower to 18.2 Hz (1.70 px); at 100 Nm/rad, 1.2 Hz (13.2 px) against 14.1 Hz (4.13 px). A single post's foot carries the whole overturning moment; the tower's diagonals carry it axially. The tower's own soft-joint range (below, under Evidence) reaches 5.2 Hz, but only with every joint soft in translation as well, a case the single post would meet at its foot too.

A variant of 3 with the boom joined into the top frame rather than resting on saddles came out about the same in a scratch screening once the diagonals reach 0.97 m (not registered); the saddles let the boom be placed and squared after the tower is built. Not evaluated: a bought photo stand or monitor arm (no fetched stiffness or price; its base would have to fit the 300 × 300 mm footprint column), and a wall or ceiling mount (outside the reserved volume, and the room is UNVERIFIED).

**Joints.** Printed flat PETG gussets on the walls' outer faces, M3 screws into printed sliding slot keys with captive M3 nuts (chosen: printable, M3 as this work item asks, every joint the same); bought cast corner brackets and T-nuts (not priced; the BOM would grow, the stiffness is equally unknown).

**Camera mount.**
1. *Screwed cradle.* With 3.4 mm clearance holes for M3, each screw can sit 0.2 mm off; over a 56 mm screw spacing that is up to 7 mrad of yaw, about 9 px at the image corners at HD2K (design arithmetic): a re-mount would need a recalibration.
2. *Three-groove coupling with printed vee faces.* Plastic seats; Slocum's review expects tens of µm for compliant vees: 3–8 px at 10–50 µm here.
3. **Three-groove coupling, steel balls on steel balls, magnet preload (chosen).** Each vee is two 1/4 in steel balls glued into the printed plate, so every contact is steel on steel, as in the magnet-preloaded headplate of Kim, Slocum and Scott (2022).

**Base.** Clamped to the table (chosen) or weighted.

## Evidence

All from run `20261204-123936-C-camera-platform` (`hardware/camera-platform/results/checks.json`) unless a source is named.

- **Sections and materials (fetched 2026-12-04):** item profile 5 20×20 (A 1.8 cm², I 0.72 cm⁴, It 0.07 cm⁴, 0.48 kg/m) and 40×20 (I 5.14 / 1.41 cm⁴, It 0.62 cm⁴, 0.89 kg/m); Hydro EN AW-6063 datasheet (E 69 GPa, G 26 GPa); Prusament PETG datasheet (1.27 g/cm³; printed modulus 1.4–1.5 GPa); ZED Mini datasheet Rev1.4 (62.9 g; two M2 holes on the top face, 56 mm apart, at most 2.3 mm of thread). The bought (BC Robotics) profiles' sections and alloy are not published: item's and 6063's stand in (UNVERIFIED). URLs and checksums in `params.py`.
- **Clearance.** Guaranteed envelope: all 50 boxes of the stand, camera and cable clear both arms by the 30 mm margin plus ≥ 29.1 mm, at any joint angles. Fold motions (decision 006's distance code, `motions.py`, every verified `from_above` motion of run `20261202-112528-A-arm-placement`): 5,313 motions, 4,281,085 sampled configurations: none within 30 mm of the stand; the closest at least 118.8 mm (exact below 50 mm, a lower bound above). The 384 failing motions fail arm against arm (375, the two-arm hem fold as a straight joint-space path) and at the table (9), as in decision 008, none at the platform. Those 375 straight paths are not Gate A's planned two-arm hem fold (run `20261202-204552-A-two-arm-motion`), which the sampled check does not include; the guaranteed envelope covers that fold, as it covers every motion.
- **Placeholder fit.** 48 of 50 boxes inside decision 008's keep-out; the USB plug allowances leave the camera box by up to 30.4 mm in x, 245 mm above the arms' height bound. `models/rig/` unchanged.
- **Sway.** The joints' stiffness has no source, in rotation or in translation. Every diagonal end is cut to clear its hosts, so the bracing load passes through 4 mm PETG gussets on two M3 screws per member; a plate-strip estimate of that path (design arithmetic, not a measurement: k = E t w / L, PETG 1.5 GPa, 20 mm wide, 67–136 mm between screw pairs) gives 0.9–1.8 × 10⁶ N/m, which the screws' bearing and the printed keys only soften. The model therefore runs a grid (PRIOR ranges): translation 10⁹ (stiff, the ASSUMPTION of the rotational sweep), 10⁷, 3 × 10⁶, 10⁶, 3 × 10⁵ N/m × rotation rigid, 1000, 100 Nm/rad × two saddle models (a 30 mm aluminium link, the baseline ASSUMPTION; the printed flanges each bending alone, a soft bound): 32 models. First mode 20.9 Hz with rigid joints; 18.2 / 14.1 Hz at 1000 / 100 Nm/rad with stiff translation; 7.7 Hz at 10⁶ N/m and 100 Nm/rad; 5.2 Hz at the softest corner. The mode moves the camera sideways and twists the boom. Image shift at HD2K over the grid: 0.35–3.47 px per 1 m/s² of table acceleration along x, 1.36–9.80 px per 1 N at the camera along x (5.8 N/mm with rigid joints); with rigid joints along y and z 10–20 times less. Every model with a first mode ≥ 11 Hz keeps 1 m/s² under 1 px (worst 0.87 px); the 12 models over 1 px all lie at or below 10.3 Hz. Gravity sag 0.17 mm (static, calibrated out). PRIOR damping 1–5 %: 1 % residual after 1.3–6.7 s at 11 Hz.
- **Boom statics.** The camera end overhangs the front rail: the front rail carries 22.5 N and the back saddles hold the boom down with 11.9 N of tension through printed flanges, where PETG creep could pitch the camera after calibration (H7). A 1.2 kg weight on the boom's back end would bring that tension to zero.
- **Tipping.** 6.27 kg; unclamped static safety factor 2.33 about the front base edge; 2.47 kg of ballast on the back rail for a 10 N push toward the shirt at the boom.
- **Coupling.** Rank 6 (exactly constrained), condition 66. Hertz contact (E 200 GPa, ν 0.29: Kim, Slocum and Scott 2022, table 2) at 3 N per ball: 6.2 N/µm per contact. Image shift p95 per contact seating error: 0.16 px at 1 µm, 0.58 px at 3.74 µm, 1.56 px at 10 µm, 7.79 px at 50 µm. Kim, Slocum and Scott measured 3.06 / 3.74 µm RMS (horizontal / vertical) on their steel-ball headplate ([doi:10.1016/j.jneumeth.2022.109549](https://doi.org/10.1016/j.jneumeth.2022.109549)); Slocum's review: sub-micron steel on steel at first, about 10 µm after several hundred cycles, tens of µm for compliant vees ([MIT Open Access](http://hdl.handle.net/1721.1/69013)). This coupling's repeatability is UNVERIFIED (balls seated in printed sockets) until the re-mount check H2.
- **Printable.** Every part passes the 45° overhang check outside its declared bridges (widest 11.6 mm); the largest needs a 198.3 mm square bed (printer UNVERIFIED).
- **Cost.** CAD 275.50 at BC Robotics prices fetched 2026-12-04 (before tax and shipping); the steel balls, clamps and glue are unpriced (UNVERIFIED); about 700 g of PETG.

## Decision

Build the braced 2020 tower with a 2040 boom on printed saddles, printed gusset joints with slot keys, and a magnet-preloaded three-groove coupling of steel balls on steel balls; clamp the base to the table. On the screening model (rigid joints, the simpler shapes at their best case) the tower is the only shape that keeps a 1 N knock under 2 px (1.36 px) and a 1 m/s² table shake under 1 px (0.35 px), and it stays ahead of a single 4040 post at equal joint stiffness. Its real sway depends on its printed joints: over the modelled range a 1 N knock moves the image 1.36–9.80 px and 1 m/s² moves it 0.35–3.47 px, so the tap test H1 decides, with a bar of 11 Hz above which every modelled stand keeps 1 m/s² under 1 px. The tower stays inside the volume decision 008 reserved, so no arm can reach it at any joint angles. The coupling is the only re-mount whose cited repeatability (3–10 µm) maps to under 2 px; a screwed cradle would need a recalibration after every re-mount.

## What would reverse it

- H1: a first mode under 11 Hz (the joints softer in rotation, translation or both than the models that keep 1 m/s² under 1 px): re-tighten and re-test; then H3 decides. If H3 also fails, stiffen the bracing path at the diagonals' ends (a third M3 per member end, 6 mm gussets, or bought aluminium plates) before anything else.
- H2: re-mount shifts over 1 px (p95): steel vees (bought kinematic mount), a larger ball triangle, or recalibrate after each re-mount.
- H3: image shift over 1 px while the arms run: stiffen the joints as under H1, then a heavier or wall-mounted stand.
- H7: drift over 1 px within a week (PETG creep at the back saddles): a 1.2 kg weight on the boom's back end or metal brackets there, and recalibrate.
- Phase C's new jaws: the envelope check and the fold-motion check re-run; a violation moves the stand (decision 008's footprint is sized for the stock jaws with 3.8 / 4.3 mm to spare).
- The table edge out of the clamps' reach: the weighted base (≥ 2.5 kg on the back rail).
- Connor prefers another vendor, material or mount (a wall or ceiling mount, if the room allows).
