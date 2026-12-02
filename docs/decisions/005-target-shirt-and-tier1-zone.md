# 005 — Target shirt geometry, size candidates and the Tier-1 zone

- **Date:** 2026-12-01
- **Phase:** A (precursor of the Phase B garment generator)
- **Status:** Accepted. **2 Dec 2026:** the Tier-1 ranges in section 5 (±8 cm, ±20°) are replaced by ±2 cm and ±7.5°, decided by Connor ([decision 020](020-connor-answers-gate-a.md)); the rest of section 5 stands. The text below is as accepted on 2026-12-01.
- **Made in Connor's place:** yes. The spec fixes the task (section 1), the size range (section 6, ±10%) and the kind of shirt (section 12: "a kids' or adult S T-shirt whose flat size fits the reach study"). It leaves open the flat-shirt frame, how "left side and sleeve to the centre line" maps to fold lines, how sizes become geometry, and the zone frame. The final size is **not** chosen here: the reach study (B3, spec 5.4) picks it from the candidates below.
- **Commits / runs:** PR `training/shirt-ik`; code in `training/garment/` (`flat_shirt.py`, `tier1.py`, `size_priors.json`) and `training/seeds.py`; tests `tests/test_flat_shirt.py`, `tests/test_tier1_start.py`. No registry run (pure geometry, no RNG beyond the tests).

## Context

Spec section 1: Tier 1 starts with one T-shirt flat on the table, front up, collar away from the arms by default, with the position varying ±8 cm and the yaw ±20° around the nominal pose. The target fold has three steps: left side and sleeve to the centre line, right side and sleeve to the centre line, then hem up to the collar. "The result is a rectangle about one third of the flat width and half the flat length." Success is IoU ≥ 0.70 against that target rectangle in the shirt's starting frame, and the folded footprint must cover ≤ 40% of the flat footprint. Spec 5.4 needs fold keypoints over the Tier-1 zone for the reach study. Spec 6 needs a garment generator that labels keypoints and randomizes size by ±10%.

## Options and decisions

### 1. Shirt frame

1. **Origin at the collar centre.** The collar is a natural visual anchor, but the target rectangle would sit at an odd offset, and the neck point moves with collar depth.
2. **Origin at the body centre (chosen).** The origin is on the centre line, halfway between the high-point-shoulder (HPS) line and the hem. +y points toward the collar, and +x is the viewer's right when the viewer stands at the hem, with z up. The hem fold line is then y = 0, and the target rectangle is exactly [−W/4, W/4] × [0, L/2].

"Left" and "right" in keypoint and fold names mean the **viewer's** sides as seen from the hem: left is −x, right is +x. With the default orientation, collar away from the arms, that is the arms' own view. It is the opposite of the wearer's left and right, because the front faces up.

### 2. Fold lines and the target rectangle

1. **Thirds.** Fold lines at x = ±W/6, giving a target width of W/3. This is "one third" of the body width, but each side edge then lands W/6 past the centre line, not on it.
2. **Side to the centre line (chosen).** Fold lines at x = ±W/4, so each side seam lands on the centre line (x′ = −W/2 − x mirrors −W/2 onto 0). The hem fold is at y = 0, so the hem lands on the HPS line. The target is W/2 × L/2. Its width is 0.297 to 0.324 of the flat sleeve-tip span for every candidate below. That matches the spec's "about one third of the flat width" when "flat width" means the width of the flat-laid shirt, sleeve tip to sleeve tip. It matches "half the flat length" exactly. Area / flat footprint is 0.218 to 0.232, inside the ≤ 40% success bar.

Sleeves are longer than the band they fold onto, so a mirrored sleeve tip can overhang the far fold line. Each side fold's `place_in_target` folds such points back into the band, which is where a folded-back sleeve lies. `fold_map` applies the three folds (with that fold-back) to any flat-state point. The tests check that every point of the flat footprint ends up inside the target rectangle.

Per fold, `fold_plan()` gives the pick candidates (keypoint positions before the fold) and their place points (mirror images across the fold line):
- **Side folds:** hem corner, armpit, shoulder, sleeve tip, and both sleeve-hem corners of that side. Each hem corner's place point is on the centre line.
- **Hem fold:** the two bottom corners of the side-folded strip, (±W/4, −L/2), and the hem centre. They go to (±W/4, L/2) and (0, L/2).

The success metric's owner (Phase B/D) freezes the metric. This record gives the target geometry that metric uses.

### 3. Outline construction

- The body is a straight tube of width W (the blanks below are "seamless body" or side-seamed straight). The HPS points are at (±NW/2, L/2), the shoulder points at (±S/2, L/2 − shoulder_drop), and the armpits at (±W/2, L/2 − armhole_depth).
- **Sleeve.** The top fold leaves the shoulder point at angle α below horizontal for the sleeve length SL. The hem is perpendicular to it, SO wide. By default α makes the underarm edge parallel to the top fold, a constant-width sleeve: α = atan2(δ, h) + acos(SO / hypot(h, δ)), with δ = (S − W)/2 and h = armhole_depth − shoulder_drop. This uses only the listed parameters. `sleeve_angle` can override α, for example for randomization.
- **Neck.** The neckline is half-ellipses. The front panel dips by the front drop. The footprint (the top view, back panel visible through the neck opening) dips only by the back drop.
- **Keypoints.** Per side: `hps`, `shoulder`, `sleeve_tip` (midpoint of the sleeve hem), `sleeve_hem_top`, `sleeve_hem_bottom`, `armpit`, `hem` (hem corner). On the centre line: `collar_front`, `collar_back`, `hem_centre`. The spec's fold keypoints (`FOLD_KEYPOINTS`) are the shoulders, sleeve tips, armpits, hem corners and collar.

### 4. Size priors

**Options.** (a) One brand's chart; (b) several blank-tee makers' adult XS/S and youth charts (chosen); (c) a body-measurement standard. Body measurements are not garment measurements, so (c) was rejected.

**Chart data** (fetched 2026-12-01; exact rows in `training/garment/size_priors.json`, in inches as printed):

| Candidate | Source table row | Body length at back (HPS to hem) | Chest (flat, 1 in below armhole) | Sleeve from centre back |
| --- | --- | --- | --- | --- |
| `gildan_5000B_youth_XS` | [Gildan 5000B](https://www.blankstyle.com/files/specs/279/SpecSheetMeasurements_5000B.pdf) XS (youth 2–4) | 20 1/2 | 16 | 13 1/2 |
| `gildan_5000B_youth_S` | 5000B S (youth 6–8) | 22 | 17 | 14 1/2 |
| `gildan_5000B_youth_M` | 5000B M (youth 10–12) | 23 1/2 | 18 | 15 1/2 |
| `gildan_5000B_youth_L` | 5000B L (youth 14–16) | 25 | 19 | 16 1/2 |
| `gildan_5000B_youth_XL` | 5000B XL (youth 18–20) | 26 1/2 | 20 | 17 1/2 |
| `gildan_5000_adult_S` | [Gildan 5000](https://www.blankstyle.com/files/specs/20774/SpecSheetMeasurements_5000.pdf) S (smallest adult size) | 28 | 18 | 15 5/8 |
| `bella_canvas_3001_adult_XS` | [Bella+Canvas BC3001](https://www.blankstyle.com/files/specs/492/SpecSheetMeasurements_BC3001.pdf) XS | 27 | 16 1/2 | not published |
| `bella_canvas_3001_adult_S` | BC3001 S | 28 | 18 | not published |

The Gildan definitions, from the sheets: body length is measured "from high point shoulder to finished hem at back"; chest is "across the chest one inch below armhole when laid flat"; sleeve length is measured "from Center Back neck to shoulder point to sleeve hem".

**Shape proportions** that no fetched blank-tee sheet publishes (shoulder width, sleeve opening, armhole, neck width and drops) come from the size-S column of a tech-pack template's example chart ([Collective Studio](https://collectivestudioltd.com/resources/t-shirt-tech-pack-template), in cm: chest 48.5, length 70, shoulder 43, armhole straight 21, sleeve opening 16.5, neck width 17.5, front drop 8.5, back drop 2). **That page states that its example numbers are invented to show the level of detail.** They are used only as ratios, labelled UNVERIFIED in every candidate's `provenance`:
- widths scale with chest: S = 0.887 W, SO = 0.340 W, NW = 0.361 W;
- verticals scale with length: armhole straight = 0.30 L, front drop = 0.121 L, back drop = 0.029 L;
- armhole_depth (vertical) = sqrt(armhole_straight² − ((S − W)/2)²);
- sleeve_length = sleeve-from-centre-back − S/2;
- shoulder_drop = 0 (UNVERIFIED);
- BC3001 has no sleeve row. Its sleeve-from-centre-back is taken from the Gildan 5000 S ratio to chest (UNVERIFIED).

**Randomization:** a uniform size scale in [0.9, 1.1] multiplies every length (spec 6: "Randomize size ±10% around the target shirt size"). Proportion and material randomization belong to the Phase B garment generator and are not set here.

### 5. Tier-1 start distribution and zone frame

**Zone frame.** A table-plane frame whose origin is the nominal shirt centre, with +y pointing away from the arms, +x to the right as seen from the arms, and z up. The placement study positions this frame relative to the arm bases.

**Start.** The shirt frame is at the nominal pose (yaw 0, collar away from the arms; `nominal_yaw = π` puts the collar toward them). It is displaced by dx, dy ~ U(−8, 8) cm each and rotated by dyaw ~ U(−20°, 20°) about its own origin, with size scale s ~ U(0.9, 1.1). The draws come in a fixed order (s, dx, dy, dyaw) from `numpy.random.Generator(PCG64(seed))`.

**Position: a square, not a disc.** Spec 1 says "±8 cm position". Two readings:
- **Square (chosen):** dx and dy independent, each U(−8, 8) cm. This is "±8 cm" per table axis read literally, and it is what `tier1.py` samples. The corners are 8√2 = 11.3 cm from the nominal centre.
- **Disc:** (dx, dy) uniform in a disc of radius 8 cm, so no start is more than 8 cm out. It is the stricter reading of "±8 cm position" as a distance, and it covers 79% (π/4) of the square's area.

The square is the superset: a policy trained and gated on it also covers the disc, and the zone hull below already includes the corners. Randomization ranges freeze once set (RULES), so this choice freezes with them. It would reverse only if Connor reads spec 1's ±8 cm as a radius before any Phase B training run uses the sampler.

The seed goes through `training_seed()`. It rejects every seed outside the training range `[0, 2e9)` by range, which covers derived seeds such as `base + i`. It also rejects bools, floats (even integral ones) and strings, and returns a Python `int` (decision 001).

**Zone.** `tier1_zone()` gives the convex hull of the footprint over the corner positions × a 41-step yaw grid at the largest size, plus per-keypoint hulls over both size extremes. The tests check that 300 sampled starts lie inside it.

Not modelled here: wrinkles, and "at most one sleeve or corner tucked under". Those are cloth states for the Phase B generator.

## Evidence

Generated by `training.garment` (W chest width, L body length, S shoulder, SL sleeve, SO sleeve opening, AD armhole depth, NW neck width, ND front drop; all cm). The zone columns are the bounds of the Tier-1 footprint hull at s = 1.1 in the zone frame:

| Candidate | W | L | S | SL | SO | AD | NW | ND | sleeve α | flat span W × L | target W × L | target / span width | target / footprint area | Tier-1 zone x | Tier-1 zone y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| youth XS | 40.6 | 52.1 | 36.0 | 16.3 | 13.8 | 15.5 | 14.7 | 6.3 | 19.3° | 66.8 × 52.1 | 20.3 × 26.0 | 0.304 | 0.219 | −50.3 to 50.3 | −42.6 to 41.9 |
| youth S | 43.2 | 55.9 | 38.3 | 17.7 | 14.7 | 16.6 | 15.6 | 6.8 | 20.4° | 71.4 × 55.9 | 21.6 × 27.9 | 0.302 | 0.219 | −53.1 to 53.1 | −45.0 to 44.1 |
| youth M | 45.7 | 59.7 | 40.5 | 19.1 | 15.6 | 17.7 | 16.5 | 7.2 | 21.4° | 76.1 × 59.7 | 22.9 × 29.8 | 0.300 | 0.219 | −55.9 to 55.9 | −47.5 to 46.5 |
| youth L | 48.3 | 63.5 | 42.8 | 20.5 | 16.4 | 18.9 | 17.4 | 7.7 | 22.2° | 80.8 × 63.5 | 24.1 × 31.8 | 0.299 | 0.219 | −58.8 to 58.8 | −49.9 to 48.9 |
| youth XL | 50.8 | 67.3 | 45.0 | 21.9 | 17.3 | 20.0 | 18.3 | 8.2 | 22.9° | 85.4 × 67.3 | 25.4 × 33.7 | 0.297 | 0.218 | −61.6 to 61.6 | −52.3 to 51.3 |
| adult S (Gildan 5000) | 45.7 | 71.1 | 40.5 | 19.4 | 15.6 | 21.2 | 16.5 | 8.6 | 36.2° | 71.9 × 71.1 | 22.9 × 35.6 | 0.318 | 0.229 | −54.2 to 54.2 | −53.4 to 52.4 |
| adult XS (BC3001) | 41.9 | 68.6 | 37.2 | 17.8 | 14.3 | 20.4 | 15.1 | 8.3 | 39.5° | 64.6 × 68.6 | 21.0 × 34.3 | 0.324 | 0.232 | −50.0 to 50.0 | −51.3 to 50.4 |
| adult S (BC3001) | 45.7 | 71.1 | 40.5 | 19.4 | 15.6 | 21.2 | 16.5 | 8.6 | 36.2° | 71.9 × 71.1 | 22.9 × 35.6 | 0.318 | 0.229 | −54.2 to 54.2 | −53.4 to 52.4 |

(BC3001 S equals Gildan 5000 S here because the chest and length rows match and its sleeve comes from the Gildan S ratio.)

**For the reach study.** Every candidate's Tier-1 zone is about 1.0–1.2 m wide and 0.85–1.06 m deep. Decision 006's reach profile (run `20261201-211006-A-ik-reach-profile`, which supersedes `20261201-202217-A-ik-reach-profile`) finds top-down grasps only 0.12–0.34 m from one arm's base axis at the lowest robust TCP height, 16.5 mm (0.13–0.33 m at 3 cm). A 30° scoop with the fin touching the table reaches 0.30–0.53 m, but with the current gripper's colliders that is kinematic reach, not a grasp (decision 006). Placement (B3) must cover the fold keypoints, not the whole footprint, with that in mind. B3 should treat Gate A's "every Tier-1 keypoint reachable by at least one arm with a top-down grasp" as at risk, and stop and ask if no placement meets it.

## What would reverse it

- **Fold lines.** Connor, or the Phase D success metric, reads "one third of the flat width" as one third of the body width. Then the fold lines move to ±W/6 (`fold_lines`, `target_rect`) and the tests' 0.28–0.36 span-ratio check changes to a body-width check.
- **Shape priors.** Connor's measured shirts (hardware phase) replace every chart and shape prior. A real blank-tee sheet that publishes shoulder width, sleeve opening, armhole and neck values would replace the tech-pack ratios before then.
- **Sleeve layout.** Flattened real shirts show sleeve angles far from the constant-width construction. α then becomes a measured or randomized parameter.
- **Orientation.** The placement study picks collar toward the arms (`nominal_yaw = π`).
