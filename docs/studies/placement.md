# Arm placement study

Spec 5.4 and Gate A's reachability check. Decision [007](../decisions/007-arm-placement.md) records the choices; this report gives the method and every number. Run `20261201-233049-A-arm-placement` (code at `e280b21`, robot-sim `0044766`); all numbers below come from it unless marked otherwise.

**Verdict: Gate A's reachability check FAILS as worded** ("every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms"). With top-down grasps the best placement for the smallest candidate shirt reaches its worst keypoint on **9.3%** of the 375 Tier-1 samples, and the hem fold with both arms on **0%** at every verified placement, with any grasp (at most 0.3% for any placement the search evaluated). The study therefore stops and asks Connor ([decision 007](../decisions/007-arm-placement.md), question at the end). `models/rig/placement.json` and the template in `hardware/template/` hold a **provisional** placement: youth XS, the arms at opposite ends of the shirt, which reaches every keypoint on at least 72% of the samples with tilted pinches and scoops.

## 1. Question

Two AM-ARM200 arms and the shirt share one flat surface, and the base positions are free (spec 2). Find base poses (x, y, yaw per arm) and a target shirt size from decision 005's candidates so that, over the whole Tier-1 distribution (shirt centre ±8 cm in x and y, yaw ±20°, size ×0.9–1.1):

- every fold keypoint (shoulders, sleeve tips, armpits, hem corners, collar front and back) is reachable by at least one arm with a top-down grasp;
- the hem fold is reachable by both arms;
- the folds' pick candidates and their place points are reachable;

and report scoop grasps, margins and the worst case. Gate A's wording is: "every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms".

## 2. Method

Code: `training/studies/placement/` (`geometry.py`, `reach_map.py`, `search.py`, `verify.py`, `study.py`; drawing and renders in `drawing.py`, `render.py`). Tests: `tests/test_placement_*.py`.

**Grasps and checks.** Everything uses decision 006's frozen DLS IK (POS_TOL 0.5 mm, ROT_TOL 5 mrad, 31 Halton restarts, planning joint limits) and its collision rules on the box colliders: arm–table ≥ 5 mm for every non-base geom, except the scoop fingertip, which may go at most 3 mm into the table; arm–arm ≥ 10 mm, bases included. The IK's `accept` predicate also rejects one-arm self-collision on the CAD meshes (`tools.joint_limit_sweep`'s voxel overlap rule, decision 003); decision 006 asked for this check before anything is reported. Grasp families:

| Family | Frame (decision 006) | TCP height |
| --- | --- | --- |
| `td_pick` | top-down | 16.5 mm: the lowest robust height (fin tip 5.5 mm up) |
| `td_place` | top-down | 30 mm: place-height prior (the held corner is released about 19 mm above the table) |
| `tilt75`, `tilt60`, `tilt45` | pinch tilted 75°, 60°, 45° below horizontal, heading ψ | fin's lowest point 5.5 mm up |
| `scoop30` | decision 006's 30° scoop | fin's lowest point 1 mm into the table (allowed) |

Grasp policies: `top_down` = `td_pick` and `td_place` (Gate A's wording); `from_above` adds the three tilted pinches for picks and places; `with_scoop` adds the scoop for picks.

**Reach maps.** One arm at the origin; targets on a polar grid in its base frame: radius 0.04–0.56 m every 1 cm, azimuth every 5°, commanded yaw every 15° (24). The radial scan solves every third radius, then the radii next to any success, so cells between two failed coarse radii are marked failed unsolved. For the search the maps are eroded by one cell (1 cm radially, 5° in azimuth), so a covered target keeps about one cell of reachable space around it.

**Targets and items.** Per Tier-1 sample (dx, dy ∈ {−8, −4, 0, 4, 8} cm, dyaw ∈ {−20, −10, 0, 10, 20}°, size ×{0.9, 1.0, 1.1}: 375 samples, the 16 corners included), 44 table points: the 10 fold keypoints, every pick candidate of `fold_plan()` and its place point, and the relay points below. An item is covered on a sample when:

- `kp:<keypoint>`: at least one arm picks it;
- `pair:<fold>:<candidate>`: one arm picks the candidate and reaches its place point;
- `hem2`: both arms at once, one per bottom corner of the side-folded strip, each picking it and laying it on the collar line, clear of each other (arm–arm checked with both arms at the pick and again at the place);
- `hem_relay`: the two-stage hem fold: per corner, an arm lifts it to the hem fold line y = 0 and an arm (possibly the other) takes it from there to the collar line;
- `hem_any`: `hem2` or `hem_relay`;
- also reported: each hem corner picked by each arm (the work item's literal "both hem corners reachable by both arms").

**Base keep-out.** A base's plan outline (the convex hull of the whole base STL seen from above) may not overlap any table point the flat shirt can cover over the Tier-1 distribution, grown by 2 cm, and the two bases' centres stay at least 23.2 cm apart.

**Search.** Per size, policy and zone: every base pose on a 3 cm × 15° grid around the shirt; coordinate descent over pairs from 24 seed poses at least 15 cm apart, on the 81 corner-and-centre samples; then a local refinement (2 cm/10°, then 1 cm/5°) on all 375 samples. Ranking: leximin over the ten keypoints, then `hem_any`, then the four core side-fold pairs (each side's hem corner and shoulder), then the total.

**Verification.** The chosen size's best placement for each policy is re-solved with exact IK on all 375 samples, 44 targets and both arms, the other arm at its park pose, in the canonical frame. Targets the map marks unreachable in a 3 × 3 cell neighbourhood are skipped, and a seeded 2% of those are solved exhaustively (every yaw of every family) to measure how often the map is wrong. Reported: coverage per item, position and orientation error, the smallest singular value of the weighted Jacobian (distance to singularity), the joint-limit margin, arm–arm and table clearance, and the reach margin (distance to the edge of the map's reachable region).

**Park pose.** The most compact collision-free pose among 4,096 Halton points (pan 0): its farthest collision-box corner is 0.110 m from the pan axis.

## 3. Results

### 3.1 One arm's reach

![Reach maps](placement/reach-maps.png)

| Family | Reach (any azimuth and yaw) | Azimuth reachable at 0.25 m |
| --- | --- | --- |
| `td_pick` | 0.12–0.34 m | 245° |
| `td_place` | 0.13–0.33 m | 245° |
| `tilt75` | 0.12–0.40 m | 260° |
| `tilt60` | 0.13–0.45 m | 280° |
| `tilt45` | 0.13–0.50 m | 295° |
| `scoop30` | 0.15–0.53 m | 310° |

Top-down grasps reach a 0.12–0.34 m ring over 245° of azimuth (the pan limits), the same ring decision 006 measured along one ray. Tilting the pinch extends the ring to 0.40 m (75°), 0.45 m (60°) and 0.50 m (45°); the scoop reaches 0.53 m.

### 3.2 Sizes and grasp policies

![Best worst-case coverage per size and policy](placement/sizes.png)

Best placement per size and policy, on the reach maps (all 375 samples):

| Size | Policy | Worst keypoint | Hem fold, both arms | Hem fold, either way | Worst core side pair | Bases: x, y (m), yaw (°) |
| --- | --- | --- | --- | --- | --- | --- |
| gildan_5000B_youth_XS | top_down | armpit_left 8.3% | 0.0% | 0.0% | 52.3% | [0.0, 0.51, 30.0]; [0.0, -0.5, 165.0] |
| gildan_5000B_youth_XS | from_above | sleeve_tip_right 58.7% | 0.0% | 0.0% | 77.6% | [-0.01, 0.51, 30.0]; [0.14, -0.5, 165.0] |
| gildan_5000B_youth_XS | with_scoop | sleeve_tip_right 71.2% | 0.0% | 0.0% | 74.4% | [0.02, 0.51, 30.0]; [-0.19, -0.5, 165.0] |
| gildan_5000B_youth_S | top_down | sleeve_tip_left 6.1% | 0.0% | 0.0% | 45.6% | [0.01, 0.51, 0.0]; [0.0, -0.53, 165.0] |
| gildan_5000B_youth_S | from_above | sleeve_tip_left 53.6% | 0.0% | 0.0% | 70.1% | [0.0, 0.51, 0.0]; [0.15, -0.53, 165.0] |
| gildan_5000B_youth_S | with_scoop | sleeve_tip_left 64.0% | 0.0% | 0.0% | 70.9% | [0.0, 0.51, 0.0]; [0.18, -0.53, 165.0] |
| gildan_5000B_youth_M | top_down | sleeve_tip_left 5.1% | 0.0% | 0.0% | 45.3% | [0.0, 0.54, 15.0]; [0.0, -0.54, -180.0] |
| gildan_5000B_youth_M | from_above | sleeve_tip_left 44.0% | 0.0% | 0.0% | 60.5% | [0.0, 0.54, 15.0]; [0.17, -0.54, -180.0] |
| gildan_5000B_youth_M | with_scoop | sleeve_tip_left 55.2% | 0.0% | 0.0% | 57.6% | [0.01, 0.54, 15.0]; [-0.22, -0.54, 165.0] |
| gildan_5000B_youth_L | top_down | sleeve_tip_left 2.4% | 0.0% | 0.0% | 38.7% | [0.0, 0.57, 15.0]; [0.0, -0.57, -180.0] |
| gildan_5000B_youth_L | from_above | sleeve_tip_left 36.0% | 0.0% | 0.0% | 89.3% | [0.0, 0.57, 15.0]; [0.0, -0.57, -180.0] |
| gildan_5000B_youth_L | with_scoop | sleeve_tip_right 44.3% | 0.0% | 0.0% | 48.0% | [0.0, 0.57, 15.0]; [-0.24, -0.56, 165.0] |
| gildan_5000B_youth_XL | top_down | sleeve_tip_left 1.3% | 0.0% | 0.0% | 32.8% | [0.0, -0.6, 165.0]; [0.0, 0.59, 15.0] |
| gildan_5000B_youth_XL | from_above | sleeve_tip_left 29.1% | 0.0% | 0.0% | 85.1% | [0.0, 0.59, 15.0]; [0.0, -0.6, 165.0] |
| gildan_5000B_youth_XL | with_scoop | sleeve_tip_left 38.1% | 0.0% | 0.0% | 91.2% | [0.0, 0.59, 15.0]; [0.0, -0.6, 165.0] |
| gildan_5000_adult_S | top_down | armpit_left 1.3% | 0.0% | 0.0% | 41.6% | [0.02, 0.6, 15.0]; [0.0, -0.6, -180.0] |
| gildan_5000_adult_S | from_above | sleeve_tip_left 42.4% | 0.0% | 0.0% | 90.1% | [0.0, 0.6, 15.0]; [0.0, -0.6, -180.0] |
| gildan_5000_adult_S | with_scoop | sleeve_tip_left 51.5% | 0.0% | 0.0% | 94.7% | [0.0, 0.6, 15.0]; [0.0, -0.61, 165.0] |
| bella_canvas_3001_adult_XS | top_down | armpit_left 4.8% | 0.0% | 0.0% | 46.1% | [0.0, 0.57, 0.0]; [0.0, -0.59, 165.0] |
| bella_canvas_3001_adult_XS | from_above | sleeve_tip_left 56.3% | 0.0% | 0.0% | 93.6% | [0.0, 0.57, 0.0]; [0.0, -0.59, 165.0] |
| bella_canvas_3001_adult_XS | with_scoop | sleeve_tip_left 66.7% | 0.0% | 0.0% | 95.7% | [0.0, 0.57, 0.0]; [0.01, -0.6, 165.0] |

Top-down, the worst keypoint is reached on at most 8% of the samples for any size. The hem fold stays at or near zero for every size and policy (`hem2` at most 0.3% on the maps, over every row the search evaluated on the frozen zone). Larger shirts do worse, so the smallest candidate, youth XS (flat 67 × 52 cm at ×1.0; 60 × 47 to 73 × 57 cm over ×0.9–1.1), ranks first under every policy.

### 3.3 The provisional placement

`choose()` falls through to rule 4 (no size passes under any policy): youth XS under `with_scoop`. In the canonical frame (decision 005's zone frame; the arms flank the shirt, so +x runs from the left base to the right base):

| | x (m) | y (m) | yaw (°) |
| --- | --- | --- | --- |
| Left base (pan axis) | -0.528 | +0.084 | +86.7 |
| Right base (pan axis) | +0.503 | +0.084 | -48.3 |
| Shirt centre (nominal) | 0 | 0 | -78.3 (collar direction from +y) |

The bases are 1.03 m apart: one stands past the hem and one past the collar, facing each other across the shirt. Both base footprints clear every shirt pose of the Tier-1 distribution by at least 2 cm.

![Coverage at the provisional placement](placement/coverage.png)

Exact IK and collision checks on all 375 samples at this placement, under each policy (fraction of samples covered; the worst-case reach margin in metres in brackets where the item is covered everywhere):

| Item | top-down | + tilted pinches | + scoop | corners covered (+ scoop) |
| --- | --- | --- | --- | --- |
| `kp:shoulder_left` | 57.1% | 96.8% | 99.2% | 14/16 |
| `kp:shoulder_right` | 65.1% | 98.4% | 99.2% | 15/16 |
| `kp:sleeve_tip_left` | 6.9% | 56.8% | 76.0% | 13/16 |
| `kp:sleeve_tip_right` | 10.7% | 60.3% | 72.0% | 10/16 |
| `kp:armpit_left` | 8.3% | 76.3% | 94.4% | 16/16 |
| `kp:armpit_right` | 11.2% | 73.9% | 86.1% | 12/16 |
| `kp:hem_left` | 84.5% | 98.4% | 98.4% | 15/16 |
| `kp:hem_right` | 13.1% | 63.7% | 74.9% | 10/16 |
| `kp:collar_front` | 60.8% | 100.0% (0.057) | 100.0% (0.086) | 16/16 |
| `kp:collar_back` | 83.7% | 100.0% (0.039) | 100.0% (0.039) | 16/16 |
| `pair:left_side:hem_left` | 49.3% | 98.4% | 98.4% | 15/16 |
| `pair:left_side:armpit_left` | 2.9% | 65.6% | 77.6% | 10/16 |
| `pair:left_side:shoulder_left` | 54.7% | 96.8% | 99.2% | 14/16 |
| `pair:left_side:sleeve_tip_left` | 0.3% | 48.5% | 61.3% | 8/16 |
| `pair:left_side:sleeve_hem_top_left` | 7.7% | 60.3% | 71.7% | 10/16 |
| `pair:left_side:sleeve_hem_bottom_left` | 0.0% | 29.3% | 41.6% | 5/16 |
| `pair:right_side:hem_right` | 13.1% | 63.7% | 74.9% | 10/16 |
| `pair:right_side:armpit_right` | 5.1% | 72.0% | 83.5% | 10/16 |
| `pair:right_side:shoulder_right` | 60.3% | 98.4% | 99.2% | 15/16 |
| `pair:right_side:sleeve_tip_right` | 0.3% | 55.2% | 66.9% | 6/16 |
| `pair:right_side:sleeve_hem_top_right` | 9.9% | 68.8% | 78.9% | 10/16 |
| `pair:right_side:sleeve_hem_bottom_right` | 0.0% | 34.1% | 45.6% | 6/16 |
| `pair:hem_up:bottom_left_corner` | 0.0% | 0.0% | 0.0% | 0/16 |
| `pair:hem_up:hem_centre` | 0.0% | 0.0% | 0.0% | 0/16 |
| `pair:hem_up:bottom_right_corner` | 0.0% | 0.0% | 0.0% | 0/16 |
| `relay:bottom_left_corner:1` | 0.0% | 43.5% | 43.5% | 8/16 |
| `relay:bottom_left_corner:2` | 0.0% | 36.8% | 54.9% | 8/16 |
| `relay:bottom_right_corner:1` | 0.0% | 9.9% | 9.9% | 2/16 |
| `relay:bottom_right_corner:2` | 0.0% | 40.8% | 59.2% | 9/16 |
| `hem_relay` | 0.0% | 0.0% | 0.0% | 0/16 |
| `hem2` | 0.0% | 0.0% | 0.0% | 0/16 |
| `hem_any` | 0.0% | 0.0% | 0.0% | 0/16 |
| `hem_fold_corners_by_each_arm` | 0.0% | 0.0% | 0.0% | 0/16 |
| `flat_hem_corners_by_each_arm` | 0.0% | 0.0% | 0.0% | 0/16 |

| Policy at this placement | Worst keypoint | Worst core pair | Position error p50 / p95 / max (mm) | Orientation error p50 / p95 / max (mrad) | σ_min p50 / worst (m/rad) | Joint margin p50 / worst (rad) | Arm–arm min (mm) | Table min (mm) | Solutions by family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_down | sleeve_tip_left 6.9% | 13.1% | 0.112 / 0.434 / 0.5 | 1.055 / 3.146 / 4.991 | 0.037 / 0.0204 | 0.203 / 0.0 | 497.5 | 5.12 | td_pick 3314, td_place 2650 |
| from_above | sleeve_tip_left 56.8% | 63.7% | 0.132 / 0.424 / 0.5 | 1.372 / 4.171 / 5.0 | 0.0275 / 0.0001 | 0.297 / 0.0 | 386.0 | 5.12 | td_pick 3314, td_place 2650, tilt45 2218, tilt60 2353, tilt75 3240 |
| with_scoop | sleeve_tip_right 72.0% | 74.9% | 0.136 / 0.426 / 0.5 | 1.379 / 4.143 / 4.997 | 0.0273 / 0.0003 | 0.309 / 0.0 | 368.6 | -1.12 | scoop30 1145, td_pick 3314, td_place 2649, tilt45 2216, tilt60 2354, tilt75 3242 |

Map accuracy: top_down: 5964 solutions, 325 targets the map marked reachable failed in IK, 26711 skipped as unreachable, of which 569 were solved exhaustively and 0 turned out reachable; from_above: 13775 solutions, 668 targets the map marked reachable failed in IK, 18557 skipped as unreachable, of which 387 were solved exhaustively and 0 turned out reachable; with_scoop: 14920 solutions, 488 targets the map marked reachable failed in IK, 17592 skipped as unreachable, of which 366 were solved exhaustively and 0 turned out reachable.

### 3.4 The best placement for each policy, verified

| Policy | Bases (left; right): x, y (m), yaw (°) | Layout | Worst keypoint | Hem fold both arms / relay | Worst core pair |
| --- | --- | --- | --- | --- | --- |
| top_down | [-0.51, 0.0, 120.0]; [0.5, -0.0, -105.0] | flanking | armpit_left 9.3% | 0.0% / 0.0% | 55.5% |
| from_above | [-0.5059, 0.065, 111.552]; [0.5151, 0.065, -113.448] | flanking | sleeve_tip_left 56.8% | 0.0% / 0.0% | 75.7% |
| with_scoop | [-0.5282, 0.0842, 86.746]; [0.5034, 0.0842, -48.254] | flanking | sleeve_tip_right 72.0% | 0.0% / 0.0% | 74.9% |

### 3.5 Orientation

The search may put the bases anywhere around the shirt, so it chooses the orientation. Every policy's best placement has the arms at opposite ends or opposite sides of the shirt. With both bases on the hem side (y ≤ −0.15 m, spec 1's default "collar away from the arms"), the best placements reach far less:

| Size | Policy | Worst keypoint (hem side only) | Worst keypoint (free) |
| --- | --- | --- | --- |
| gildan_5000B_youth_XS | top_down | 0.0% | 8.3% |
| gildan_5000B_youth_XS | from_above | 11.7% | 58.7% |
| gildan_5000B_youth_XS | with_scoop | 24.0% | 71.2% |
| gildan_5000B_youth_S | top_down | 0.0% | 6.1% |
| gildan_5000B_youth_S | from_above | 4.0% | 53.6% |
| gildan_5000B_youth_S | with_scoop | 8.5% | 64.0% |
| gildan_5000B_youth_M | top_down | 0.0% | 5.1% |
| gildan_5000B_youth_M | from_above | 2.7% | 44.0% |
| gildan_5000B_youth_M | with_scoop | 6.9% | 55.2% |
| gildan_5000B_youth_L | top_down | 0.0% | 2.4% |
| gildan_5000B_youth_L | from_above | 0.5% | 36.0% |
| gildan_5000B_youth_L | with_scoop | 2.7% | 44.3% |
| gildan_5000B_youth_XL | top_down | 0.0% | 1.3% |
| gildan_5000B_youth_XL | from_above | 0.0% | 29.1% |
| gildan_5000B_youth_XL | with_scoop | 0.0% | 38.1% |
| gildan_5000_adult_S | top_down | 0.0% | 1.3% |
| gildan_5000_adult_S | from_above | 7.5% | 42.4% |
| gildan_5000_adult_S | with_scoop | 13.9% | 51.5% |
| bella_canvas_3001_adult_XS | top_down | 0.0% | 4.8% |
| bella_canvas_3001_adult_XS | from_above | 14.9% | 56.3% |
| bella_canvas_3001_adult_XS | with_scoop | 26.7% | 66.7% |

So the study picks the flanking orientation (spec 1 allows it "if clearly better") and records it in `placement.json` (`layout: flanking`, collar yaw -78.3° from +y).

### 3.6 What would pass

Hypothetical rows, all on the reach maps; the least relaxed passing rows are also verified with exact IK:

| Row | Policy | Worst keypoint | Hem fold, both arms | Hem fold, either way | Worst core pair |
| --- | --- | --- | --- | --- | --- |
| shirt scaled x0.5 (not a real garment) | top_down | 77.6% | 0.0% | 0.3% | 84.5% |
| shirt scaled x0.5 (not a real garment) | from_above | 100.0% | 93.1% | 100.0% | 100.0% |
| shirt scaled x0.5 (not a real garment) | with_scoop | 100.0% | 96.5% | 100.0% | 100.0% |
| shirt scaled x0.6 (not a real garment) | top_down | 54.9% | 0.0% | 0.0% | 83.7% |
| shirt scaled x0.6 (not a real garment) | from_above | 100.0% | 0.0% | 96.0% | 100.0% |
| shirt scaled x0.6 (not a real garment) | with_scoop | 99.7% | 62.1% | 100.0% | 91.2% |
| shirt scaled x0.7 (not a real garment) | top_down | 40.0% | 0.0% | 0.0% | 40.5% |
| shirt scaled x0.7 (not a real garment) | from_above | 97.3% | 0.0% | 72.0% | 98.1% |
| shirt scaled x0.7 (not a real garment) | with_scoop | 99.5% | 0.0% | 86.4% | 99.5% |
| shirt scaled x0.8 (not a real garment) | top_down | 27.5% | 0.0% | 0.0% | 68.0% |
| shirt scaled x0.8 (not a real garment) | from_above | 92.3% | 0.0% | 45.6% | 96.3% |
| shirt scaled x0.8 (not a real garment) | with_scoop | 97.3% | 0.0% | 65.3% | 96.3% |
| shirt scaled x0.9 (not a real garment) | top_down | 18.4% | 0.0% | 0.0% | 59.7% |
| shirt scaled x0.9 (not a real garment) | from_above | 81.1% | 0.0% | 5.3% | 82.4% |
| shirt scaled x0.9 (not a real garment) | with_scoop | 89.3% | 0.0% | 29.9% | 96.8% |
| Tier-1 zone +-4 cm, +-10 deg (the frozen zone is +-8 cm, +-20 deg) | top_down | 6.4% | 0.0% | 0.0% | 82.4% |
| Tier-1 zone +-4 cm, +-10 deg (the frozen zone is +-8 cm, +-20 deg) | from_above | 96.8% | 0.0% | 88.3% | 93.1% |
| Tier-1 zone +-4 cm, +-10 deg (the frozen zone is +-8 cm, +-20 deg) | with_scoop | 98.9% | 0.0% | 92.5% | 93.6% |
| Tier-1 zone +-2 cm, +-5 deg (the frozen zone is +-8 cm, +-20 deg) | top_down | 1.9% | 0.0% | 0.0% | 61.3% |
| Tier-1 zone +-2 cm, +-5 deg (the frozen zone is +-8 cm, +-20 deg) | from_above | 100.0% | 100.0% | 100.0% | 99.7% |
| Tier-1 zone +-2 cm, +-5 deg (the frozen zone is +-8 cm, +-20 deg) | with_scoop | 100.0% | 100.0% | 100.0% | 99.7% |
| Tier-1 zone +-0 cm, +-0 deg (the frozen zone is +-8 cm, +-20 deg) | top_down | 0.0% | 0.0% | 0.0% | 0.0% |
| Tier-1 zone +-0 cm, +-0 deg (the frozen zone is +-8 cm, +-20 deg) | from_above | 100.0% | 100.0% | 100.0% | 100.0% |
| Tier-1 zone +-0 cm, +-0 deg (the frozen zone is +-8 cm, +-20 deg) | with_scoop | 100.0% | 100.0% | 100.0% | 100.0% |

Verified with exact IK:

| Row | Policy | Bases (left; right) | Worst keypoint | Hem fold both arms | Hem fold either way | Worst core pair |
| --- | --- | --- | --- | --- | --- | --- |
| shirt scaled x0.5 (not a real garment) | from_above | [-0.4, -0.01, 165.0]; [0.4, -0.01, -15.0] | shoulder_left 100.0% | 1.3% | 100.0% | 99.7% |
| Tier-1 zone +-2 cm, +-5 deg (the frozen zone is +-8 cm, +-20 deg) | from_above | [-0.33, -0.06, 90.0]; [0.33, -0.06, -75.0] | shoulder_left 100.0% | 100.0% | 100.0% | 99.7% |

No row passes with top-down grasps: a shirt half the size of youth XS still reaches only 78% top-down, and with the zone shrunk to one pose the search finds no top-down placement that reaches every keypoint of the ×0.9–1.1 sizes. With pinches tilted down to 45°, Gate A passes in full (every keypoint, and the hem fold with both arms at once, on all 375 samples; verified with exact IK) for youth XS in a ±2 cm / ±5° zone. In the frozen zone a shirt about ×0.5 of youth XS (33 × 26 cm flat) reaches every keypoint and the hem fold as the relay (verified), but the hem fold with both arms at once only on 1.3% of the samples once the two arms are checked against each other (93% on the maps, which check each arm alone); ×0.6 (40 × 31 cm) passes the keypoints and the relay on the maps.

### 3.7 Renders

Native MuJoCo renders (`python -m training.studies.placement.render`, `MUJOCO_GL=cgl`) of the provisional placement: both arms parked, and each arm at a verified pick of the nominal Tier-1 start.

| Parked | Picks on the nominal start (any grasp) |
| --- | --- |
| ![parked, perspective](placement/placement-park-persp.png) | ![picks, top view](placement/placement-reach-with_scoop-top.png) |
| ![parked, top view](placement/placement-park-top.png) | ![picks, perspective](placement/placement-reach-with_scoop-persp.png) |

Full-resolution renders are in `../bimanual-fold-raw/placement/20261201-233049-A-arm-placement/` (rows in `media/manifest.csv`).

## 4. Gate A reachability: verdict

| Reading | Verdict | Worst item at the best placement |
| --- | --- | --- |
| Spec wording: top-down grasps; the hem fold by both arms at once | **FAIL** | best top-down placement: worst keypoint armpits 9.3%, `hem2` 0% |
| Same, with the hem fold as either both arms at once or the two-stage relay | **FAIL** | `hem_any` 0% |
| Tilted pinches and scoops allowed (not Gate A's wording) | FAIL | worst keypoint 72.0% (sleeve tip), hem fold 0% |

The camera part of Gate A belongs to the camera study (spec 5.5).

## 5. Question for Connor

Gate A's reachability fails for every T-shirt size candidate: with top-down grasps the best placement reaches the worst fold keypoint on 9% of the Tier-1 starts (youth XS), and the hem fold (hem to collar, 47–57 cm, one corner per arm) on 0% at every verified placement with any grasp (at most 0.3% anywhere in the search), because each arm only reaches 0.12–0.34 m top-down (0.53 m with a scoop) and its base cannot stand on the shirt. On the reach maps everything passes only with (a) the Tier-1 zone cut from ±8 cm / ±20° to ±2 cm / ±5° and pinches tilted down to 45° allowed (verified with exact IK: every keypoint and the hem fold with both arms on all 375 samples), or (b) a shirt about half the smallest candidate (≈ 33 × 26 cm), with the hem fold done in two stages (verified: keypoints and the relay 100%, both arms at once 1.3%). Top-down grasps never pass. Which do you want: (1) shrink the Tier-1 zone, and to what; (2) a smaller (toddler-size) shirt; (3) accept tilted pinches, scoops and a two-stage hem fold as meeting Gate A with a lower keypoint bar; or (4) keep the spec, record Gate A's reachability as failed, and carry on with the provisional placement?

## 6. Not verified

- Everything here is kinematic: IK, joint limits and collision geometry. No dynamics, servo torque, cloth or grasp physics ran, so a "reached" target is not a successful grasp. With the current gripper a top-down pinch keeps its fingertips 5 mm above the table and cannot take a flat single layer, and the scoop rows are kinematic reach only (decision 006); Phase C's gripper replaces the TCP, the fin and every number here.
- Arm–arm checks cover each arm against the other's park pose and the two arms at the hem fold's picks and places, not the trajectories between them (the executor's job, decision 006).
- The reach maps sample yaw every 15° and azimuth every 5°; the verification solves only the yaws the map marks reachable nearby. The seeded exhaustive check found no reachable target among the skipped ones, but it covers 2% of them.
- Coverage is measured on a 375-point grid over the Tier-1 distribution (the 16 corners included), not on continuous ranges.
- The hypothetical rows (smaller shirts, smaller zones) are map results; only the least relaxed passing rows are verified with exact IK.
- The search is a local search (coordinate descent from 24 seeds, then local refinement); a better placement may exist. The hem-fold argument in decision 007 does not depend on the search.
- The mounting holes come from the base STL; whether the real base is screwed down, and with what, is UNVERIFIED. The template has not been printed, so its 1:1 scale is checked only in the PDF (tests).
- The camera keep-out is a placeholder; the camera study may move the bases.
- Nothing ran in Simulo or on hardware.

## 7. Reproduce

```sh
python -m training.studies.placement.study          # ~1 h on the M5 Pro: maps, search, verification; writes runs/<id>/, models/rig/placement.json, a registry line
python -m training.studies.placement.drawing        # hardware/template/ from placement.json
python figures/placement_reach_maps.py && python figures/placement_sizes.py && python figures/placement_coverage.py
MUJOCO_GL=cgl python -m training.studies.placement.render --out DIR [--reach runs/<id> --policy with_scoop]
```

