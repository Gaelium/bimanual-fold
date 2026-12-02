# Arm placement study

Spec 5.4 and Gate A's reachability check. Decision [007](../decisions/007-arm-placement.md) records the choices; this report gives the method and every number.

**Final (2 Dec 2026, section 4): Gate A's reachability check PASSES** on the Tier-1 zone Connor chose, ±2 cm / ±7.5° ([decision 020](../decisions/020-connor-answers-gate-a.md)), read as decision 020 reads it. With grasps from above (top-down or pinches tilted down to 45°), every fold keypoint and the hem fold with both arms at once are reached on all 375 samples, by exact IK at the published poses (run `20261202-112528-A-arm-placement`). The arms stand 0.72 m apart, one on each side of the shirt. `models/rig/placement.json` and `hardware/template/` hold that placement, with no PROVISIONAL banner. The side folds' core pick-and-place pairs exist together on 82.4% of the starts, a risk for the expert and S1 (section 4.4).

Sections 1–3, 5 and 6 are the history on spec 1's ±8 cm / ±20° zone: run `20261201-233049-A-arm-placement` (code at `e280b21`, robot-sim `0044766`); their numbers come from it unless marked otherwise. Sections 5–8 were numbered 4–7 before section 4 was added.

**Verdict on spec 1's zone (history): Gate A's reachability check FAILS as worded** ("every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms"). With top-down grasps the best placement for the smallest candidate shirt reaches its worst keypoint on **9.3%** of the 375 Tier-1 samples, and the hem fold with both arms on **0%** at every verified placement, with any grasp (at most 0.3% for any placement the search evaluated; top-down no pair of legal bases reaches it at all, section 3.9). The study therefore stopped and asked Connor ([decision 007](../decisions/007-arm-placement.md), question at the end). Until section 4's run, `models/rig/placement.json` and the template in `hardware/template/` held a **provisional** placement: youth XS, the arms at opposite ends of the shirt, which reaches every keypoint on at least 72% of the samples with tilted pinches and scoops, and the hem fold on none of them under either reading (both arms at once or the two-stage relay).

## 1. Question

Two AM-ARM200 arms and the shirt share one flat surface, and the base positions are free (spec 2). Find base poses (x, y, yaw per arm) and a target shirt size from decision 005's candidates so that, over the whole Tier-1 distribution (shirt centre ±8 cm in x and y, yaw ±20°, size ×0.9–1.1):

- every fold keypoint (shoulders, sleeve tips, armpits, hem corners, collar front and back) is reachable by at least one arm with a top-down grasp;
- the hem fold is reachable by both arms;
- the folds' pick candidates and their place points are reachable;

and report scoop grasps, margins and the worst case. (Section 4 asks the same on decision 020's zone, ±2 cm / ±7.5°.) Gate A's wording is: "every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms".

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

**Base keep-out.** A base's plan outline (the convex hull of the whole base STL seen from above) may not overlap any table point the flat shirt can cover over the Tier-1 distribution, grown by 2 cm, and the two bases' pan axes stay at least 19.2 cm apart: twice the plan hull's farthest point from the pan axis (86.0 mm), plus 2 cm (`search.min_base_distance`; `min_base_centre_distance_m` = 0.1919 in `placement.json`).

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

Top-down, the worst keypoint is reached on at most 8% of the samples for any size. The hem fold stays at or near zero for every size and policy (`hem2` at most 0.3% on the maps, over every row the search evaluated on the frozen zone; section 3.9 bounds it for any placement). Larger shirts do worse, so the smallest candidate, youth XS (flat 67 × 52 cm at ×1.0; 60 × 47 to 73 × 57 cm over ×0.9–1.1), ranks first under every policy.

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

So the study picks the flanking orientation (spec 1: the shirt lies flattened "in the orientation the placement study picks (default: collar away from the arms)") and records it in `placement.json` (`layout: flanking`, collar yaw -78.3° from +y).

**Correction (2 Dec 2026, review of PR #11).** The search's local refinement (`search.refine`) did not keep the hem-side rule; only the candidate poses were filtered. In 11 of the 21 rows above, the refinement moved a base above y = −0.15 m:
- all three youth XS rows (left base at y = −0.14 m);
- youth S and youth XL under `top_down` (y = −0.14 m);
- every adult S and Bella+Canvas XS row (y = −0.07 to −0.11 m).

Those 11 rows are not a default-orientation result. The other 10 kept both bases at y ≤ −0.15 m. The orientation choice does not rest on this table. Section 4.6 has the comparison re-run on decision 020's zone, with the refinement now keeping the rule (run `20261202-112528-A-arm-placement`). This run's comparison on spec 1's zone was not re-run; it reproduces from its tag.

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

*Correction (2 Dec 2026, found while rendering section 4): these renders do not show what their captions say. `render.py` looked the joints up as `left_shoulder_pan` and so on, but the composed render scene names them `/left_shoulder_pan`. Each failed lookup returned −1, and `qpos[jnt_qposadr[-1]]` set the scene's last joint (the right gripper) instead. So both arms stand at q = 0, neither parked nor at their picks. The images are kept as made. `render.py` now raises on a missing joint, and a test checks the rendered gripper against the analysis rig's forward kinematics (`tests/test_placement_render.py`). Section 4's renders come from the fixed code. No number in this report came from a render.*

### 3.8 Gate A frontier

Option (1) of the question in section 6 asks Connor whether to shrink the Tier-1 zone, and to which zone ("Which zone, if any?"). This section measures the zones that pass for the chosen candidate, youth XS at ×0.9–1.1. Run `20261202-015648-A-placement-frontier` (code at `aa9e2dc`, robot-sim `0044766`, clean trees, 932 s wall; `python -m training.studies.placement.frontier`, module `frontier.py`).

**Method.**

- **What stays the study's.** The reach maps of run `20261201-233049-A-arm-placement` (config hash checked), its search (`study._search_one`: coordinate descent on the zone's 81 corner-and-centre samples, then refinement on all 375), its objective (grouped leximin on the eroded maps) and its pass rule (`choose()` rule 1). A zone **passes** when the best placement the search finds covers every fold keypoint and `hem2` (the hem fold with both arms at once) on all 375 samples of that zone, on the eroded maps. The relay reading (`hem_any` in place of `hem2`) is reported too.
- **Zones.** Position ±d in x and y, yaw ±θ, for d ∈ {2, 3, 4, 6} cm and θ ∈ {5, 7.5, 10, 15}°. Each zone has its own 375-sample grid: positions 0, ±d/2, ±d; yaws 0, ±θ/2, ±θ; sizes ×0.9, 1.0, 1.1. Each also has its own base keep-out.
- **Policies.** The study's three, plus `from_above_60`: top-down and the 75° and 60° pinches, with no 45° pinch and no scoop (`search.EXTRA_POLICIES`; the study's own config is unchanged). Least tilted first: `top_down` ⊂ `from_above_60` ⊂ `from_above` ⊂ `with_scoop`.
- **Pruning by monotonicity.** Zones are resolved largest first. A zone inside a passing zone, under the same or a less tilted policy, is not searched. Instead, the passing zone's placement is re-evaluated on the smaller zone's own samples and keep-out, and the zone passes if it passes there. Failed zones are re-checked the same way after each level. Placements of more tilted policies are also re-evaluated on less tilted ones (cross-checks).
- **Cells taken from section 3.6.** The two zones section 3.6 already searched (±2 cm / ±5° and ±4 cm / ±10°) come from the study's `result.json` for its three policies.
- **What pruning saved.** Nothing: 58 searches, 6 cells from 3.6, 14 re-evaluations, 0 cells inherited. The only passing zones lie at the small corner of the grid, and the one zone inside them (±2 cm / ±5°) was already in 3.6.
- **Post-hoc cross-check.** Every one of the 64 recorded placements was re-evaluated on every failing zone inside its own zone, under the failing zone's policy: 1,316 evaluations (`--cross-check`, `runs/<run_id>/cross_check.json`). No zone turned to PASS. The closest was `with_scoop` at ±2 cm / ±10° with the `from_above` placement: 99.5% on the eroded maps (`hem2`), 100% on the full maps.

![Gate A frontier per grasp policy](placement/frontier.png)

**Frontier** (the largest passing zones on the eroded maps; for scale, ±2 cm / ±5° is 1.6% of the frozen zone's x–y–yaw volume, ±2 cm / ±7.5° 2.3%, ±3 cm / ±5° 3.5%):

| Policy | Passing zones (eroded maps) | Relay reading | Best Gate A worst item anywhere on the grid (eroded / full maps) | Exact IK |
| --- | --- | --- | --- | --- |
| `top_down` | none | none | keypoints ≤ 10.9% / 14.9%; `hem2` 0% in every zone | not run |
| `from_above_60` | none | none | keypoints ≤ 86.4% / 92.3%; `hem2` 0% in every zone (relay ≤ 83.2% / 92.8%) | not run |
| `from_above` | ±2 cm / ±5° | the same | — | ±2 cm / ±5° **PASS**; ±2 cm / ±7.5° **PASS** although the map rule fails it; ±3 cm / ±5° **FAIL**; ±2 cm / ±10° **FAIL** by one sample |
| `with_scoop` | ±2 cm / ±7.5°; ±3 cm / ±5° | the same | — | not run |

Every zone, at the best placement the search found. Each entry gives the verdict, then each number as eroded / full maps: the worst fold keypoint, `hem2`, and the relay (`hem_any`). "(3.6)" marks the study's own rows.

`top_down`:

| Yaw ↓ / position → | ±2 cm | ±3 cm | ±4 cm | ±6 cm |
| --- | --- | --- | --- | --- |
| ±15° | fail: kp 10.7 / 14.9, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 10.9 / 14.7, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 5.3 / 8.0, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 4.5 / 5.6, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±10° | fail: kp 6.4 / 11.5, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 2.7 / 5.3, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail (3.6): kp 4.3 / 6.4, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 3.5 / 5.9, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±7.5° | fail: kp 1.9 / 5.1, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 1.1 / 1.6, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 1.9 / 4.0, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 2.9 / 4.8, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±5° | fail (3.6): kp 0.3 / 1.9, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 0.0 / 0.0, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 0.5 / 1.3, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 0.8 / 2.1, hem2 0.0 / 0.0, relay 0.0 / 0.0 |

`from_above_60`:

| Yaw ↓ / position → | ±2 cm | ±3 cm | ±4 cm | ±6 cm |
| --- | --- | --- | --- | --- |
| ±15° | fail: kp 64.0 / 68.5, hem2 0.0 / 0.0, relay 10.9 / 34.9 | fail: kp 63.5 / 68.5, hem2 0.0 / 0.0, relay 1.6 / 13.6 | fail: kp 53.1 / 58.9, hem2 0.0 / 0.0, relay 0.0 / 0.0 | fail: kp 42.4 / 46.7, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±10° | fail: kp 84.0 / 90.1, hem2 0.0 / 0.0, relay 64.8 / 80.3 | fail: kp 70.1 / 76.8, hem2 0.0 / 0.0, relay 9.3 / 31.2 | fail: kp 68.5 / 74.7, hem2 0.0 / 0.0, relay 6.1 / 21.6 | fail: kp 52.8 / 60.0, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±7.5° | fail: kp 86.4 / 92.3, hem2 0.0 / 0.0, relay 77.6 / 92.5 | fail: kp 74.7 / 81.9, hem2 0.0 / 0.0, relay 24.3 / 50.7 | fail: kp 72.5 / 79.5, hem2 0.0 / 0.0, relay 8.3 / 24.8 | fail: kp 57.9 / 65.1, hem2 0.0 / 0.0, relay 0.0 / 0.0 |
| ±5° | fail: kp 81.3 / 88.8, hem2 0.0 / 0.0, relay 83.2 / 92.8 | fail: kp 80.0 / 87.5, hem2 0.0 / 0.0, relay 30.1 / 57.1 | fail: kp 74.4 / 82.4, hem2 0.0 / 0.0, relay 12.0 / 29.1 | fail: kp 52.5 / 60.8, hem2 0.0 / 0.0, relay 0.0 / 0.0 |

`from_above`:

| Yaw ↓ / position → | ±2 cm | ±3 cm | ±4 cm | ±6 cm |
| --- | --- | --- | --- | --- |
| ±15° | fail: kp 87.2 / 91.5, hem2 0.0 / 0.0, relay 27.7 / 44.0 | fail: kp 87.2 / 90.9, hem2 0.0 / 0.0, relay 25.9 / 40.0 | fail: kp 77.6 / 81.1, hem2 0.0 / 0.0, relay 2.9 / 10.9 | fail: kp 65.6 / 72.3, hem2 0.0 / 0.0, relay 0.0 / 0.3 |
| ±10° | fail: kp 98.9 / 100.0, hem2 99.5 / 100.0, relay 99.5 / 100.0 | fail: kp 96.0 / 98.1, hem2 0.0 / 0.0, relay 88.5 / 95.2 | fail (3.6): kp 93.6 / 96.8, hem2 0.0 / 0.0, relay 78.7 / 88.3 | fail: kp 82.1 / 85.6, hem2 0.0 / 0.0, relay 3.2 / 10.4 |
| ±7.5° | fail: kp 99.2 / 100.0, hem2 100.0 / 100.0, relay 100.0 / 100.0 | fail: kp 96.0 / 98.7, hem2 0.0 / 0.0, relay 93.6 / 97.3 | fail: kp 95.2 / 97.1, hem2 0.0 / 0.0, relay 84.5 / 93.6 | fail: kp 87.5 / 90.9, hem2 0.0 / 0.0, relay 6.4 / 11.5 |
| ±5° | **PASS** (3.6): kp 100.0 / 100.0, hem2 100.0 / 100.0, relay 100.0 / 100.0 | fail: kp 95.7 / 99.2, hem2 100.0 / 100.0, relay 100.0 / 100.0 | fail: kp 94.4 / 96.0, hem2 0.0 / 0.0, relay 88.3 / 96.8 | fail: kp 86.9 / 90.7, hem2 0.0 / 0.0, relay 37.9 / 52.5 |

`with_scoop`:

| Yaw ↓ / position → | ±2 cm | ±3 cm | ±4 cm | ±6 cm |
| --- | --- | --- | --- | --- |
| ±15° | fail: kp 98.4 / 99.2, hem2 0.0 / 0.0, relay 85.6 / 94.7 | fail: kp 96.5 / 98.1, hem2 0.0 / 0.0, relay 77.6 / 87.2 | fail: kp 91.7 / 94.4, hem2 0.0 / 0.0, relay 16.0 / 27.5 | fail: kp 80.5 / 84.8, hem2 0.0 / 0.0, relay 0.8 / 3.5 |
| ±10° | fail: kp 100.0 / 100.0, hem2 0.0 / 0.0, relay 95.2 / 98.7 | fail: kp 99.2 / 99.7, hem2 0.0 / 0.0, relay 91.7 / 97.3 | fail (3.6): kp 97.1 / 98.9, hem2 0.0 / 0.0, relay 85.6 / 92.5 | fail: kp 92.3 / 94.9, hem2 0.0 / 0.0, relay 25.1 / 42.1 |
| ±7.5° | **PASS**: kp 100.0 / 100.0, hem2 100.0 / 100.0, relay 100.0 / 100.0 | fail: kp 100.0 / 100.0, hem2 0.0 / 0.0, relay 95.7 / 98.7 | fail: kp 98.9 / 99.7, hem2 0.0 / 0.0, relay 90.9 / 94.7 | fail: kp 95.5 / 97.1, hem2 0.0 / 0.0, relay 58.7 / 71.5 |
| ±5° | **PASS** (3.6): kp 100.0 / 100.0, hem2 100.0 / 100.0, relay 100.0 / 100.0 | **PASS**: kp 100.0 / 100.0, hem2 100.0 / 100.0, relay 100.0 / 100.0 | fail: kp 99.7 / 99.7, hem2 0.0 / 0.0, relay 94.1 / 99.5 | fail: kp 96.5 / 97.9, hem2 0.0 / 0.0, relay 57.6 / 71.5 |

**Verified with exact IK.** Three zones were re-solved with the study's two-arm verification (`study.verify_row`: both arms, arm–arm and arm–table checks, the seeded 2% exhaustive re-check), each at its search placement and on all 375 samples. The rule: the largest passing zone of the least tilted policy that passes anywhere, then its two grid neighbours just outside it. No zone passes under `top_down` or `from_above_60`, so the policy is `from_above`. After review a fourth zone was checked the same way, ±2 cm / ±10°, where the full maps cover every keypoint, `hem2` and the relay at the search's placement: run `20261202-042603-A-placement-frontier-ik` (code at `06501e8`, robot-sim `0044766`, clean trees, 260 s; `frontier.py --verify-cells`), at the placement the frontier run recorded for that zone.

| Zone (`from_above`) | Role | Map rule | Bases (left; right): x, y (m), yaw (°) | Worst keypoint | Hem fold both arms | Relay | Worst core pair | Arm–arm min | Exact IK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ±2 cm, ±5° | largest passing | PASS (3.6) | [-0.33, -0.06, 90.0]; [0.33, -0.06, -75.0] | shoulder_left 100.0% | 100.0% | 100.0% | 99.7% | 54.6 mm | **PASS** |
| ±3 cm, ±5° | neighbour outside | fail (kp 95.7% eroded, 99.2% full) | [-0.36, -0.06, 135.0]; [0.36, -0.06, -135.0] | collar_back 98.1% | 100.0% | 100.0% | 88.3% | 90.5 mm | **FAIL** |
| ±2 cm, ±7.5° | neighbour outside | fail (kp 99.2% eroded, 100% full) | [-0.3593, -0.055, 160.796]; [0.3608, -0.055, -134.204] | shoulder_left 100.0% | 100.0% | 100.0% | 89.1% | 89.3 mm | **PASS** |
| ±2 cm, ±10° | checked after review | fail (kp 98.9% eroded, 100% full) | [-0.36, -0.06, 160.0]; [0.36, -0.06, -160.0] | collar_back 99.7% | 100.0% | 100.0% | 85.3% | 92.0 mm | **FAIL** |

- **±2 cm / ±5°** reproduces section 3.6's verified row: the same placement and the same result.
- **±3 cm / ±5°** fails, as the maps said. The best placement the search found misses the back collar on 7 of the 375 samples.
- **±2 cm / ±7.5°** passes Gate A in full with exact IK, although the map rule fails it. The eroded maps keep one cell of margin around every target. On the full maps this placement covers everything, and the IK confirms it.
- **±2 cm / ±10°** fails with exact IK by one sample: the back collar on 374 of 375. The missed sample is the ×1.1 shirt shifted 2 cm in +y, unturned. Its back collar lies 0.502 m from both bases, at the edge of the 45° pinch's 0.50 m reach (section 3.1). The maps did not rule it out for either arm, so the IK tried it, and failed. Every other keypoint, `hem2` and the relay are 100%. Only the search's placement was checked; whether a nearby placement covers that sample is not known.
- **Accuracy and margins.** Errors over all four checks: position at most 0.5 mm, orientation at most 5.0 mrad. The worst joint-limit margin is 0 and the smallest singular value is ≤ 0.0001 m/rad: some solutions sit on a limit or near a singularity, as at the study's chosen placement (3.3). Table clearance is at least 5.0 mm.
- **Map accuracy.** Of 169, 194, 193 and 194 map-skipped targets solved exhaustively (the four checks in table order), none was reachable. The maps were optimistic for 585, 1,052, 912 and 929 targets, which the IK then failed; coverage counts only the IK's verdict.

So with pinches tilted down to 45°, the largest zone on the grid that passes Gate A with exact IK for youth XS is ±2 cm / ±7.5°. One step larger fails at the best placement found, in either direction: ±3 cm / ±5° (back collar 98.1%) and ±2 cm / ±10° (back collar 99.7%, one sample of 375, although the full maps cover everything there). With the scoop as well, the maps also pass ±3 cm / ±5°, but that is not verified. With pinches no flatter than 60°, or top-down only, no zone on the grid passes, down to ±2 cm / ±5°: the hem fold with both arms is 0% in every zone, and the relay at most 83% (eroded).

**Option (2) context: real small shirts.** One fetched chart, [Gildan Heavy Cotton Toddler T-Shirt 5100P, SPEC SHEET + MEASUREMENTS](https://www.blankstyle.com/files/specs/9385/SpecSheetMeasurements_5100P.pdf) (fetched 2026-12-02). It comes from the same maker as decision 005's youth chart. Its PRODUCT MEASUREMENTS table, rows exactly as printed (the sheet prints no unit; inches, as on the Gildan 5000B sheet):

| Size | Body length at front | Chest | Sleeve length |
| --- | --- | --- | --- |
| 2T | 15 | 11 | 9 |
| 3T | 16 | 12 | 10 |
| 4T | 17 | 13 | 11 |
| 5T | 18 | 14 | 11 1/2 |
| 6T | 19 | 15 | 12 1/2 |

The sheet's definitions:

- Body length at front: "Measure from high point shoulder to lowest point of hem at front."
- Chest: "Measured across the chest one inch below armhole when laid flat."
- Sleeve length: "Start at center of neck and measure down shoulder, down sleeve to hem."

Compared with youth XS (5000B: body length at back 20.5 in, chest 16 in, sleeve from centre back 13.5 in) and the scaled rows of 3.6 (`python -m training.studies.placement.frontier --sizes`):

| Shirt | Chest | Body length | Chest / youth XS | Length / youth XS | Flat span (W × L) |
| --- | --- | --- | --- | --- | --- |
| youth XS ×0.5 (3.6) | 20.3 cm | 26.0 cm | 0.50 | 0.50 | 33.4 × 26.0 cm |
| youth XS ×0.6 (3.6) | 24.4 cm | 31.2 cm | 0.60 | 0.60 | 40.1 × 31.2 cm |
| youth XS ×0.7 (3.6) | 28.4 cm | 36.4 cm | 0.70 | 0.70 | 46.7 × 36.4 cm |
| 5100P 2T | 27.9 cm | 38.1 cm | 0.69 | 0.73 | 43.6 × 38.1 cm (UNVERIFIED proportions) |
| 5100P 3T | 30.5 cm | 40.6 cm | 0.75 | 0.78 | 48.8 × 40.6 cm (UNVERIFIED proportions) |
| 5100P 4T | 33.0 cm | 43.2 cm | 0.81 | 0.83 | 54.0 × 43.2 cm (UNVERIFIED proportions) |

**No size on this chart matches the ×0.5 or ×0.6 rows.** Both are smaller than its smallest size, 2T, in chest and body length: 2T's chest is 0.69× youth XS and its body length 0.73×. 2T is closest to the ×0.7 row. On the frozen zone, ×0.7 fails every reading (3.6): the hem fold with both arms is 0%, and the relay reaches 72% (`from_above`) and 86% (`with_scoop`). What size or age label a shirt at ×0.5–0.6 would carry is UNVERIFIED: this chart stops at 2T, and no chart of smaller sizes was fetched. No toddler size was added to the search.

Proportion assumptions (all UNVERIFIED):

- The ×k rows scale youth XS uniformly, but real toddler tees do not: 2T's sleeve is 0.67×, its chest 0.69× and its length 0.73× youth XS.
- 5100P measures body length at the front and 5000B at the back; they are treated as equal.
- 5100P's sleeve "from center of neck" is treated as 5000B's "from Center Back neck".
- The 2T–4T flat spans use decision 005's shape priors (`flat_shirt.params_from_chart`).

**Not verified (3.8).**

- The frontier is on the eroded reach maps, which are conservative (±2 cm / ±7.5° fails there and passes with exact IK). Four zones were verified, all under `from_above`. The `with_scoop` passes are map results only.
- The search is local. A failing zone means the search found no passing placement, not that none exists. The post-hoc cross-check guards only against placements the run already found.
- The study's objective ranks the relay reading (`hem_any`), not `hem2`, after the keypoints. In some zones it settles on a placement with the relay but no `hem2`: `with_scoop` at ±2 cm / ±10° reaches 0% `hem2` at its own placement and 99.5% (eroded) with the `from_above` placement. The objective was left unchanged, as the study defines it.
- Each zone is checked on its own 375-point grid, not on continuous ranges, and the zones are symmetric squares in x and y. A zone that is long in x and short in y was not tried.
- Everything in section 7 (kinematics only, no trajectories, no hardware) applies here too.

**Reproduce.**

```sh
python -m training.studies.placement.frontier                              # ~16 min on the M5 Pro (search ~3 min, three exact-IK checks ~4 min each); reuses runs/20261201-233049-A-arm-placement/
python -m training.studies.placement.frontier --cross-check <run_id>       # post-hoc cross-check, ~11 s
python -m training.studies.placement.frontier --verify-cells 20261202-015648-A-placement-frontier from_above:2:10   # exact IK at that zone's search placement, ~4 min
python -m training.studies.placement.frontier --sizes                      # the toddler-chart comparison
python figures/placement_frontier.py
```

### 3.9 Post-hoc checks after review

The review of this study found the hem-fold explanation in decision 007 wrong (the verdict stands), and asked for the published poses and the Tier-1 square to be checked. Two runs answer it, both on the study's reach maps (config hash checked), with `training/studies/placement/checks.py` (tests: `tests/test_placement_checks.py`):

- `20261202-024155-A-placement-checks` (code at `57f1335`, robot-sim `0044766`, clean trees, 496 s): the hem-fold lens for one arm, an exact-IK example, the chosen policy re-verified at the published poses, and the base clearance under both Tier-1 squares.
- `20261202-025336-A-placement-hem2-bound` (code at `ffc153f`, robot-sim `0044766`, clean trees, 98 s; `--hem2-bound`): the best pair of legal bases for the hem fold with both arms.
- `20261202-033609-A-placement-hem2-bound` (code at `67de892`, robot-sim `0044766`, clean trees, 96 s; `--hem2-bound --supersedes 20261202-025336-A-placement-hem2-bound`): the same bound, corrected after the second review. Coverage rows are deduplicated, so two distinct legal base poses with the same row were never paired, although they are a legal pair when their pan axes stand at least 19.2 cm apart. The bound now allows that row with itself. Every bound and every reported pair is unchanged: only at one pose do such rows exist (up to 4, with tilted pinches), and there the bound is already 375 of 375. The numbers below are from this run.

**The hem-fold lens.** One arm doing one corner of the hem fold picks the corner at the hem (y = −L/2) and places it on the collar line (y = +L/2), L = 47–57 cm (youth XS, ×0.9–1.1), so its base stands where both are in reach. For each zone and policy, the check takes the best single legal base pose on a 1 cm × 5° grid within 0.75 m of the corner's mid-length point. "Legal" means the base hull clears the keep-out, as in the search. The check counts the samples on which that pose picks the corner and reaches its place point (`pair:hem_up:<corner>`), per size. Three keep-outs, each + 2 cm:

- **that size at the nominal pose**: no sweep. It is physical only at one pose; elsewhere it lets a base stand where a shifted shirt would lie, so it isolates reach;
- **that size, swept**: that size's outline over the zone's positions and yaws;
- **every size, swept**: ×0.9–1.1 over the zone, the study's rule.

Samples covered, of the 125 of each size (×0.9, ×1.0, ×1.1), full reach maps (eroded maps in brackets where they differ). The left and right corners give the same counts.

| Zone | Policy | That size at the nominal pose | That size, swept | Every size, swept (the study's rule) |
| --- | --- | --- | --- | --- |
| one pose | `top_down` | 125, 125, 0 (125, 0, 0) | 125, 125, 0 (125, 0, 0) | 125, 0, 0 |
| one pose | `from_above` | 125, 125, 125 | 125, 125, 125 | 125, 125, 125 |
| one pose | `with_scoop` | 125, 125, 125 | 125, 125, 125 | 125, 125, 125 |
| ±2 cm, ±5° | `top_down` | 121, 79, 17 (112, 53, 1) | 27, 1, 0 (12, 0, 0) | 2, 0, 0 (0, 0, 0) |
| ±2 cm, ±5° | `from_above` | 125, 125, 125 | 125, 125, 125 | 125, 125, 125 |
| ±2 cm, ±5° | `with_scoop` | 125, 125, 125 | 125, 125, 125 | 125, 125, 125 |
| ±4 cm, ±10° | `top_down` | 100, 55, 16 (86, 37, 5) | 4, 0, 0 (2, 0, 0) | 0, 0, 0 |
| ±4 cm, ±10° | `from_above` | 125, 125, 125 | 125, 122, 106 (125, 120, 99) | 121, 116, 106 (116, 109, 99) |
| ±4 cm, ±10° | `with_scoop` | 125, 125, 125 | 125, 124, 110 (125, 121, 102) | 121, 116, 110 (116, 111, 102) |
| ±8 cm, ±20° (frozen) | `top_down` | 59, 35, 14 (52, 28, 9) | 0, 0, 0 | 0, 0, 0 |
| ±8 cm, ±20° (frozen) | `from_above` | 125, 123, 121 (123, 123, 119) | 70, 44, 26 (59, 37, 22) | 37, 33, 26 (32, 27, 22) |
| ±8 cm, ±20° (frozen) | `with_scoop` | 125, 124, 122 (124, 124, 121) | 74, 49, 30 (64, 42, 26) | 41, 37, 30 (36, 30, 26) |

- **Reach alone does not close the lens.** With the shirt fixed, a base beside the body, below the sleeve, reaches the hem corner and the collar line top-down at ×0.9 and ×1.0. At ×1.1 the lens lies on the shirt. Exact IK confirms the ×0.9 case: one ×0.9 shirt at the nominal pose, the base's pan axis at (0.30, 0) m in the shirt frame with yaw −160°. The base hull clears the shirt by 33 mm. `td_pick` at the hem corner (0.091, −0.234) m and `td_place` at (0.091, +0.234) m both solve at r = 0.314 m, with position errors 0.07 and 0.02 mm and table clearance 5.5 and 17.2 mm; the other arm was parked with its base at (−1.5, 0) m. That pose is not legal under the study's keep-out, because the ×1.1 outline covers it.
- **The swept keep-out closes it top-down.** Swept over ±2 cm / ±5°, even a ×0.9-only keep-out leaves 27 of 125 samples; the study's keep-out, which includes ×1.1, leaves 2 (0 on the eroded maps). At ±4 cm / ±10° and in the frozen zone, no legal base reaches any corner's pick and place top-down on any sample.
- **With tilted pinches and the scoop the swept keep-out leaves part of the lens.** In the frozen zone one legal base still reaches one corner on 37, 33 and 26 of each size's samples (`from_above`). It does so only for starts shifted or turned toward that arm, and the other corner needs the opposite.

**The hem fold with both arms, bounded** (run `20261202-033609-A-placement-hem2-bound`). The best pair of legal bases for `hem2` alone (one arm per bottom corner, either assignment), ignoring every other item and the arm–arm check, on the same grid. Two poses that share a coverage row count as a pair when their pan axes stand at least 19.2 cm apart. Samples of 375, full maps (eroded where different), next to `hem2` at the placement the search found (sections 3.2 and 3.6):

| Zone | `top_down` | `from_above` | `with_scoop` | `hem2` at the search's placement (`top_down` / `from_above` / `with_scoop`, full maps) |
| --- | --- | --- | --- | --- |
| one pose | 125 (33.3%) | 375 (100.0%) | 375 (100.0%) | 0.0% / 100.0% / 100.0% |
| ±2 cm, ±5° | 0 (0.0%) | 375 (100.0%) | 375 (100.0%) | 0.0% / 100.0% / 100.0% |
| ±4 cm, ±10° | 0 (0.0%) | 311 (82.9%); eroded 273 | 317 (84.5%); eroded 283 | 0.0% / 0.0% / 0.0% |
| ±8 cm, ±20° (frozen) | 0 (0.0%) | 4 (1.1%); eroded 2 | 7 (1.9%); eroded 4 | 0.0% / 0.0% / 0.0% |

- Top-down, the hem fold with both arms is impossible for every pair of legal bases at ±2 cm / ±5° and every larger zone checked, on the maps. At one pose only the ×0.9 samples (a third) can be done.
- With tilted pinches, in the frozen zone, at most 7 of 375 samples (1.9%, with the scoop) for any pair of bases. So the search's placements (at most 0.3%) miss little there.
- At ±4 cm / ±10° a pair of bases beside the body could reach `hem2` on 83–85% of the samples. The search's placements reach 0% there because it ranks the keypoints first, as section 3.8's not-verified list notes. How many keypoints such a pair keeps was not measured. Either way the zone cannot pass: the bound is below 100%.

**Published poses are rounded.** `placement.json`, `result.json` and the template give the base poses to 0.1 mm and 0.001°; the study verified the unrounded poses. Re-verified at the published poses (`with_scoop`, all 375 samples), the worst keypoint (sleeve tip right 72.0%), the collar (100%) and the hem fold (0%) are unchanged. Two items lose one sample: `kp:sleeve_tip_left` 284 of 375 (75.7%) instead of 285 (76.0%), and `pair:left_side:sleeve_tip_left` 229 (61.1%) instead of 230 (61.3%). The sample that flips is sample 218, the right arm's scoop at r = 0.537 m, which solves only at the unrounded pose. Every keypoint except the collar has a worst-case reach margin of 0 (section 3.3), so samples at the edge of reach can flip at the template's accuracy.

**Two Tier-1 squares.** The frozen distribution's ±8 cm square lies along the zone frame's axes, which decision 005 ties to the arms. For this flanking layout that is the canonical frame (section 3.3), the square the verification, `placement.json` and the template use. The search built its keep-out and coverage with the square along the shirt's own axes (nominal yaw 0). The shirt lies at −78.3° in the canonical frame, so the two squares differ by 11.7°. Exact base-hull-to-shirt clearance over the Tier-1 sweep (polygon distance, yaw sampled every 0.1°):

| Square | Left base | Right base |
| --- | --- | --- |
| canonical (frozen) | 39.5 mm | 23.1 mm |
| along the shirt's axes (the search's) | 25.9 mm | 25.5 mm |

Both are above the 20 mm the study requires. Every exact-IK number in this report uses the canonical square; the search's map numbers use the shirt-aligned one. A search in the canonical frame was not run.

**Records.**

- The best verified placement per policy (section 3.4, including the headline 9.3%) was only in `runs/<id>/result.json`. Run `20261202-024155-A-placement-checks` now carries it in its registry metrics (`study_verified_best`, copied from the study's `result.json`). The study's own line reports the chosen `with_scoop` placement evaluated top-down (worst keypoint 6.93%).
- Raw outputs of every run in this report (the study, the frontier and its exact-IK check, and the three check runs) are copied to `../bimanual-fold-raw/runs/<run_id>/`. Copy one back into `runs/` to redraw the figures.

**Not verified (3.9).**

- The lens counts and the pair bound are reach-map results on a 1 cm × 5° grid of base poses; only the ×0.9 example ran exact IK.
- The pair bound ignores arm–arm clearance and every other item, so it is an upper bound on `hem2`, not a placement.
- The lens counts are per size: the pose that covers the ×0.9 samples need not cover the ×1.1 ones.

## 4. Final placement (decision 020 zone)

Connor answered section 6's question on 2 Dec 2026 ([decision 020](../decisions/020-connor-answers-gate-a.md)): option 1. The Tier-1 zone is ±2 cm / ±7.5° around the nominal pose, youth XS ×0.9–1.1 stays the shirt, and Gate A's reachability check reads as follows. "With a top-down grasp" is the `from_above` policy: top-down, or a pinch tilted 75°, 60° or 45° below the horizontal, for picks and places, with no scoop. "The hem fold reachable by both arms" is `hem2`: both arms at once, one bottom corner each, clear of each other. The 2 cm base keep-out stays. This section is the study re-run on that zone. Sections 1–3 and 5–6 keep the first run's history on spec 1's ±8 cm / ±20° zone; sections 5–8 were numbered 4–7 before this re-run.

Run `20261202-112528-A-arm-placement` (code at `9c4dcc0`, robot-sim `0044766` at the pin, clean trees, 2542 s on the M5 Pro; `python -m training.studies.placement.study --supersedes 20261202-100023-A-arm-placement`). It supersedes two earlier runs:
- `20261202-100023-A-arm-placement` (code at `033b16c`). Its default-orientation rows had left the hem side (section 4.6). Every other output is reproduced exactly. The 48 reach-map arrays are identical, `verify_raw.json` matches byte for byte, and `placement.json` matches in everything but its `run_id`. `result.json` differs only in the comparison rows and wall times, and the registry metrics only in the eight `comparisons_map` values.
- `20261202-090309-A-arm-placement` (code at `494f5d8`), which `20261202-100023-A-arm-placement` superseded. It gives the same numbers but is marked dirty: three Markdown files in the worktree were modified when it started, so it decides no gate.

All numbers below are from `20261202-112528-A-arm-placement` unless marked.

**What the study now does** (`study.py`; tests `tests/test_placement_final.py`):

- **Size and zone.** Youth XS only (decision 020 fixed it), on the zone's own 375-sample grid. Positions and yaws are at −1, −½, 0, ½ and 1 times the ranges (dx, dy ∈ {−2, −1, 0, 1, 2} cm; dyaw ∈ {−7.5, −3.75, 0, 3.75, 7.5}°), at sizes ×0.9, 1.0 and 1.1. The grid and its 16 corners scale with any zone (`geometry.zone_samples`).
- **Search.** Unchanged (section 2): the same reach-map configuration, objective and base keep-out, for each policy. The reach maps were recomputed. Every one of the 48 arrays equals the first run's (`20261201-233049-A-arm-placement`) bit for bit; only the stored wall time differs. The search also repeats the default-orientation comparison (both bases at y ≤ −0.15 m, the hem side). Since this run the refinement keeps that rule too (section 4.6). The stop question's hypothetical rows are gone.
- **Gate A by exact IK.** The `from_above` search placement is canonicalized (section 3.3), then rounded to what `placement.json` stores (base x, y to 0.1 mm; yaws and the shirt's nominal yaw to 0.001°). The template draws its outlines at those poses; its labels round them further, to 1 mm and 0.1°. Those published poses are what the IK verifies. Section 3.9 had found that rounding can flip a sample at the edge of reach. The map rule (100% of every Gate A item on the eroded maps) is reported but is not the verdict: it was conservative on this zone (section 3.8). If the search's placement had failed, the frontier's passing placement for this zone would have been verified too. It did not fail.
- **Also verified.** The chosen placement under `top_down` and `with_scoop` (information only), and each policy's own best search placement.
- **Side folds.** Spec 5.4 asks for placement over the fold keypoints, and Gate A names only the keypoints and the hem fold. The expert also has to do the two side folds, and S1 depends on them. Two new readings, from exact IK:
  - `side:<side>`: that side's hem-corner pair and shoulder pair (each picked and laid across the fold line, decision 005) are each done by some arm, one pair per step.
  - `side2:<side>`: both pairs at once, one arm each, clear of each other, checked like `hem2`.

  Also reported: `sides`, both side folds on the same start, and `three_folds`, both side folds and `hem2` on the same start.

### 4.1 Verdict

| Reading | Verdict | Worst item (exact IK, 375 samples) |
| --- | --- | --- |
| **Decision 020** (Gate A): `from_above` grasps; every fold keypoint by at least one arm; the hem fold with both arms at once | **PASS** | every keypoint and `hem2` 100.0% (375 of 375), at the published poses |
| Same, with the hem fold as either both arms at once or the relay | PASS | every item 100.0% |
| Spec 5's words taken literally: top-down grasps only (information) | FAIL | front and back collar 0.0%; shoulders 38.7% (left) and 29.3% (right), left hem corner 59.2% |
| Map rule at search time (eroded maps; conservative) | fail | back collar 99.2% (eroded), 100.0% (full maps) |

The search on the new zone found the same placement as the frontier's search for this cell (run `20261202-015648-A-placement-frontier`). Exact IK passes it here at the published poses, as the frontier run did at the unrounded ones (section 3.8).

### 4.2 The placement

In the canonical frame (decision 005's zone frame, origin at the nominal shirt centre; the arms flank the shirt, so +x runs from the left base to the right base and +y points to the collar):

| | x (m) | y (m) | yaw (°) |
| --- | --- | --- | --- |
| Left base (pan axis) | −0.3593 | −0.0550 | +160.796 |
| Right base (pan axis) | +0.3608 | −0.0550 | −134.204 |
| Shirt centre (nominal) | 0 | 0 | +0.796 (collar direction from +y) |

- **Where the bases stand.** They are 0.720 m apart, one on each side of the shirt, beside the body and below the sleeves. That notch is where decision 007 said a base may stand when the zone leaves it free. The first run's provisional bases stood 1.03 m apart, one past the hem and one past the collar.
- **Clearance from the shirt.** Exact distance from each base's plan hull to the shirt, swept over the zone at every size:
  - along the canonical axes (the frozen square): left 27.2 mm, right 22.8 mm;
  - along the shirt's own axes (the search's square, turned 0.8° here): left 27.0 mm, right 22.8 mm.

  Both are above the 20 mm keep-out (`base_clearance_to_shirt_m` in `placement.json`).
- **What each arm does.** Every fold keypoint except the collar is reached by one arm only, its own side's: the left arm takes the left shoulder, sleeve tip, armpit and hem corner. The front collar is reached by the left arm on every sample and by the right arm on 99.7%; the back collar by the left arm on 89.9% and by the right arm on 85.1%. For `hem2`, only one assignment works: the left arm on the left bottom corner and the right arm on the right one.

| Parked | Picks on the nominal start (`from_above`) |
| --- | --- |
| ![parked, top view, with the nominal and extreme shirt outlines](placement/final-placement-park-topzoom.png) | ![picks, top view](placement/final-placement-reach-from_above-topzoom.png) |
| ![parked, perspective](placement/final-placement-park-persp.png) | ![picks, perspective](placement/final-placement-reach-from_above-persp.png) |

The close top views show the nominal shirt (white), the shirt at the zone's 16 corners (green ×0.9, magenta ×1.1, each at ±2 cm in x and y and ±7.5°), and the zone hull and the ±2 cm centre square (blue). The pick views show each arm at a verified pick of the nominal start: the hem fold's bottom corner on its side. Native MuJoCo renders (`render.py`, which now poses the arms correctly; see the correction in 3.7). Full resolution, and wide top views that also show the camera keep-out placeholder, are in `../bimanual-fold-raw/placement/20261202-100023-A-arm-placement/`. The renders (and their rows in `media/manifest.csv`) come from the superseded run `20261202-100023-A-arm-placement`, render code at `c2a271b`: they draw its `verify_raw.json`, which is byte-identical to this run's, at the same published poses.

![Pick targets at the final placement](placement/final-coverage.png)

### 4.3 Coverage at the final placement

Exact IK and collision checks on all 375 samples. Each cell gives the fraction of samples and the count. The last column gives the worst-case reach margin under `from_above`: the distance from the target to the edge of the reachable region on the full maps, for the arm that reaches it.

| Item | `top_down` | `from_above` (Gate A) | `with_scoop` | Corners (`from_above`) | Worst reach margin (`from_above`) |
| --- | --- | --- | --- | --- | --- |
| `kp:shoulder_left` | 38.7% (145) | 100.0% (375) | 100.0% (375) | 16/16 | 65.7 mm |
| `kp:shoulder_right` | 29.3% (110) | 100.0% (375) | 100.0% (375) | 16/16 | 57.0 mm |
| `kp:sleeve_tip_left` | 100.0% (375) | 100.0% (375) | 100.0% (375) | 16/16 | 13.4 mm |
| `kp:sleeve_tip_right` | 100.0% (375) | 100.0% (375) | 100.0% (375) | 16/16 | 22.4 mm |
| `kp:armpit_left` | 100.0% (375) | 100.0% (375) | 100.0% (375) | 16/16 | 40.6 mm |
| `kp:armpit_right` | 100.0% (375) | 100.0% (375) | 100.0% (375) | 16/16 | 48.1 mm |
| `kp:hem_left` | 59.2% (222) | 100.0% (375) | 100.0% (375) | 16/16 | 38.2 mm |
| `kp:hem_right` | 100.0% (375) | 100.0% (375) | 100.0% (375) | 16/16 | 66.4 mm |
| `kp:collar_front` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 43.6 mm |
| `kp:collar_back` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 9.0 mm |
| `pair:left_side:hem_left` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 19.6 mm |
| `pair:left_side:armpit_left` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 40.6 mm |
| `pair:left_side:shoulder_left` | 0.0% (0) | 93.3% (350) | 93.3% (350) | 13/16 | 0.0 mm |
| `pair:left_side:sleeve_tip_left` | 0.0% (0) | 62.7% (235) | 62.7% (235) | 9/16 | 0.0 mm |
| `pair:left_side:sleeve_hem_top_left` | 0.0% (0) | 46.4% (174) | 46.4% (174) | 8/16 | 0.0 mm |
| `pair:left_side:sleeve_hem_bottom_left` | 0.0% (0) | 83.7% (314) | 83.7% (314) | 11/16 | 0.0 mm |
| `pair:right_side:hem_right` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 21.6 mm |
| `pair:right_side:armpit_right` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 48.1 mm |
| `pair:right_side:shoulder_right` | 0.0% (0) | 89.1% (334) | 89.1% (334) | 12/16 | 0.0 mm |
| `pair:right_side:sleeve_tip_right` | 0.0% (0) | 54.7% (205) | 54.7% (205) | 9/16 | 0.0 mm |
| `pair:right_side:sleeve_hem_top_right` | 0.0% (0) | 38.7% (145) | 38.7% (145) | 6/16 | 0.0 mm |
| `pair:right_side:sleeve_hem_bottom_right` | 0.0% (0) | 89.1% (334) | 89.1% (334) | 12/16 | 0.0 mm |
| `pair:hem_up:bottom_left_corner` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 25.7 mm |
| `pair:hem_up:hem_centre` | 0.0% (0) | 98.7% (370) | 98.7% (370) | 16/16 | 0.0 mm |
| `pair:hem_up:bottom_right_corner` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 19.6 mm |
| `relay:bottom_left_corner:1` | 67.2% (252) | 100.0% (375) | 100.0% (375) | 16/16 | 98.0 mm |
| `relay:bottom_left_corner:2` | 0.3% (1) | 100.0% (375) | 100.0% (375) | 16/16 | 25.7 mm |
| `relay:bottom_right_corner:1` | 73.6% (276) | 100.0% (375) | 100.0% (375) | 16/16 | 103.9 mm |
| `relay:bottom_right_corner:2` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 | 19.6 mm |
| `hem_relay` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 |  |
| `hem2` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 |  |
| `hem_any` | 0.0% (0) | 100.0% (375) | 100.0% (375) | 16/16 |  |
| `side:left` (left side fold, one arm per step) | 0.0% (0) | 93.3% (350) | 93.3% (350) | 13/16 |  |
| `side2:left` (both arms at once) | 0.0% (0) | 0.0% (0) | 1.9% (7) | 0/16 |  |
| `side:right` | 0.0% (0) | 89.1% (334) | 89.1% (334) | 12/16 |  |
| `side2:right` | 0.0% (0) | 0.0% (0) | 1.3% (5) | 0/16 |  |
| `sides` (both side folds, one arm per step) | 0.0% (0) | 82.4% (309) | 82.4% (309) | 9/16 |  |
| `three_folds` (both side folds and `hem2`) | 0.0% (0) | 82.4% (309) | 82.4% (309) | 9/16 |  |
| `hem_fold_corners_by_each_arm` | 0.0% (0) | 16.0% (60) | 70.1% (263) | 4/16 |  |
| `flat_hem_corners_by_each_arm` | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0/16 |  |

### 4.4 Side folds: a risk for the expert and S1

Gate A does not ask for the side folds, and they are not part of the verdict. The expert needs them, though: spec 8 asks it to reach 90% Tier-1 success in full-arm sim before any student is trained.

- **One side at a time.** One arm per pair, one pair per step:
  - left side fold on 93.3% of the samples (350 of 375);
  - right side fold on 89.1% (334);
  - both side folds on 82.4% (309);
  - all three folds, both side folds and `hem2`, on 82.4%, because `hem2` is 100%.
- **Where it fails.** In every miss, the arm cannot both pick that side's shoulder and lay it across the fold line. Each side's shoulder pick is always reached; its place point is reached by some arm on 366 (left) and 365 (right) of the 375 samples, but often not by the arm that picked it. The misses are mostly the ×1.1 shirt (22 of 25 on the left, 32 of 41 on the right), turned away from that side's arm (dyaw −7.5° on 18 of the 25 left misses; +7.5° on 27 of the 41 right misses).
- **Hem corners.** Each side's hem-corner pair is 100% (left and right).
- **Sleeves.** The sleeve pairs reach less: sleeve tip 62.7% (left) and 54.7% (right); sleeve-hem top 46.4% and 38.7%; sleeve-hem bottom 83.7% and 89.1%.
- **Both arms at once on one side** (`side2`): 0% on either side. Every fold keypoint except the collar is reached only by its own side's arm, so the other arm cannot take the second pair.

So with these grasps and this placement, the core pick-and-place pairs of both side folds exist on 82.4% of the Tier-1 starts. That is below the expert's 90% bar, unless the expert folds a side with other picks than the shoulder and hem corner. Examples: a point on the side seam below the shoulder, the armpit (100% on both sides), or a sleeve fold before the side fold. These pairs are kinematic reach only (section 7); whether such a fold lands in the target rectangle is Phase B and D's question. The placement search ranks the keypoints, then the hem fold, then these core pairs (section 2). On this zone its first group is not filled on the eroded maps (back collar 99.2%), so the core pairs never decided anything. A search that put Gate A's items and the core side pairs on equal footing, on the full maps or with exact IK, was not run (Next, journal).

### 4.5 Accuracy, margins and clearances (`from_above`, every accepted solution)

| Measure | Value |
| --- | --- |
| Position error p50 / p95 / max | 0.129 / 0.42 / 0.5 mm (IK tolerance 0.5 mm) |
| Orientation error p50 / p95 / max | 1.362 / 4.213 / 5.0 mrad (tolerance 5 mrad) |
| Smallest weighted-Jacobian singular value p50 / min | 0.0273 / below 0.0001 m/rad: some solutions sit near a singularity |
| Joint-limit margin p50 / min | 0.308 / 0 rad: some solutions sit on a planning limit |
| Arm–arm, the other arm parked, min | 89.3 mm (rule ≥ 10 mm) |
| Arm–arm, `hem2` (both arms at the picks, then at the places), min / p50 | 13.2 / 41.7 mm |
| Arm–table (box colliders), min | 5.02 mm (rule ≥ 5 mm) |
| Solutions by family | `td_pick` 7,378; `td_place` 1,978; `tilt75` 4,758; `tilt60` 4,281; `tilt45` 4,457 (22,852 in all) |
| Worst-case reach margin of the Gate A keypoints | back collar 9 mm; left sleeve tip 13 mm; right sleeve tip 22 mm; every other keypoint ≥ 38 mm |
| Worst-case reach margin of `hem2`'s corner pairs | 19.6 mm (right), 25.7 mm (left) |
| Map accuracy | 9,236 targets skipped as unreachable on the maps; 193 of them solved exhaustively, none reachable; 912 targets the maps marked reachable failed in IK (coverage counts only the IK's verdict) |

Section 3.9 found that rounding the first run's poses flipped samples whose margin was 0. Here every Gate A keypoint keeps a margin of at least 9 mm, and so do `hem2`'s corner pairs, on the maps. The tightest is the back collar at 9 mm. The margins are map distances on a 1 cm × 5° grid, not exact-IK distances. A base yaw error moves far targets most: 1° at 0.5 m is 8.7 mm. The core side-fold shoulder pairs and the sleeve pairs have samples with a margin of 0.

Under `with_scoop` at the same placement (information), the numbers are the same, plus 434 scoop solutions. The table minimum is −1.1 mm: the scoop fin, which may go up to 3 mm into the table. `side2` is 1.9% (left) and 1.3% (right).

### 4.6 The other policies, the map rule and the orientation

Each policy's best search placement, verified with exact IK (published poses):

| Policy | Bases (left; right): x, y (m), yaw (°) | Shirt yaw (°) | Gate A (exact IK) | Worst keypoint | `hem2` | Both side folds, one arm per step |
| --- | --- | --- | --- | --- | --- | --- |
| `top_down` | [−0.42, 0.0, 75.0]; [0.39, 0.0, −90.0] | −90.0 | FAIL | left sleeve tip 6.7% | 0.0% | 53.3% |
| `from_above` (chosen) | [−0.3593, −0.055, 160.796]; [0.3608, −0.055, −134.204] | +0.796 | **PASS** | 100.0% | 100.0% | 82.4% |
| `with_scoop` | [−0.3593, −0.055, 165.796]; [0.3608, −0.055, −134.204] | +0.796 | PASS | 100.0% | 100.0% | 82.4% |

- **Top-down only.** No placement the search found reaches every keypoint, even on this zone. The best one reaches the left sleeve tip on 6.7% of the samples and `hem2` on none, as the frontier found (section 3.8).
- **With the scoop.** The best placement differs from `from_above`'s only in the left base's yaw (+5°).
- **The map rule.** On the eroded maps the search's `from_above` placement reaches the back collar on 99.2% of the samples, so the map rule fails it. On the full maps it reaches everything, and the IK confirms it. `with_scoop` passes the map rule (eroded 100%).
- **Default orientation** (both bases at y ≤ −0.15 m in the zone frame, on the hem side of the shirt centre, collar away from the arms; reach maps only, not verified with exact IK). Since this run the refinement keeps the rule too (correction below). Every policy's best pair ends on the boundary, both bases at y = −0.15 m, about 9.5 cm further toward the hem than the chosen placement:

  | Policy | Bases: x, y (m), yaw (°), zone frame | Worst Gate A item, full maps | Worst keypoint, full maps | `hem2`, full maps | Worst core side pair, full maps |
  | --- | --- | --- | --- | --- | --- |
  | `from_above` | [−0.36, −0.15, 105]; [0.36, −0.15, −60] | back collar 25.3% | back collar 25.3% | 53.1% | 17.9% |
  | `with_scoop` | [−0.36, −0.15, 105]; [0.36, −0.15, −60] | `hem2` 53.1% | back collar 75.7% | 53.1% | 17.9% |
  | `top_down` | [−0.36, −0.15, 105]; [0.35, −0.15, −75] | 0% (both shoulders, both collar points, `hem2`) | 0% | 0% | 0% |

  These rows are reach-map values, not exact IK. The PR #11 reviewer's looser independent IK check (not a registered run) gave slightly higher upper bounds, back collar 26.4% and `hem2` places 55.2%, so read them as about 25% and 53–55%. The conclusion does not change.

  So the flanking layout stays, with the collar at +0.8° from +y. It reaches every Gate A item on the full maps and by exact IK. With both bases on the hem side, no policy's best placement reaches its worst Gate A item on more than 53.1% of the samples. In the flanking frame "away from the arms" has no meaning, as section 3.5 says.

  The rule is weak. y ≤ −0.15 m still lets the bases stand beside the lower body; the hem line is at y = −0.26 m. A stricter rule, with the bases past the hem, was not run.

  *Correction (2 Dec 2026, review of PR #11).* Run `20261202-100023-A-arm-placement` reported this comparison under the same label: worst keypoint 99.2% (`from_above`), 100% (`with_scoop`) and 0% (`top_down`); `hem2` 100%, 100% and 0%; worst core side pair 88.8%, 88.8% and 0%.
  - **Why those rows were wrong.** The search's refinement did not keep the hem-side rule then. Every row ended with both bases at y = −0.08 m: beside the body, 2.5 cm from the chosen placement's y = −0.055 m, and a pair `study.layout_kind` itself classifies as flanking. They were no default-orientation result. That run's conclusion, the same as above, rested on them; the conclusion now rests on this run's rows.
  - **The fix.** The refinement now keeps the rule (`study.on_hem_side`; test `test_the_default_orientation_search_keeps_both_bases_on_the_hem_side`). This run's rows replace those.
  - **Candidate poses.** The rule now allows 1e-9 m of float error, so the grid's y = −0.15 m poses count as on the hem side: 23,761 candidate poses instead of 22,937.

### 4.7 Drawing and template

`python -m training.studies.placement.drawing` regenerated `hardware/template/` from the new `placement.json`, with no PROVISIONAL banner. The files:

- **The dimensioned A3 drawing,** at 1:6. It shows the new zone outline and the ±20 mm centre square, both base footprints with their four Ø5.0 mm mounting holes, the base poses and separation, and the camera keep-out placeholder. The placeholder stays a placeholder until the camera study (spec 5.5).
- **The 1:1 templates:** Letter 29 pages (a portrait cover and 7 × 4 landscape tiles), A4 29 pages (a portrait cover and 7 × 4 landscape tiles).

The labels come from `placement.json`'s zone: "±2 cm and ±7.5°", "±20 mm square". The gate line names decision 020's reading and reports the top-down-only result beside it.

**Scale bar on the rendered pages.** Every page of both PDFs was rasterized at 300 dpi (`pdftoppm`), and the black 100 mm bar was measured in pixels. On all 58 pages the bar measures 100.16 mm (300 dpi: 1 px = 0.085 mm), within 0.25 mm of 100 mm. The tests also check the bar's length in the SVG and that each 10 mm label sits on its tick (`tests/test_placement_drawing.py`).

### 4.8 Not verified (section 4)

- Everything in section 7 applies: kinematics only, no dynamics, cloth, grasp physics, trajectories or hardware.
- **The grid.** Coverage is on the zone's 375-point grid, not on continuous ranges. The pass is thin: the next zone out, ±2 cm / ±10°, failed by one sample at the edge of the 45° pinch's reach (section 3.8). Starts between grid points were not checked.
- **Base-pose error.** Only the published poses were verified. How far a base may be off before a Gate A sample flips is known only as a map margin (section 4.5), not as an exact-IK tolerance.
- **The side folds.** The two readings cover only the hem-corner and shoulder pairs of decision 005's fold plan. Other ways to fold a side were not checked, nor was any search that ranks the side folds.
- **The search.** It is local (section 7). A placement that also covers the side folds may exist.
- **Two-arm checks.** `hem2` and `side2` check the two arms at the picks and at the places, not the motion between them (decision 006).
- **The template.** It has not been printed; its scale is checked on rasterized pages and in the SVG only. The fastener is still UNVERIFIED.
- **The camera.** The keep-out is still a placeholder. The camera study may need the bases moved, and that would re-open this section.

### 4.9 Reproduce

```sh
ROBOT_SIM_DIR=<robot-sim at 0044766> python -m training.studies.placement.study   # ~43 min on the M5 Pro
python -m training.studies.placement.drawing
python figures/placement_reach_maps.py && python figures/placement_coverage.py   # final-coverage.png by default
MUJOCO_GL=cgl python -m training.studies.placement.render --out DIR [--reach runs/<run_id> --policy from_above]
```

## 5. Gate A reachability on spec 1's zone: verdict (history)

The first run's verdict, kept as history; section 4 has the final one.

| Reading | Verdict | Worst item at the best placement |
| --- | --- | --- |
| Spec wording: top-down grasps; the hem fold by both arms at once | **FAIL** | best top-down placement: worst keypoint armpits 9.3%, `hem2` 0% |
| Same, with the hem fold as either both arms at once or the two-stage relay | **FAIL** | `hem_any` 0% |
| Tilted pinches and scoops allowed (not Gate A's wording) | FAIL | worst keypoint 72.0% (sleeve tip), hem fold 0% (both arms at once and the relay) |

The camera part of Gate A belongs to the camera study (spec 5.5).

## 6. Question for Connor (answered: decision 020)

Connor answered on 2 Dec 2026: option 1, with the zone ±2 cm / ±7.5° and youth XS kept ([decision 020](../decisions/020-connor-answers-gate-a.md)). The question as asked:

Gate A's reachability fails for every T-shirt size candidate: with top-down grasps the best placement reaches the worst fold keypoint on 9% of the Tier-1 starts (youth XS). The hem fold (the third fold step, hem to collar, 47–57 cm) is reached on 0% of the starts at every verified placement of a candidate size, with any grasp and under either reading: both arms at once, one corner each (at most 0.3% anywhere in the search), or two stages (the relay; 0% at the search's best placement for every size and policy). Each arm reaches only 0.12–0.34 m top-down (0.53 m with a scoop), and its base cannot stand anywhere the shirt can lie over the ±8 cm / ±20° zone, at any size ×0.9–1.1, plus 2 cm. That keep-out, not reach alone, defeats the hem fold: for one ×0.9 shirt at a fixed pose a base beside the body does reach a hem corner and its collar-line place point (exact IK), but over the zone no legal base does so top-down on any start, and with tilted pinches and the scoop the best pair of bases does both corners at once on at most 1.9% of the starts (reach maps). Top-down grasps never pass, at any size or zone tried, so every way through also changes Gate A's "top-down grasp" wording. With pinches tilted down to 45° (`from_above`), two changes pass: (a) the Tier-1 zone cut from ±8 cm / ±20° to about ±2 cm / ±5–7.5° (exact IK: every keypoint and the hem fold with both arms at once on all 375 samples, at ±2 cm / ±5° and at ±2 cm / ±7.5°; with the scoop the maps also pass ±3 cm / ±5°, not verified), which keeps Gate A's both-arms reading of the hem fold; or (b) a shirt about half the smallest candidate (33 × 26 cm flat, chest about 20 cm), and only with the hem fold read as the two-stage relay as well (exact IK: keypoints and the relay 100%, both arms at once 1.3%). Which do you want:

1. **Shrink the Tier-1 zone**, to one inside the measured frontier (section 3.8, run `20261202-015648-A-placement-frontier`: youth XS, zones ±2–6 cm × ±5–15°, the study's search and pass rule). With pinches tilted down to 45°, ±2 cm / ±5° passes on the maps and with exact IK. ±2 cm / ±7.5° also passes with exact IK, although the conservative map rule fails it. ±3 cm / ±5° fails with exact IK (back collar on 98.1% of the samples). ±2 cm / ±10° fails with exact IK by one sample (back collar on 374 of 375), although the full maps cover every keypoint and the hem fold there (section 3.8, run `20261202-042603-A-placement-frontier-ik`). With the scoop as well, the maps also pass ±3 cm / ±5° (not verified). At ±4 cm / ±10° with the scoop, the maps reach the worst keypoint on 98.9% and the hem fold as the relay on 92.5%, but both arms at once on at most 84.5% for any pair of bases (section 3.9). With pinches no flatter than 60°, or top-down only, no zone on the grid passes, down to ±2 cm / ±5°: the hem fold with both arms is 0% in every zone at the search's placements, and top-down it is 0 for every pair of legal bases at ±2 cm / ±5° as well. Which zone, if any?
2. **A much smaller shirt**: about 33 × 26 cm flat (×0.5 of youth XS, chest about 20 cm). It passes only with pinches tilted down to 45° (`from_above`) and with the hem fold done in two stages (the relay), so it changes both parts of Gate A as this study reads them: the "top-down grasp", and the hem fold "reachable by both arms", which the verdict reads as both arms at once. Verified with exact IK (section 3.6): every keypoint and the relay on 100% of the samples, both arms at once on 1.3%. Top-down this shirt reaches its worst keypoint on 77.6% and the hem fold either way on 0.3% (maps); pinches no flatter than 60° were not tried at this size. Every candidate is bigger: youth XS is already the smallest, the "XS (youth 2–4)" row of Gildan's 5000B chart (decision 005). The smallest size on the one smaller chart fetched is bigger too: Gildan 5100P 2T (chest 11 in = 27.9 cm, body length 15 in), about ×0.7 of youth XS, and ×0.7 fails every reading on the frozen zone (section 3.8). What size or age label a 33 × 26 cm shirt would carry is UNVERIFIED (no chart for it was fetched), and it may not be "a kids' or adult S T-shirt" as spec 12 asks.
3. **Accept** tilted pinches, scoops and a two-stage hem fold as meeting Gate A with a lower keypoint bar. At the provisional placement this still leaves the hem fold undone: the third fold step (hem to collar) is reached on 0 of 375 verified starts under either reading, both arms at once or the relay, with any grasp (section 3.3). The relay was not bounded over every pair of bases as `hem2` was (section 3.9), but it is 0% at the search's best placement for every size and policy in the frozen zone (section 3.2) and reaches only 3.5% (full maps) at ±6 cm / ±15° with the scoop, the largest zone on the frontier grid (section 3.8). So this option also means accepting, or dropping, a hem fold the arms cannot do, and that puts S1 at risk: after the two side folds the strip has the target rectangle's width and twice its length (decision 005), so a strip left unfolded overlaps the target with an IoU of about 0.5 for ideal rectangles, below S1's 0.70.
4. **Keep the spec**, record Gate A's reachability as failed, and carry on with the provisional placement. As in (3), its hem fold is reached on 0 of 375 verified starts under either reading with any grasp, so S1 is at risk.

## 7. Not verified

- Everything here is kinematic: IK, joint limits and collision geometry. No dynamics, servo torque, cloth or grasp physics ran, so a "reached" target is not a successful grasp. With the current gripper a top-down pinch keeps its fingertips 5 mm above the table and cannot take a flat single layer, and the scoop rows are kinematic reach only (decision 006); Phase C's gripper replaces the TCP, the fin and every number here.
- Arm–arm checks cover each arm against the other's park pose and the two arms at the hem fold's picks and places, not the trajectories between them (the executor's job, decision 006).
- The reach maps sample yaw every 15° and azimuth every 5°; the verification solves only the yaws the map marks reachable nearby. The seeded exhaustive check found no reachable target among the skipped ones, but it covers 2% of them.
- Coverage is measured on a 375-point grid over the Tier-1 distribution (the 16 corners included), not on continuous ranges.
- The hypothetical rows (smaller shirts, smaller zones) are map results; only the least relaxed passing rows are verified with exact IK.
- The search is a local search (coordinate descent from 24 seeds, then local refinement); a better placement may exist. The keypoint numbers depend on it. The hem-fold bound of section 3.9 does not: it takes the best legal base pose (one arm) and the best pair (both arms) on a 1 cm × 5° grid, on the reach maps. (Corrected after review: the geometric hem-fold argument this line first pointed to was wrong.)
- The mounting holes come from the base STL; whether the real base is screwed down, and with what, is UNVERIFIED. The template has not been printed, so its 1:1 scale is checked only in the PDF (tests).
- The camera keep-out is a placeholder; the camera study may move the bases.
- Nothing ran in Simulo or on hardware.

## 8. Reproduce

At the first run's commit (`git checkout run/20261201-233049-A-arm-placement`); at today's code the study runs decision 020's zone (section 4.9).

```sh
python -m training.studies.placement.study          # ~1 h on the M5 Pro: maps, search, verification; writes runs/<id>/, models/rig/placement.json, a registry line
python -m training.studies.placement.drawing        # hardware/template/ from placement.json
python figures/placement_reach_maps.py && python figures/placement_sizes.py && python figures/placement_coverage.py
MUJOCO_GL=cgl python -m training.studies.placement.render --out DIR [--reach runs/<id> --policy with_scoop]
```

