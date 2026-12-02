# 007 — Arm placement, target shirt size and the 1:1 template

- **Date:** 2026-12-01
- **Phase:** A (spec 5.4; Gate A's reachability check)
- **Status:** Proposed, **provisional**. Gate A's reachability check fails as worded for every size candidate and every placement the study found, so the study stops to ask Connor (below). The placement in `models/rig/placement.json` and the template are the study's best answer under today's constraints, not an accepted rig.
- **Made in Connor's place:** yes, provisionally: the size, the base poses, the objective and every reading listed under Options. Connor's answer to the stop question decides the final placement.
- **Commits / runs:** PR `studies/placement`; code in `training/studies/placement/`; run `20261201-233049-A-arm-placement` (code at `e280b21`, tag `run/20261201-233049-A-arm-placement`); Gate A zone frontier run `20261202-015648-A-placement-frontier` (code at `aa9e2dc`, tag `run/20261202-015648-A-placement-frontier`); report [`docs/studies/placement.md`](../studies/placement.md).

## Context

Spec 2: "The arms and the shirt share one flat surface … Base positions are free and chosen in Phase A, and Connor reproduces them with a printed paper template." Spec 5.4: "Choose base positions on the flat surface by reachability over the fold keypoints of the target shirt sizes in the Tier-1 placement zone. Output a placement drawing and a 1:1 printable template." Gate A: "The reachability report shows every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms, and the camera covering the placement zone with both arms parked." (The camera part belongs to the camera study, spec 5.5.) Spec 12: "a kids' or adult S T-shirt whose flat size fits the reach study". Spec 1: "front up, in the orientation the placement study picks (default: collar away from the arms)", position ±8 cm and yaw ±20°.

Decision 006 already found that one arm's top-down reach is a ring 0.12–0.34 m from its pan axis, limited by the wrist_flex planning limit, while decision 005's Tier-1 zones are 1.0–1.2 m wide. Decision 006 asked this study to treat Gate A's top-down requirement as at risk and to stop and ask if no placement meets it.

## Options

**What counts as reachable** (each tried with B2's frozen IK, decision 006, and its collision checks):
1. **Top-down only** (`top_down`): picks top-down at the lowest robust TCP height (16.5 mm), places top-down at 30 mm. This is Gate A's wording.
2. **From above** (`from_above`): also pinches tilted 75°, 60° and 45° below horizontal, fin 5.5 mm above the table (the same table rule as top-down).
3. **With scoop** (`with_scoop`): also decision 006's 30° scoop for picks, fin 1 mm into the table.

**Reading of "the hem fold reachable by both arms":**
1. **Both arms at once (`hem2`, used for the verdict):** one arm picks one bottom corner of the side-folded strip and lays it on the collar line, the other arm does the other corner, at the same time, clear of each other.
2. **Each hem corner by each arm** (the literal reading of the work item): reported, never needed for a fold.
3. **Relay (`hem_relay`):** per corner, one arm lifts the corner to the hem fold line (y = 0), then an arm (possibly the other) takes that edge point to the collar line. Reported, and ranked as `hem_any` = `hem2` or relay, because the hem pick and its place point are a body length (47–78 cm) apart, which no single arm spans with its base off the shirt.

**Where a base may stand:** (a) outside the Tier-1 zone's convex hull; (b) outside every table point the shirt can cover over the Tier-1 distribution, plus 2 cm (chosen: it is the physical rule "never on the shirt", and it lets a base use the notch beside the body below the sleeve when the zone leaves one free); bases at least 23.2 cm apart (their circumscribed circles clear by 2 cm).

**Objective:** (a) bare feasibility; (b) coverage ranked leximin on conservative (eroded) maps, worst case first (chosen). The ranked groups, in order: the ten fold keypoints; `hem_any`; the four core side-fold pairs (each side's hem corner and shoulder, picked and placed by one arm); then the total. Items that (almost) no placement reaches (`hem2`, the sleeve-tip pairs) are reported but rank only through the total, because a single leximin would sit at 0 for every placement or chase a sliver of them.

**Size:** the eight candidates of decision 005 (Gildan 5000 S and Bella+Canvas 3001 S have identical geometry, so seven searches). Rule: the largest size that passes Gate A strictly (top-down); else the largest that passes with the relay reading; else the least relaxed policy under which some size passes, largest size; else (`rule 4`) the best ranking under `with_scoop`.

**Orientation:** free. Base positions anywhere around the shirt cover every shirt orientation, so the search picks it; a constrained search with both bases on the hem side (spec 1's default, collar away from the arms) is reported for comparison.

**Template:** tiled on US Letter and A4 with 10 mm unprinted margins and 20 mm overlap bands, a cut edge on the left and top of each page, registration crosses every 100 mm labelled with their table coordinates, a 100 mm scale bar on every page, and an assembly map on page 1.

## Evidence

All numbers are from run `20261201-233049-A-arm-placement`; the report [`docs/studies/placement.md`](../studies/placement.md) has the full tables and figures.

**One arm's reach** (reach maps; any azimuth and yaw; base frame):

| Family | Reach | Azimuth reachable at 0.25 m |
| --- | --- | --- |
| top-down pick (TCP 16.5 mm) | 0.12–0.34 m | 245° of 360° (the pan limits) |
| top-down place (TCP 30 mm) | 0.13–0.33 m | 245° |
| pinch tilted 75° / 60° / 45° | 0.12–0.40 / 0.13–0.45 / 0.13–0.50 m | 260° / 280° / 295° |
| scoop 30° | 0.15–0.53 m | 310° |

The top-down row reproduces decision 006's reach profile (run `20261201-211006-A-ik-reach-profile`).

**Why top-down cannot pass.** The ten fold keypoints of the smallest candidate (Gildan 5000B youth XS: flat 67 × 52 cm at ×1.0) spread over about 1.1 × 1.0 m across the Tier-1 zone, on all four sides of the shirt (sleeve tips at the sides, hem corners at one end, shoulders and collar at the other). Each arm reaches a 0.12–0.34 m ring, and its base may not stand where the shirt can lie. The best two-arm placement the search found for each size reaches its worst keypoint on 1–8% of the samples (maps); for youth XS the exact-IK check of the best top-down placement gives **9.3% for the worst keypoint (the armpits)**. Even a shirt half that size (×0.5, 33 × 26 cm) reaches only 78% top-down, and with the zone shrunk to a single pose (±0 cm, ±0°) the search still finds no top-down placement that reaches every keypoint of the ×0.9–1.1 sizes.

**Why the hem fold with both arms (almost) never works.** Each bottom corner of the side-folded strip is picked at the hem (y = −L/2) and placed on the collar line (y = +L/2) at the same x = ±W/4, so one arm must reach two points L = 47–57 cm apart (youth XS, ×0.9–1.1). A base that reaches both must stand in the lens where the two reach discs overlap, centred on the corner's mid-length point (x = ±W/4, y = 0). With the top-down place reach of 0.33 m that lens is at most 0.23 m wide on each side of that point (at ×0.9; 0.16 m at ×1.1), which is on the shirt. With the 45° pinch (0.50 m) it reaches about 0.44 m out, and on almost every sample the swept sleeves (±8 cm, ±20°, ×1.1), the 2 cm clearance and the base's own footprint fill it. On the maps, `hem2` reaches at most 0.3% of the samples for any size, policy and placement the search evaluated on the frozen zone, and 0% at every verified placement; each hem corner reached by each arm (the work item's literal reading) is 0% at every verified placement. The two-stage relay is also 0% at the chosen placement.

**The chosen size and placement** (rule 4: no size passes under any policy; youth XS ranks best under `with_scoop`). Exact IK and collision checks on all 375 samples, both arms, the other arm parked:

| At the chosen placement | top-down only | + tilted pinches | + scoop (chosen policy) |
| --- | --- | --- | --- |
| Worst keypoint | sleeve tip left 6.9% | sleeve tip left 56.8% | sleeve tip right 72.0% |
| Collar (front, back) | 60.8%, 83.7% | 100%, 100% | 100%, 100% |
| Worst core side-fold pair | 13.1% | 63.7% | 74.9% |
| Hem fold: both arms / relay | 0% / 0% | 0% / 0% | 0% / 0% |

- Converged errors: position p50 0.14 mm, max 0.50 mm; orientation p50 1.4 mrad, max 5.0 mrad.
- Margins over every accepted solution: smallest weighted-Jacobian singular value p50 0.027 m/rad, worst 0.0003 m/rad (near a singularity); joint-limit margin p50 0.31 rad, worst 0 (a joint pinned at its planning limit). Every keypoint except the collar has a worst-case reach margin of 0 (some sample sits on the edge of the reachable region); the collar keeps 39 mm (back) and 86 mm (front).
- Clearances: arm–arm ≥ 369 mm with the other arm parked; table ≥ 5.1 mm except the scoop fin (≥ −1.1 mm).
- The maps were never pessimistic: of 366 map-skipped targets solved exhaustively (2%, seeded), none was reachable. They were optimistic for 488 of 15,408 attempted targets, which the IK then failed; the coverage numbers above count only the IK's verdict.

**Orientation.** The search puts the arms on opposite ends of the shirt, one past the hem and one past the collar (1.03 m apart), facing each other; in the canonical frame the bases sit on the x axis and the collar points along it (`layout: flanking`, collar yaw −78° from +y). With both bases on the hem side (spec 1's default, collar away from the arms), the best `with_scoop` placement reaches its worst keypoint on 24.0% (maps) against 71% for the flanking layout, so the default orientation is clearly worse.

**What would pass** (reach maps, eroded; not verified unless marked):

| Change | Policy | Worst keypoint | Hem fold (either way) |
| --- | --- | --- | --- |
| Tier-1 zone ±4 cm, ±10° (youth XS) | with_scoop | 98.9% | 92.5% |
| Tier-1 zone ±2 cm, ±5° (youth XS) | from_above | 100% | 100%, both arms at once (verified: Gate A passes in full) |
| Shirt ×0.6 of youth XS (40 × 31 cm) | from_above | 100% | 96.0% (relay) |
| Shirt ×0.5 of youth XS (33 × 26 cm) | from_above | 100% | 100% (verified: 100% as the relay, 1.3% with both arms at once) |
| Any of the above | top_down | ≤ 78% | ≤ 0.3% |

Verified with exact IK on all 375 samples of their zone: shirt scaled x0.5 (from_above): worst keypoint 100.0%, hem fold both arms 1.3%, either way 100.0%; Tier-1 zone +-2 cm, +-5 deg (from_above): worst keypoint 100.0%, hem fold both arms 100.0%, either way 100.0%.

**Base footprint and holes** (from `left_Base.STL`; the right base is byte-identical): bottom face 138.6 × 111.6 mm (the controller-cover slot overhangs to 126.6 mm in plan); 4 × Ø5.0 mm through the 15.1 mm bottom plate at (±40.1, −14.4) and (±40.1, +45.6) mm in the base frame (an 80.2 × 60.0 mm pattern), three of them with a Ø9.7 mm recess on top. The upstream AM-ARM documents do not say how the base is fixed, so the fastener is UNVERIFIED.

**Priors and assumptions.** Place height 30 mm (a prior); tilted pinches keep the fin 5.5 mm up (decision 006's table rule); park pose: the most compact collision-free pose of 4,096 Halton samples (farthest collision-box corner 0.110 m from the pan axis, top 0.62 m up); shape ratios of the shirt are decision 005's UNVERIFIED tech-pack priors.

## Decision

Gate A's reachability check **FAILS** as worded: with top-down grasps no placement the study found reaches every Tier-1 keypoint (best: 9.3% for the worst keypoint, youth XS, verified), and the hem fold with both arms is reached on 0% of the samples at every verified placement (at most 0.3% for any placement the search evaluated, on the maps). Following decision 006's instruction, the study stops and asks Connor (question below).

Until he answers, `models/rig/placement.json` and the template carry the study's provisional answer: the Gildan 5000B youth XS shirt (flat 67 × 52 cm, the smallest candidate and the best-ranked), the left base at (−0.528, +0.084) m with yaw +86.7° and the right base at (+0.503, +0.084) m with yaw −48.3°, 1.03 m apart, the shirt between them with its hem toward one arm and its collar toward the other. Under the most permissive grasps (tilted pinches and scoops) it reaches every keypoint on at least 72% of the Tier-1 samples and the collar on all of them, which is the best worst case the search found. Every page of the template is marked PROVISIONAL.

**Question for Connor.** Gate A's reachability fails for every T-shirt size candidate: with top-down grasps the best placement reaches the worst fold keypoint on 9% of the Tier-1 starts (youth XS), and the hem fold (hem to collar, 47–57 cm, one corner per arm) on 0% at every verified placement with any grasp (at most 0.3% anywhere in the search), because each arm only reaches 0.12–0.34 m top-down (0.53 m with a scoop) and its base cannot stand on the shirt. On the reach maps everything passes only with (a) the Tier-1 zone cut from ±8 cm / ±20° to ±2 cm / ±5° and pinches tilted down to 45° allowed (verified with exact IK: every keypoint and the hem fold with both arms on all 375 samples), or (b) a shirt about half the smallest candidate (≈ 33 × 26 cm), with the hem fold done in two stages (verified: keypoints and the relay 100%, both arms at once 1.3%). Top-down grasps never pass. Which do you want: (1) shrink the Tier-1 zone, to one inside the measured frontier (report section 3.8, run `20261202-015648-A-placement-frontier`: youth XS, zones ±2–6 cm × ±5–15°, the study's search and pass rule). With pinches tilted down to 45°, ±2 cm / ±5° passes on the maps and with exact IK. ±2 cm / ±7.5° also passes with exact IK, although the conservative map rule fails it. ±3 cm / ±5° fails with exact IK (back collar on 98.1% of the samples). With the scoop as well, the maps also pass ±3 cm / ±5° (not verified). With pinches no flatter than 60°, or top-down only, no zone on the grid passes, down to ±2 cm / ±5°: the hem fold with both arms is 0% in every zone. Which zone, if any? (2) a smaller (toddler-size) shirt: Gildan's smallest toddler size (5100P 2T: chest 11 in, body length 15 in, about ×0.7 of youth XS) is larger than the ×0.5 and ×0.6 rows above, so no size on that chart matches them, and ×0.7 fails every reading on the frozen zone (report 3.8); (3) accept tilted pinches, scoops and a two-stage hem fold as meeting Gate A with a lower keypoint bar; or (4) keep the spec, record Gate A's reachability as failed, and carry on with the provisional placement?

## What would reverse it

- **Connor's answer** to the question above: a smaller zone or shirt, or a different reading of Gate A, re-runs this study (`python -m training.studies.placement.study`, about an hour on the M5 Pro) and replaces `placement.json` and the template.
- **A new gripper (Phase C).** Its TCP, fingertip and wedge change every family's reach and the table rule; re-run the maps.
- **Measured shirts** (hardware phase) replace the size priors and shape ratios of decision 005.
- **Refined joint limits.** The top-down reach is set by the wrist_flex planning limit (decision 006); a hardware-phase refit that moves it changes the top-down ring.
- **The camera study (spec 5.5)** replaces the camera keep-out placeholder and may need the bases moved to keep its view clear.
- **Arm–arm checks during motion.** This study checks the two arms at the hem fold's picks and places and each arm against the other's park pose, not whole trajectories; the executor's trajectory checks (decision 006) may rule out some reported reaches.
