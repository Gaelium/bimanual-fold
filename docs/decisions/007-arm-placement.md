# 007 — Arm placement, target shirt size and the 1:1 template

- **Date:** 2026-12-01
- **Phase:** A (spec 5.4; Gate A's reachability check)
- **Status:** **Accepted (2 Dec 2026): the final placement on decision 020's zone; Gate A's reachability check passes with exact IK** (run `20261202-112528-A-arm-placement`; "Final placement" at the end). Earlier statuses, kept: "Decided by Connor: option 1 ([decision 020](020-connor-answers-gate-a.md)); final placement pending the re-run on the new zone" (2 Dec 2026, after his answer), and before it "Open: Gate A reachability FAIL, awaiting Connor. Proposed, provisional." The sections from Context to "Connor's answer" are the first run's, on spec 1's ±8 cm / ±20° zone; their numbers are unchanged.
- **Made in Connor's place:** the first run's size, base poses, objective and every reading listed under Options were made provisionally in his place. Connor's answer (2 Dec 2026, decision 020) then fixed the zone, the shirt (youth XS), Gate A's reading and, made in his place, the 2 cm keep-out. The final base poses and the re-run's choices listed under "Final placement" are made in Connor's place.
- **Commits / runs:** PR `studies/placement`; code in `training/studies/placement/`; run `20261201-233049-A-arm-placement` (code at `e280b21`, tag `run/20261201-233049-A-arm-placement`); Gate A zone frontier run `20261202-015648-A-placement-frontier` (code at `aa9e2dc`, tag `run/20261202-015648-A-placement-frontier`); post-hoc checks after review: runs `20261202-024155-A-placement-checks` (code at `57f1335`) and `20261202-025336-A-placement-hem2-bound` (code at `ffc153f`), superseded by `20261202-033609-A-placement-hem2-bound` (code at `67de892`: a coverage row may also pair with itself when two far-apart legal poses share it; every number unchanged); exact IK on the frontier's ±2 cm / ±10° zone after review: run `20261202-042603-A-placement-frontier-ik` (code at `06501e8`); the final placement on decision 020's zone: PR `studies/placement-final`, run `20261202-112528-A-arm-placement` (code at `9c4dcc0`), which supersedes `20261202-100023-A-arm-placement` (code at `033b16c`; its default-orientation rows had left the hem side, every other number reproduced exactly), which superseded `20261202-090309-A-arm-placement` (code at `494f5d8`, same numbers, marked dirty); same-named `run/` tags; report [`docs/studies/placement.md`](../studies/placement.md).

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
3. **Relay (`hem_relay`):** per corner, one arm lifts the corner to the hem fold line (y = 0), then an arm (possibly the other) takes that edge point to the collar line. Reported, and ranked as `hem_any` = `hem2` or relay, because the hem pick and its place point are a body length (47–78 cm over the candidates) apart: one arm doing a whole corner must stand in the narrow lens that reaches both, and over the Tier-1 zone the base keep-out closes that lens top-down and leaves little of it with tilted grasps (Evidence).

**Where a base may stand:** (a) outside the Tier-1 zone's convex hull; (b) outside every table point the shirt can cover over the Tier-1 distribution, plus 2 cm (chosen: it is the physical rule "never on the shirt", and it lets a base use the notch beside the body below the sleeve when the zone leaves one free); pan axes at least 19.2 cm apart (their circumscribed circles about the pan axis, radius 86.0 mm, the plan hull's farthest point from the STL, clear by 2 cm; `min_base_centre_distance_m` 0.1919 in `placement.json`).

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

Spec 2's "52 cm reach" is the stretched arm's reach, not the top-down reach at table height (0.12–0.34 m). Upstream AM-ARM's [README](https://github.com/liyiteng/AM-ARM) gives the figure ("6+1 DoF, 1 kg payload, 52 cm reach") without defining it. A scratch forward-kinematics check (not a registry run) puts the TCP up to 0.517 m from the shoulder-lift joint over 200,000 random joint vectors within the planning limits, and a bounded optimisation started from the 20 farthest of them gives 0.5174 m. At table height the study measures 0.12–0.34 m top-down, up to 0.50 m with the 45° pinch and up to 0.53 m with the scoop, from the pan axis (report section 3.1).

**Why top-down cannot pass.** The ten fold keypoints of the smallest candidate (Gildan 5000B youth XS: flat 67 × 52 cm at ×1.0) spread over about 1.1 × 1.0 m across the Tier-1 zone, on all four sides of the shirt (sleeve tips at the sides, hem corners at one end, shoulders and collar at the other). Each arm reaches a 0.12–0.34 m ring, and its base may not stand where the shirt can lie. The best two-arm placement the search found for each size reaches its worst keypoint on 1–8% of the samples (maps); for youth XS the exact-IK check of the best top-down placement gives **9.3% for the worst keypoint (the armpits)**. Even a shirt half that size (×0.5, 33 × 26 cm) reaches only 78% top-down, and with the zone shrunk to a single pose (±0 cm, ±0°) the search still finds no top-down placement that reaches every keypoint of the ×0.9–1.1 sizes.

**Why the hem fold with both arms fails** (corrected after review; runs `20261202-024155-A-placement-checks` and `20261202-033609-A-placement-hem2-bound`, report section 3.9). Each bottom corner of the side-folded strip is picked at the hem (y = −L/2) and placed on the collar line (y = +L/2) at the same x = ±W/4. One arm doing one corner must reach two points L = 47–57 cm apart (youth XS, ×0.9–1.1), so its base stands in the lens where the two reach discs overlap, around the corner's mid-length point (±W/4, 0). With the top-down place reach of 0.33 m the lens extends at most 0.23 m to either side of that point at ×0.9, and 0.16 m at ×1.1.

- **Reach alone does not close the lens.** At ×0.9 and ×1.0 the lens reaches past the side of the body, below the sleeve, off the shirt. Example: one ×0.9 shirt at a fixed pose, the base's pan axis at (0.30, 0) m in the shirt frame, yaw −160°. The base clears the shirt by 33 mm, and exact IK (decision 006's IK and collision checks) solves both the top-down pick at the hem corner and the top-down place on the collar line, each at r = 0.314 m. At ×1.1 the shirt, its 2 cm clearance and the base's footprint cover the lens.
- **The base keep-out closes it top-down.** A base must stay off every point the shirt can cover over the Tier-1 zone at every size (×0.9–1.1), plus 2 cm. The best legal base for one corner (1 cm × 5° grid of base poses, full reach maps) reaches that corner's top-down pick and place on this many of the 125 samples of each size:

| Zone | Keep-out: that size only, swept over the zone | Keep-out: every size, swept (the study's rule) |
| --- | --- | --- |
| one pose | ×0.9: 125; ×1.0: 125; ×1.1: 0 | ×0.9: 125; ×1.0: 0; ×1.1: 0 |
| ±2 cm, ±5° | ×0.9: 27; ×1.0: 1; ×1.1: 0 | ×0.9: 2 (0 on the eroded maps); ×1.0, ×1.1: 0 |
| ±4 cm, ±10° | ×0.9: 4; ×1.0, ×1.1: 0 | 0 |
| ±8 cm, ±20° (frozen) | 0 | 0 |

So with top-down grasps the hem fold with both arms is 0% for every pair of legal bases in the frozen zone, not only at the placements the search found, and it stays 0 at ±2 cm / ±5°. At a single pose it is reachable for the ×0.9 samples only.
- **With tilted pinches and the scoop the keep-out leaves a little of the lens.** The 45° pinch places out to 0.50 m. On the frozen zone the best legal base still reaches one corner's pick and place on 37, 33 and 26 of the 125 samples of size ×0.9, ×1.0 and ×1.1 (`from_above`, full maps; 41, 37 and 30 with the scoop). It does so only for starts shifted or turned toward that arm, and the other corner needs the opposite. The best pair of legal bases for the hem fold with both arms alone, ignoring every other item, covers 4 of the 375 samples (1.1%; 7, 1.9%, with the scoop; full maps). At ±4 cm / ±10° that bound is 311 of 375 (82.9%; 84.5% with the scoop), and at ±2 cm / ±5° it is 375.
- **At the search's placements.** On the maps, `hem2` reaches at most 0.3% of the samples for any size, policy and placement the search evaluated on the frozen zone, and 0% at every verified placement. Each hem corner reached by each arm (the work item's literal reading) is 0% at every verified placement. The two-stage relay is also 0% at the chosen placement. The search ranks the keypoints first, so at ±4 cm / ±10° its placements reach 0% `hem2` although a pair of bases beside the body could reach 83% (the keypoints would then suffer; not measured).

**The chosen size and placement** (rule 4: no size passes under any policy; youth XS ranks best under `with_scoop`). Exact IK and collision checks on all 375 samples, both arms, the other arm parked:

| At the chosen placement | top-down only | + tilted pinches | + scoop (chosen policy) |
| --- | --- | --- | --- |
| Worst keypoint | sleeve tip left 6.9% | sleeve tip left 56.8% | sleeve tip right 72.0% |
| Collar (front, back) | 60.8%, 83.7% | 100%, 100% | 100%, 100% |
| Worst core side-fold pair | 13.1% | 63.7% | 74.9% |
| Hem fold: both arms / relay | 0% / 0% | 0% / 0% | 0% / 0% |

- Converged errors: position p50 0.14 mm, max 0.50 mm; orientation p50 1.4 mrad, max 5.0 mrad.
- Margins over every accepted solution: smallest weighted-Jacobian singular value p50 0.027 m/rad, worst 0.0003 m/rad (near a singularity); joint-limit margin p50 0.31 rad, worst 0 (a joint pinned at its planning limit). Every keypoint except the collar has a worst-case reach margin of 0 (some sample sits on the edge of the reachable region); the collar keeps 39 mm (back) and 86 mm (front).
- Clearances: arm–arm ≥ 368.6 mm with the other arm parked; table ≥ 5.1 mm except the scoop fin (≥ −1.1 mm).
- The maps were never pessimistic: of 366 map-skipped targets solved exhaustively (2%, seeded), none was reachable. They were optimistic for 488 of 15,408 attempted targets, which the IK then failed; the coverage numbers above count only the IK's verdict.

**Orientation.** The search puts the arms on opposite ends of the shirt, one past the hem and one past the collar (1.03 m apart), facing each other; in the canonical frame the bases sit on the x axis and the collar points along it (`layout: flanking`, collar yaw −78° from +y). With both bases on the hem side (spec 1's default, collar away from the arms), the best `with_scoop` placement reaches its worst keypoint on 24.0% (maps) against 71% for the flanking layout, so the default orientation is clearly worse. *(Correction, 2 Dec 2026, review of PR #11: the search's refinement did not keep the hem-side rule, and this row's left base ended at y = −0.14 m, so it is no default-orientation result; 11 of report 3.5's 21 rows have the same fault. The orientation now rests on the comparison re-run on decision 020's zone, under "Final placement".)*

**What would pass** (reach maps, eroded; not verified unless marked):

| Change | Policy | Worst keypoint | Hem fold (either way) |
| --- | --- | --- | --- |
| Tier-1 zone ±4 cm, ±10° (youth XS) | with_scoop | 98.9% | 92.5% |
| Tier-1 zone ±2 cm, ±5° (youth XS) | from_above | 100% | 100%, both arms at once (verified: Gate A passes in full) |
| Shirt ×0.6 of youth XS (40 × 31 cm) | from_above | 100% | 96.0% (relay) |
| Shirt ×0.5 of youth XS (33 × 26 cm) | from_above | 100% | 100% (verified: 100% as the relay, 1.3% with both arms at once) |
| Any of the above | top_down | ≤ 78% | ≤ 0.3% |

Verified with exact IK on all 375 samples of their zone: shirt scaled x0.5 (from_above): worst keypoint 100.0%, hem fold both arms 1.3%, either way 100.0%; Tier-1 zone +-2 cm, +-5 deg (from_above): worst keypoint 100.0%, hem fold both arms 100.0%, either way 100.0%.

**Published poses are rounded.** `placement.json`, `result.json` and the template give the base poses to 0.1 mm and 0.001°; the study verified the unrounded poses. Re-verified at the published poses (`with_scoop`, all 375 samples, run `20261202-024155-A-placement-checks`), the worst keypoint (sleeve tip right 72.0%), the collar (100%) and the hem fold (0%) are unchanged. Two items lose one sample: `kp:sleeve_tip_left` 284 of 375 (75.7%) instead of 285 (76.0%), and `pair:left_side:sleeve_tip_left` 229 (61.1%) instead of 230 (61.3%). The sample that flips (sample 218, right arm, a scoop at r = 0.537 m) solves only at the unrounded pose. Every keypoint except the collar has a worst-case reach margin of 0, so samples at the edge of reach can flip at the template's accuracy.

**Two Tier-1 squares.** The frozen distribution's ±8 cm square lies along the zone frame's axes, which decision 005 ties to the arms; for this flanking layout that is the canonical frame above (+x from the left base to the right base), and that is the square the verification, `placement.json` and the template use. The search built its keep-out and coverage with the square along the shirt's own axes (nominal yaw 0, before the canonical rotation). The shirt lies at −78.3° in the canonical frame, so the two squares differ by 11.7° (a square repeats every 90°). Both bases clear the shirt by at least 2 cm under either square: under the canonical square by 23.1 mm (right base) and 39.5 mm (left), under the shirt-aligned square by 25.5 mm and 25.9 mm (exact polygon distance, yaw sampled every 0.1°; run `20261202-024155-A-placement-checks`). Every exact-IK coverage number in this record uses the canonical square; the search's map numbers use the shirt-aligned one. A search in the canonical frame was not run.

**Base footprint and holes** (from `left_Base.STL`; the right base is byte-identical): bottom face 138.6 × 111.6 mm (the controller-cover slot overhangs to 126.6 mm in plan); 4 × Ø5.0 mm through the 15.1 mm bottom plate at (±40.1, −14.4) and (±40.1, +45.6) mm in the base frame (an 80.2 × 60.0 mm pattern), three of them with a Ø9.7 mm recess on top. The upstream AM-ARM documents do not say how the base is fixed, so the fastener is UNVERIFIED.

**Priors and assumptions.** Place height 30 mm (a prior); tilted pinches keep the fin 5.5 mm up (decision 006's table rule); park pose: the most compact collision-free pose of 4,096 Halton samples (farthest collision-box corner 0.110 m from the pan axis, top 0.62 m up); shape ratios of the shirt are decision 005's UNVERIFIED tech-pack priors.

## Decision

*The first run's decision, on spec 1's zone. "Final placement" at the end replaces its placement.*

Gate A's reachability check **FAILS** as worded: with top-down grasps no placement the study found reaches every Tier-1 keypoint (best: 9.3% for the worst keypoint, youth XS, verified), and the hem fold with both arms is reached on 0% of the samples at every verified placement (at most 0.3% for any placement the search evaluated, on the maps). Top-down, no pair of legal bases reaches it on any sample of the frozen zone (reach maps, 1 cm × 5° grid; run `20261202-033609-A-placement-hem2-bound`), so that part of the verdict does not depend on the search. Following decision 006's instruction, the study stops and asks Connor (question below).

Until he answers, `models/rig/placement.json` and the template carry the study's provisional answer: the Gildan 5000B youth XS shirt (flat 67 × 52 cm, the smallest candidate and the best-ranked), the left base at (−0.528, +0.084) m with yaw +86.7° and the right base at (+0.503, +0.084) m with yaw −48.3°, 1.03 m apart, the shirt between them with its hem toward one arm and its collar toward the other. Under the most permissive grasps (tilted pinches and scoops) it reaches every keypoint on at least 72% of the Tier-1 samples and the collar on all of them, which is the best worst case the search found. It reaches the hem fold on none of them, under either reading (both arms at once or the relay; report section 3.3). Every page of the template is marked PROVISIONAL.

**Question for Connor.** Gate A's reachability fails for every T-shirt size candidate: with top-down grasps the best placement reaches the worst fold keypoint on 9% of the Tier-1 starts (youth XS). The hem fold (the third fold step, hem to collar, 47–57 cm) is reached on 0% of the starts at every verified placement of a candidate size, with any grasp and under either reading: both arms at once, one corner each (at most 0.3% anywhere in the search), or two stages (the relay; 0% at the search's best placement for every size and policy). Each arm reaches only 0.12–0.34 m top-down (0.53 m with a scoop), and its base cannot stand anywhere the shirt can lie over the ±8 cm / ±20° zone, at any size ×0.9–1.1, plus 2 cm. That keep-out, not reach alone, defeats the hem fold: for one ×0.9 shirt at a fixed pose a base beside the body does reach a hem corner and its collar-line place point (exact IK), but over the zone no legal base does so top-down on any start, and with tilted pinches and the scoop the best pair of bases does both corners at once on at most 1.9% of the starts (reach maps). Top-down grasps never pass, at any size or zone tried, so every way through also changes Gate A's "top-down grasp" wording. With pinches tilted down to 45° (`from_above`), two changes pass: (a) the Tier-1 zone cut from ±8 cm / ±20° to about ±2 cm / ±5–7.5° (exact IK: every keypoint and the hem fold with both arms at once on all 375 samples, at ±2 cm / ±5° and at ±2 cm / ±7.5°; with the scoop the maps also pass ±3 cm / ±5°, not verified), which keeps Gate A's both-arms reading of the hem fold; or (b) a shirt about half the smallest candidate (33 × 26 cm flat, chest about 20 cm), and only with the hem fold read as the two-stage relay as well (exact IK: keypoints and the relay 100%, both arms at once 1.3%). Which do you want:

1. **Shrink the Tier-1 zone**, to one inside the measured frontier (report section 3.8, run `20261202-015648-A-placement-frontier`: youth XS, zones ±2–6 cm × ±5–15°, the study's search and pass rule). With pinches tilted down to 45°, ±2 cm / ±5° passes on the maps and with exact IK. ±2 cm / ±7.5° also passes with exact IK, although the conservative map rule fails it. ±3 cm / ±5° fails with exact IK (back collar on 98.1% of the samples). ±2 cm / ±10° fails with exact IK by one sample (back collar on 374 of 375), although the full maps cover every keypoint and the hem fold there (report section 3.8, run `20261202-042603-A-placement-frontier-ik`). With the scoop as well, the maps also pass ±3 cm / ±5° (not verified). At ±4 cm / ±10° with the scoop, the maps reach the worst keypoint on 98.9% and the hem fold as the relay on 92.5%, but both arms at once on at most 84.5% for any pair of bases (report 3.9). With pinches no flatter than 60°, or top-down only, no zone on the grid passes, down to ±2 cm / ±5°: the hem fold with both arms is 0% in every zone at the search's placements, and top-down it is 0 for every pair of legal bases at ±2 cm / ±5° as well. Which zone, if any?
2. **A much smaller shirt**: about 33 × 26 cm flat (×0.5 of youth XS, chest about 20 cm). It passes only with pinches tilted down to 45° (`from_above`) and with the hem fold done in two stages (the relay), so it changes both parts of Gate A as this study reads them: the "top-down grasp", and the hem fold "reachable by both arms", which the verdict reads as both arms at once. Verified with exact IK (report 3.6): every keypoint and the relay on 100% of the samples, both arms at once on 1.3%. Top-down this shirt reaches its worst keypoint on 77.6% and the hem fold either way on 0.3% (maps); pinches no flatter than 60° were not tried at this size. Every candidate is bigger: youth XS is already the smallest, the "XS (youth 2–4)" row of Gildan's 5000B chart (decision 005). The smallest size on the one smaller chart fetched is bigger too: Gildan 5100P 2T (chest 11 in = 27.9 cm, body length 15 in), about ×0.7 of youth XS, and ×0.7 fails every reading on the frozen zone (report 3.8). What size or age label a 33 × 26 cm shirt would carry is UNVERIFIED (no chart for it was fetched), and it may not be "a kids' or adult S T-shirt" as spec 12 asks.
3. **Accept** tilted pinches, scoops and a two-stage hem fold as meeting Gate A with a lower keypoint bar. At the provisional placement this still leaves the hem fold undone: the third fold step (hem to collar) is reached on 0 of 375 verified starts under either reading, both arms at once or the relay, with any grasp (report 3.3). The relay was not bounded over every pair of bases as `hem2` was (report 3.9), but it is 0% at the search's best placement for every size and policy in the frozen zone (report 3.2) and reaches only 3.5% (full maps) at ±6 cm / ±15° with the scoop, the largest zone on the frontier grid (report 3.8). So this option also means accepting, or dropping, a hem fold the arms cannot do, and that puts S1 at risk: after the two side folds the strip has the target rectangle's width and twice its length (decision 005), so a strip left unfolded overlaps the target with an IoU of about 0.5 for ideal rectangles, below S1's 0.70.
4. **Keep the spec**, record Gate A's reachability as failed, and carry on with the provisional placement. As in (3), its hem fold is reached on 0 of 375 verified starts under either reading with any grasp, so S1 is at risk.

## What would reverse it

- **Connor's answer** to the question above: a smaller zone or shirt, or a different reading of Gate A, re-runs this study (`python -m training.studies.placement.study`, about an hour on the M5 Pro) and replaces `placement.json` and the template.
- **A new gripper (Phase C).** Its TCP, fingertip and wedge change every family's reach and the table rule; re-run the maps.
- **Measured shirts** (hardware phase) replace the size priors and shape ratios of decision 005.
- **Refined joint limits.** The top-down reach is set by the wrist_flex planning limit (decision 006); a hardware-phase refit that moves it changes the top-down ring; re-run the maps. For scale, from this study's own numbers: the pinches tilted down to 45° already reach 0.50 m, well past the top-down ring's 0.34 m, and with them the hem fold with both arms is still at most 4 of the 375 frozen-zone samples (1.1%) for any pair of legal bases (report 3.9). How far a refit would move the top-down ring was not measured.
- **The camera study (spec 5.5)** replaces the camera keep-out placeholder and may need the bases moved to keep its view clear.
- **Arm–arm checks during motion.** This study checks the two arms at the hem fold's picks and places and each arm against the other's park pose, not whole trajectories; the executor's trajectory checks (decision 006) may rule out some reported reaches.

## Connor's answer

On 2 Dec 2026 Connor answered the question above ([decision 020](020-connor-answers-gate-a.md) quotes his reply verbatim and records the reading):
- **Option 1.** The Tier-1 zone becomes ±2 cm / ±7.5° about decision 005's nominal pose (sizes ×0.9–1.1 unchanged). It replaces the ±8 cm / ±20° zone this record's numbers use.
- **Gate A's reachability reading.** "Top-down grasp" means this study's `from_above` policy: top-down plus pinches tilted down to 45°, no scoop. "The hem fold reachable by both arms" means both arms at once (`hem2`, reading 1 above).
- **The shirt stays youth XS** (Gildan 5000B XS, youth 2–4). Option 2 is not taken; options 3 and 4 are not taken either (decision 020's reading of "3 Do as you recommend").
- **The 2 cm base keep-out margin is kept** (made in Connor's place; decision 020).

The frontier already passes this zone with exact IK at the placement it found (report section 3.8, run `20261202-015648-A-placement-frontier`). The final placement comes from this study re-run on the new zone under that reading. The re-run replaces `models/rig/placement.json` and the template and removes PROVISIONAL. Until it lands, every number above stays as measured on the old zone. It landed on 2 Dec 2026: "Final placement" below.

## Final placement (decision 020's zone)

Run `20261202-112528-A-arm-placement` (code at `9c4dcc0`, robot-sim `0044766`, clean trees, 2542 s) re-ran this study on decision 020's Tier-1 zone. It supersedes `20261202-100023-A-arm-placement` (code at `033b16c`), whose default-orientation rows had left the hem side. Every other number is reproduced exactly, and so is `placement.json` apart from its `run_id`. The setup:

- Zone ±2 cm / ±7.5°, youth XS ×0.9–1.1, the 2 cm base keep-out.
- Gate A read as decision 020 reads it: `from_above` grasps, every fold keypoint by at least one arm, and the hem fold with both arms at once (`hem2`).
- Exact IK and collision checks on the zone's 375 samples, at the poses `placement.json` stores (the template draws its outlines there).

Report [section 4](../studies/placement.md) has every number.

**Placement** (canonical frame: origin at the nominal shirt centre, +x from the left base to the right base, collar toward +y):

| | x (m) | y (m) | yaw (°) |
| --- | --- | --- | --- |
| Left base (pan axis) | −0.3593 | −0.0550 | +160.796 |
| Right base (pan axis) | +0.3608 | −0.0550 | −134.204 |
| Shirt centre (nominal) | 0 | 0 | +0.796 |

The bases are 0.720 m apart, one on each side of the shirt, beside the body below the sleeves. Their plan hulls clear the shirt over the whole zone by 27.2 mm (left) and 22.8 mm (right). This is the placement the frontier's search found for this cell (run `20261202-015648-A-placement-frontier`): the search's inputs are the same, and the reach maps were recomputed bit-identical to the first run's.

**Gate A's reachability check: PASS** (exact IK, 375 of 375 samples, at the published poses):
- Every fold keypoint, and the hem fold with both arms at once (the left arm on the left bottom corner, the right arm on the right one). The relay reading passes too.
- Position error at most 0.5 mm, orientation error at most 5.0 mrad.
- Arm–arm clearance: at least 89.3 mm with the other arm parked, and at least 13.2 mm with both arms at the hem fold's picks and places.
- Table clearance at least 5.02 mm.
- Some solutions sit on a planning limit (joint margin 0) or near a singularity (smallest singular value below 0.0001 m/rad), as in the first run.
- On the maps, every keypoint keeps a reach margin of at least 9 mm (the back collar); the next tightest is the left sleeve tip at 13 mm.
- The map rule fails this placement (back collar 99.2% on the eroded maps) while the full maps and exact IK cover everything, as report 3.8 found. The verdict is exact IK's.

**Reported, not the verdict:**
- **Top-down grasps only** (spec 5's words): FAIL. Front and back collar 0%, right shoulder 29.3%. The best top-down placement the search found reaches its worst keypoint on 6.7%.
- **With the scoop:** the same placement passes. The scoop's own best placement differs only in the left base's yaw (+5°).
- **Orientation.** With both bases held at y ≤ −0.15 m (the hem side; reach maps only), the best `from_above` placement reaches the back collar on 25.3% of the samples and `hem2` on 53.1% (map values; a reviewer's looser independent IK check, not a registered run, gave about 26% and 55%), against 100% for the flanking placement. So the flanking layout stays. Run `20261202-100023-A-arm-placement` had reported 99.2% here under the same label, but its refinement had left the hem side (both bases at y = −0.08 m, a flanking pair). Report 4.6 has the correction.
- **The side folds.** One arm per pair, one pair per step, each side's hem-corner and shoulder pairs (pick and place) are reached:
  - left side fold on 93.3% of the samples, right on 89.1%;
  - both side folds on 82.4%, which with the hem fold at 100% is also the share where all three folds' core pairs exist.

  The misses are the shoulder's place point for the arm that picks the shoulder, mostly on the ×1.1 shirt turned away from that arm. Both arms at once on one side is 0%: each side's points are reached only by that side's arm. The sleeve pairs reach 38.7–89.1%.

**Choices made in Connor's place in this re-run:**
- **Verifying the published poses.** Gate A is verified at the poses as `placement.json` stores them (0.1 mm, 0.001°), not the unrounded ones. The template draws its outlines at those poses; its labels round them to 1 mm and 0.1°. Report 3.9 found that rounding can flip a sample at the edge of reach.
- **The side-fold readings.** `side:<side>` (each core pair by some arm, one per step) and `side2:<side>` (both at once, one arm each) are reported next to Gate A. They do not change the verdict: spec 5's Gate A does not name the side folds.
- **The search's scope.** It searches youth XS only. The default-orientation comparison is kept; the stop question's hypothetical rows (smaller shirts, other zones) are gone.
- **A fallback.** If the search's placement had failed, the frontier's passing placement for this zone would have been verified and reported too. It was not needed.
- **The report's numbering.** Its sections 4–7 became 5–8, so the final placement could be section 4.

**What would reverse it:**
- **The expert and the side folds.** The side folds' core pairs exist on 82.4% of the starts, below the expert's 90% bar (spec 8). The expert might fold a side with other picks; that is Phase B and D's question. If it cannot, the base poses are this study's to re-choose within the frozen zone. That means a search that ranks Gate A's items and the core side-fold pairs together, on the full maps or with exact IK. It was not run.
- **The camera study (spec 5.5)** replaces the camera keep-out placeholder and may need the bases moved.
- **Phase C's gripper** changes the TCP, the fin and every reach; re-run the maps and this verification.
- **The hardware-phase refit** of the shirt and the arms. It does not change the zone (decision 020).
- **A base set off its template pose.** Only the published poses were verified. Some samples sit near the edge of reach: the back collar has 9 mm of map margin, and the side folds' shoulder pairs have none. A base yaw error of 1° moves a target 0.5 m away by 8.7 mm.
