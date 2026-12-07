# 048 — Full-arm executor under Connor's pinch rule (decision 047, answer 2), the jaw held to the gripper servo's no-load speed (answer 13), the gripper-internal pairs checked for contact only (decision 045's addendum, option (e)), non-finite steps refused

- **Date:** 2026-12-07
- **Phase:** D (spec 8's executor; spec S3 as amended on 7 Dec)
- **Status:** RESULTS_STATUS
- **Made in Connor's place:** the rule's numbers and words are Connor's (decision 047, answers 2 and 13). Made here, in his place: the plan check's touch band (0.5 mm, the IK's tolerance), the upper post's margin (decision 006's 5 mm, not a tip's 3 mm allowance), the upper finger's rigid tip point, the plan's sampling of the close, where at runtime the carry's 5 mm is read, the step count rounded up. Made by the orchestrator in Connor's place and built here: no contact at the place (decision 047), option (a) for departures 1 and 2 and option (e) in place of departure 3 (PR #37's merge notes). Not decided here: the planner (expert v2), Gate C, the gripper servo's torque limit, decision 043's flag, decision 031's six questions.
- **Commits / runs:** branch `training/executor-pinch`. Tests committed failing first (`3abdd87`, `125e7cf`), code and protocol at `1b23d73`. Runs: RUN_IDS. Study: [executor-full-arm.md](../studies/executor-full-arm.md), section 8.

## Context

Decision 045's executor let both fingers (five geoms, the upper post included) go 3 mm into the table on every segment of a pinch, an open question for Connor (option 6). On 7 Dec he answered (decision 047, answer 2): "(b), but including the wait: the tips may touch, up to 3 mm deep, from touchdown to lift-off at the pick spot, staying within 5 mm (horizontal) of where they touched down. No contact while carrying." Decision 047 says how it is measured: the four sprung tip geoms (`lower_wedge_grip`, `lower_wedge_outer`, `upper_tip`, `upper_tip_block`; the post is not a tip); touchdown (in the descend, the wait before the close or the close) and lift-off (the first step after the close with no tip down) as events; lift-off before the carry's commanded path has moved the grasp point 5 mm horizontally; each finger's rigid tip point at most 3.0 mm below the table top; each contact point within 5.0 mm, horizontally, of the same body-fixed point at its finger's touchdown; every violation by kind and segment. The orchestrator read "at the pick spot" as no contact at the place either.

Answer 13: "Keep 0.1 kg and limit closing to the servo's no-load speed." Decision 047 reads opening as held to the same speed. PR #37's merge notes chose decision 045's addendum option (e) for the gripper-internal pairs and listed four review follow-ups; PR #36's review found that `Executor.plan` accepted a non-finite start.

## Options and choices

1. **Where the rule is applied.** (a) At runtime only, as a count. (b) **In the plan check and at runtime with one implementation (chosen):** `training/executor/pinch.py`'s `PinchRuleMonitor` counts the rule every physics step from MuJoCo's contacts, and `pinch.walk` feeds the same monitor the planned tip path (the descend's IK points, the close at the grasp pose every 0.1 mm of the slide, the carry's IK points), so the plan check and the runtime read the rule the same way. A step whose planned tip path breaks it is infeasible with the reason `pinch_rule`, the arm, the stage (`pick` or `carry`) and the kind, which the planner's hook receives (decision 045's rule).
2. **When a planned tip "touches".** The plan is rigid kinematics; it cannot see the servos' sag. (a) At 0 mm: a tip planned on the table (the grasp puts the lower tip at 0) touches or not by the IK's rounding. (b) **Within the IK's position tolerance, 0.5 mm (chosen):** the closest the plan can place a tip. (c) Within the sag measured in the exercise (1.1–2.3 mm, decision 045): the upper tip then slides more than 5 mm while closing at every tilt down to 75° (a 2 mm band) or 65° (a 3 mm band). Of the 84 arm parts of decision 045's exercise, the arms reach 18 at 70° or lower and 4 at 60° or lower (an unregistered development probe of every tilt), against 43 at 80° or lower. Option (b) is the rule as planned; the runtime count measures what the sag does to it (Results).
3. **The upper post.** Decision 047's reading makes its table contact a non-tip violation. (a) Give it a tip's 3 mm allowance. (b) **Decision 006's 5 mm table margin, as every non-tip arm geom (chosen).** At 90° the closed jaw holds the post 4.0 mm over the table, at 85° 4.8 mm, at 80° 5.5 mm; so (b) refuses 90° and 85° picks on the post alone. The plan check refuses such a tilt before its IK path with kind `non_tip` (`Kinematics.jaw_rule`).
4. **The upper finger's rigid tip point** (decision 047: "the same reading at its own rigid tip point"): the edge of the rigid `upper_tip` box's tip face toward the lower finger, on its mid-plane (F: 38.5 mm minus the slide, 0, 104 mm), the twin of the lower finger's `TIP_POINT_F_M` (−11, 0, 104 mm). Tested against the jaw frame at the open jaw.
5. **Where carrying starts at runtime.** Decision 047 bounds lift-off by the carry's commanded path. The plan marks, per arm, the carry's path parameter at which the commanded grasp point is first 5 mm (horizontally) from its position at the end of the close (`Segment.carry_start`, from FK at the carry's waypoints, linear between them); the episode flags each physics step of the carry from then on, and the monitor closes a still-open window there (`carry_bound`), so any tip still down is contact while carrying. The plan check reads the same mark on its IK points.
6. **The allowance by segment.** The pre-run collision check lets only the four tips go 3 mm into the table, and only in the descend, the close and the carry; the approach, the release, the rise and the park hold them to the 5 mm margin (the rise's path check too). The rule itself (touchdown, lift-off, 5 mm drift) is the walk's.
7. **The jaw's speed (answer 13).** The close and the release are ramps at the gripper servo's no-load speed on the pinion, 58.96 mm/s (decision 031, models/servos.json), so the 48 mm take 0.814 s. The episode ran a segment in `round(T / dt)` control steps, which can shorten a ramp and command it faster than the cap; it now rounds up (`Segment.n_steps`). For the 48 mm, 162.8 steps rounded to 163 either way: the close and the release take 0.815 s, as before, and **this item adds 0 s per grasp**. The armature stays 0.1 kg. The episode reports the largest commanded and executed slide speed per segment.
8. **The gripper-internal pairs (decision 045's addendum, option (e)):** checked for contact only (signed distance < 0, no margin) in the pre-run check, the grasp-pose search and the runtime count, except the jaw's two designed contacts (the pads at the close, `lower_wedge_grip`–`upper_tip_block`; the upper tip block on the upper stage at the end of its flexure's travel, `upper_stage`–`upper_tip_block`), which are exactly the gripper-internal pairs the measurement saw touch. 84 pairs per arm. Departures 1 and 2 stay as coded (option (a)).
9. **Non-finite inputs.** A start (either arm's seven values), a target (pick, place, yaw, lift of an acting arm) or a segment duration that is not finite makes the step infeasible with the reason `non_finite`, naming what, the arm and the field or segment; the planner's hook receives it and the episode's failure is `non_finite`. Before, a NaN jaw planned `ok` with NaN in every segment, and a non-finite target raised.

## Evidence

**Geometry (exact, from decision 031's jaw primitives; tested).** With the pick's IK point on the table and the jaw tilted t from horizontal (`grasp_rotation`), the upper tip's lowest point is (49.5 mm − slide)·cos t above the lower tip, so it reaches the table only near the end of the close:

| tilt | upper tip's slide on the table while closing (plan, 0.5 mm band) | upper post when closed | plan check |
| --- | --- | --- | --- |
| 90° | 48 mm (the whole travel) | 4.0 mm | refused: drift |
| 85° | 4.2 mm | 4.8 mm | refused: the post within 5 mm |
| 80° | 1.3 mm | 5.5 mm | passes |
| 75° | 0.4 mm | 6.2 mm | passes |

Each millimetre of sag below the plan adds about tan t of upper-tip slide (5.7 mm at 80°, 3.7 mm at 75°). Top-down, which decision 045's exercise used for 77 of its 80 grasps, cannot keep the rule with this jaw: the moving finger closes across the table.

RESULTS_EVIDENCE

## Decision

DECISION_TEXT

## What would reverse it

REVERSAL_TEXT
