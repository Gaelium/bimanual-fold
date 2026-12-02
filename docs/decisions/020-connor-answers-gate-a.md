# 020 — Connor's answers to the Gate A stop: Tier-1 zone ±2 cm / ±7.5°, Gate A's reachability reading, youth XS, MIT, and the robot-sim questions

- **Date:** 2026-12-02
- **Phase:** A (spec 1 and spec 5, Gate A; spec 3 for the robot-sim questions)
- **Status:** **Accepted: decided by Connor on 2 Dec 2026.** The placement re-run on this zone passes Gate A's reachability check under this reading (run `20261202-100023-A-arm-placement`, exact IK; decision [007](007-arm-placement.md), "Final placement"). Replaces spec 1's Tier-1 ranges and decision [005](005-target-shirt-and-tier1-zone.md)'s (its section 5). Answers decision [007](007-arm-placement.md)'s question, decision [016](016-cloud-persistence-and-fork-remap.md)'s cloud question, and Q1–Q6 under "Questions for Connor" in the [2 Dec journal](../journal/2026-12-02.md).
- **Made in Connor's place:** no for the answers. Yes for three things, each marked below: how his short reply maps onto the questions where his words leave room ("Reading"); keeping the 2 cm base keep-out margin, which his reply does not mention; and the wording of the copyright line in `LICENSE`.
- **Commits / runs:** PR `records/connor-answers` (records and `LICENSE` only; no code). No new run. The evidence is from runs `20261202-015648-A-placement-frontier` (code at `aa9e2dc`, robot-sim `0044766`) and `20261202-042603-A-placement-frontier-ik` (code at `06501e8`, robot-sim `0044766`), with `20261201-233049-A-arm-placement` and `20261202-033609-A-placement-hem2-bound`; report [`docs/studies/placement.md`](../studies/placement.md) sections 3.1, 3.8 and 3.9.

## Context

The run stopped on 2 Dec 2026 at Gate A's reachability check. Gate A, bullet 4 (spec 5): "The reachability report shows every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms, and the camera covering the placement zone with both arms parked." Decision 007 found that this fails for every size candidate on spec 1's zone ("Position varies ±8 cm and yaw ±20° around the nominal pose"), and Phase A names no fallback, so RULES.md said to stop and ask. The journal listed six questions: Q1 Gate A (decision 007's question), Q2 cloud persistence (decision 016), Q3 license (decision 001, item 7), Q4 robot-sim CI on draft PR #47, Q5 pre-existing robot-sim bugs, Q6 the MuJoCo npm version.

Connor answered in chat on 2 Dec 2026, to a short stop report that summarised those questions. The stop report is a chat message and is not in this repo. Two sentences from it, quoted as relayed to this records item:
- Q1, option 1: "Shrink the start zone to +-2 cm / +-7.5 deg, and accept 45 deg tilted pinches as meeting 'top-down'. This is my recommendation. It keeps a real youth XS shirt and the hem fold done by both arms at once, and it's verified with exact inverse kinematics"
- After Q1: "One related choice I made for you: bases keep 2 cm clear of the shirt"

It also offered option 2 (a much smaller shirt, about 33 × 26 cm, with the hem fold as the relay), and options 3 and 4 (accept tilted pinches with a lower bar, or keep the spec), and advised against 3 and 4: the hem fold is reached on 0% of the starts, and S1 is at risk.

### Connor's reply, verbatim

> 1. Yes, lets do this
> 2. Let's keep a youth xs for now
> 3 Do as you recommend
> 4. The CI in github is broken for now, just ignore it
> q2: ignore the cloud path for now
> q3: mit
> q5: its fine
> q6: keep it

### The options it answered

Decision 007's four options for Q1, as their first words read there (the full text is in decision 007's "Question for Connor" and quoted in the journal):
1. "**Shrink the Tier-1 zone**, to one inside the measured frontier … Which zone, if any?"
2. "**A much smaller shirt**: about 33 × 26 cm flat (×0.5 of youth XS, chest about 20 cm)."
3. "**Accept** tilted pinches, scoops and a two-stage hem fold as meeting Gate A with a lower keypoint bar."
4. "**Keep the spec**, record Gate A's reachability as failed, and carry on with the provisional placement."

The journal's Q2–Q6, as asked there:
- Q2: "Should the cloud path carry per-robot sensor, actuator and profile config?" with the controller-id options "(a) keep `0044766`'s behaviour, as merged; (b) remap one-robot forks too, as a deliberate fix; (c) change the controller id scheme".
- Q3: "Which license, if any?"
- Q4: "Keep the draft PR open as it is, or change how CI treats it?"
- Q5: "Fix them in robot-sim, and if so on which branch?"
- Q6: "Keep robot-sim on npm `@mujoco/mujoco` 3.6.1, whose engine identifies as 3.7.0 but was published before the 3.7.0 release, or move it to npm 3.7.0?"

## How the reply maps onto the questions

| Connor's line | Question | What it decides | Whose reading |
| --- | --- | --- | --- |
| "1. Yes, lets do this" | Q1 | Option 1, as recommended: the Tier-1 zone becomes ±2 cm / ±7.5°; pinches tilted down to 45° meet Gate A's "top-down grasp"; the hem fold is done by both arms at once | Connor's: the recommendation he said yes to names all three |
| "2. Let's keep a youth xs for now" | Q1, option 2 (the shirt) | The target shirt stays Gildan 5000B youth XS; option 2's 33 × 26 cm shirt is not taken | Connor's |
| "3 Do as you recommend" | Q1, options 3 and 4 | Neither is taken: the recommendation was against both | **Reading** (the agent's): the line names no option; the only recommendation on options 3 and 4 was against them |
| (not mentioned) | the 2 cm base keep-out margin | Kept | **Made in Connor's place** (section 5 below) |
| "4. The CI in github is broken for now, just ignore it" | Q4 | robot-sim's GitHub Actions results are ignored | Connor's; the consequences listed in section 6 are the agent's reading |
| "q2: ignore the cloud path for now" | Q2 | The cloud path stays as it is; two-arm rigs stay local; controller-id options (b) and (c) are not taken | Connor's for the cloud path (no per-robot config, no D1 migration) and for (c), which needs a D1 migration. **Reading** (the agent's) for (b): it is a client-side fork change whose effect shows in the cloud (section 7) |
| "q3: mit" | Q3 | MIT | Connor's; the copyright line is made in Connor's place |
| "q5: its fine" | Q5 | The pre-existing robot-sim bugs stay unfixed | **Reading** (the agent's): "its fine" read as "leave them as they are" |
| "q6: keep it" | Q6 | robot-sim stays on npm `@mujoco/mujoco` 3.6.1 | Connor's |

## Evidence

Q1 (youth XS at ×0.9–1.1, 375 samples per zone, `from_above` grasps, the study's search and exact-IK verification; report section 3.8):

| Zone | Exact IK at the search's placement | Run |
| --- | --- | --- |
| ±2 cm / ±5° | **PASS**: every keypoint and the hem fold with both arms at once on 100% of the samples | `20261201-233049-A-arm-placement`, `20261202-015648-A-placement-frontier` |
| ±2 cm / ±7.5° | **PASS**: every keypoint, the hem fold with both arms at once and the relay on 100%; worst core side-fold pair 89.1%; arm–arm at least 89.3 mm. Bases (left; right): x, y (m), yaw (°) [−0.3593, −0.055, 160.796]; [0.3608, −0.055, −134.204]. The conservative (eroded) map rule fails this zone (worst keypoint 99.2%); the full maps cover it | `20261202-015648-A-placement-frontier` |
| ±3 cm / ±5° | **FAIL**: back collar 98.1% | `20261202-015648-A-placement-frontier` |
| ±2 cm / ±10° | **FAIL** by one sample: back collar 374 of 375. The missed sample is the ×1.1 shirt shifted +2 cm in y, unturned; its back collar lies 0.502 m from both bases, at the edge of the 45° pinch's 0.50 m reach | `20261202-042603-A-placement-frontier-ik` |

- So ±2 cm / ±7.5° is the largest zone on the frontier grid that passes Gate A with exact IK under `from_above`, and the zone Connor took. It is 2.3% of the old zone's x–y–yaw volume (report 3.8).
- The pass is thin. It holds on the zone's 375-point grid, at the search's placement only; starts between the grid points and other placements were not checked (report 3.8, "Not verified"). The next zone out, ±2 cm / ±10°, fails by one sample whose back collar lies 0.502 m from both bases, at the edge of the 45° pinch's 0.50 m reach (report 3.8).
- Over the four exact-IK checks: position error at most 0.5 mm, orientation error at most 5.0 mrad, table clearance at least 5.0 mm; the worst joint-limit margin is 0 and the smallest singular value is at most 0.0001 m/rad, so some solutions sit on a joint limit or near a singularity (report 3.8).
- Top-down only, or with pinches no flatter than 60°, no zone on the grid passes, down to ±2 cm / ±5°; the hem fold with both arms at once is 0% in every zone at the search's placements (maps, run `20261202-015648-A-placement-frontier`). So no zone on the grid passes Gate A with its words read literally; the 45° pinches are what make option 1 pass.
- Every number above used the 2 cm base keep-out margin (`SHIRT_CLEARANCE_M = 0.02` in `training/studies/placement/search.py`). During the close-out review a reviewer estimated that a 1 cm margin might let ±2 cm / ±10° pass. That estimate is not a registered run, and nothing here uses it.

Q2–Q6: the evidence is in decision 016 (cloud path; PR #50's probe), decision 001 (license), the journal's Q4 (CI runs and job-minutes), and the [ledger](../robot-sim-baseline.md) (issues 1–17; the MuJoCo version section).

## Decision

### 1. The Tier-1 zone: ±2 cm and ±7.5°

A Tier-1 start is the shirt at decision 005's nominal pose, displaced by dx, dy ~ U(−2, 2) cm each and turned by dyaw ~ U(−7.5°, 7.5°) about its own origin. Everything else in decision 005, section 5 stays as it is: the size scale s ~ U(0.9, 1.1), the square reading (dx and dy independent, along the zone frame's axes), the zone frame, the draw order (s, dx, dy, dyaw) from `PCG64(seed)`, and the training-seed guard. Spec 1's natural wrinkles and "at most one sleeve or corner tucked under" are unchanged; they stay with the Phase B garment generator. The nominal orientation is still the placement study's to pick (spec 1).

This replaces spec 1's "Position varies ±8 cm and yaw ±20° around the nominal pose" and decision 005's U(−8, 8) cm and U(−20°, 20°) for every Tier-1 use:
- the placement study (keypoints, base keep-out, verification);
- training randomization (expert, data, DAgger);
- held-out evaluation (S1, S2 and S3 episodes, and the `validation` set). The seed file `experiments/heldout_seeds.json` does not change; its seeds now draw starts from these ranges;
- the real trials' start poses (spec 9, E4 trial protocol: "a script draws a start pose from the Tier-1 distribution and overlays it on the live camera image").

These ranges are frozen from this record on (RULES: randomization ranges freeze once set). No training or evaluation run has used the old ranges: every registry line so far is a Phase A study.

`docs/SPEC.md` keeps its text and gets an "Amendments" note at the top that points here. RULES.md does not repeat the zone and is unchanged. This PR changes records only. Until the placement re-run lands, the code, the files generated from it and some text still carry the old zone. A search of this commit for the old values (0.08 m, 20°, ±8 cm, ±20°, ±80 mm) finds the places below. The list may not be exhaustive, so the re-run should search again. Changing only `tier1.py` is not enough: `geometry.py` and `drawing.py` keep their own copies of the old zone.
- `training/garment/tier1.py:30-31` (`POS_RANGE_M`, `YAW_RANGE_RAD`, the defaults of `Tier1Config`) and its docstring (lines 10-11). Every `Tier1Config` built without ranges takes them: `study.py:329` and `:349`, `checks.py:399` and `:459`, `figures/placement_coverage.py:43`, and the default arguments of `sample_tier1_start`, `extreme_poses` and `tier1_zone` in `tier1.py` and of `targets_zone` (`geometry.py:122`).
- `training/studies/placement/geometry.py:44-45` (`POS_STEPS_M`, `YAW_STEPS_DEG`), which do not read `tier1.py`. They set the default of `zone_samples()` (`geometry.py:74`): the 375-sample grid on ±8 cm / ±20°. `study.cross_policy` (`study.py:330`), `checks.py:400`, `render.py:180` and `figures/placement_coverage.py:44` call it with no arguments. `ZoneSample.is_corner` (`geometry.py:65-71`) compares against the unscaled 0.08 m and 20°, and feeds `corners_covered` and `corners_n` in `verify.py:306-307`.
- `training/studies/placement/drawing.py:156`, `:158` and `:283`: the labels "every shirt pose, ±8 cm and ±20°", "shirt centre stays in this ±80 mm square" and "(±80 mm)", printed on the placement drawing and the 1:1 template.
- `training/studies/placement/frontier.py:85` (`FROZEN_ZONE = (0.08, 20.0)`, used by `zone_volume` at lines 115-116; the label at line 321), `training/studies/placement/checks.py:75` (`LENS_ZONES` names (0.08, 20.0) as the frozen zone; docstring lines 11 and 25), and the title in `figures/placement_frontier.py:173` ("the frozen zone is ±8 cm, ±20°").
- Generated: `models/rig/placement.json` (`zone.position_range_m` 0.08 and `zone.yaw_range_deg` 20.0 at lines 199-200, and the base poses and footprint computed on that zone); `hardware/template/placement-drawing.svg` (the three labels above, lines 615, 618 and 1395) and the PDFs made with it.
- Text: `training/README.md:11`, `hardware/template/README.md:30`, the paper's reach line (`docs/paper/paper.md:80`) and the narration notes (`docs/video/narration-notes.md:11`).
- Tests that pin the old defaults: `tests/test_tier1_start.py:71-81`, `tests/test_placement_geometry.py:24-25` and `tests/test_placement_frontier.py:71`.

### 2. How Gate A's reachability check reads

- **"with a top-down grasp"** means the placement study's `from_above` policy (`POLICIES["from_above"]` in `training/studies/placement/search.py`; grasp families in `reach_map.py`):
  - picks: top-down (`td_pick`, TCP 16.5 mm above the table), or a pinch from above tilted 75°, 60° or 45° below the horizontal (`tilt75`, `tilt60`, `tilt45`, with the fin's lowest point 5.5 mm above the table, the same table rule as top-down);
  - places: top-down (`td_place`, TCP 30 mm), or the same tilted pinches.

  The scoop (`scoop30`, in `with_scoop`) is not part of it. Grasp frames, IK and collision checks are decision 006's.
- **"the hem fold reachable by both arms"** means both arms at once (`hem2`, decision 007's reading 1): one arm takes one bottom corner of the side-folded strip from the hem (y = −L/2) to the collar line (y = +L/2), and the other arm takes the other corner, at the same time and clear of each other. The relay and "each hem corner by each arm" stay reported; neither is the bar.
- **The bar does not change.** Every fold keypoint (decision 005's ten) and the hem fold with both arms at once must be reachable on every Tier-1 sample, checked with exact IK, as decision 007 verifies them.
- The camera part of the bullet is unchanged (spec 5.5).

### 3. The shirt stays youth XS

The target shirt stays the Gildan 5000B "XS (youth 2–4)" of decision 005: flat 66.8 × 52.1 cm (sleeve tip to sleeve tip × length) at ×1.0, randomized ×0.9–1.1. Connor's "for now" leaves room for the hardware phase, where measured shirts replace the chart and shape priors (decision 005, "What would reverse it").

### 4. Options 3 and 4 are not taken

Reading (the agent's), from "3 Do as you recommend": Gate A is not recorded as failed with a lower keypoint bar, and the provisional placement on the old zone is not accepted. Decision 007 stays provisional until the placement study is re-run on the new zone.

### 5. The 2 cm base keep-out margin is kept

Made in Connor's place. A base stays off every table point the shirt can cover over the Tier-1 distribution, at every size ×0.9–1.1, plus 2 cm (decision 007, "Where a base may stand", option b). Connor's reply does not mention it. It is kept because every exact-IK result behind option 1 used it, and a smaller margin would need its own registered run. The reviewer's estimate that 1 cm might pass ±2 cm / ±10° is not a registered run; the zone is now frozen at ±2 cm / ±7.5° anyway.

### 6. Q4: robot-sim CI is ignored

Connor: "The CI in github is broken for now, just ignore it." The run's reading of what follows:
- robot-sim's GitHub Actions results (`deploy.yml` on draft PR #47) are not a check for any item. No item waits on a CI check.
- Pushes and merges into `feat/bimanual-fold` go ahead.
- Draft PR #47 stays open as it is. Nothing in the workflow is changed.
- Each robot-sim PR is checked by the local runs against the [ledger](../robot-sim-baseline.md) (decision 019), as before.
- Whether those Actions minutes are billed stays UNVERIFIED; Connor's answer covers the runs as they are.

### 7. Q2: the cloud path is left alone

Connor: "ignore the cloud path for now." `CloudProjectRepository` and the D1 schema stay as they are, so per-robot sensor, actuator and profile config is not carried, and no D1 migration is made. For the controller ids, option (a) stays as merged in robot-sim PR #50. (c) is not taken: it changes the id scheme with a D1 migration, so it is part of the cloud path. That (b) is not taken either is the agent's reading: (b) remaps one-robot forks in the client, and its effect shows in the cloud (the collision in decision 016's probe). Two-arm rigs stay local projects and exported packages (decision 016).

### 8. Q3: MIT

`LICENSE` at the repo root is the MIT License, copied from GitHub's license template (`gh api licenses/mit`). The copyright line reads "Copyright (c) 2026 the bimanual-fold authors". That wording is made in Connor's place: this repo is public, and the rules keep personal data out of it, so no personal name goes in the line. The AM-ARM-derived files in `models/am-arm200-left/` and `models/am-arm200-right/` stay under Apache-2.0 with each folder's `LICENSE` and `NOTICE`, as upstream licenses them. `README.md` has a License section that says which is which, and decision 001's license item points here.

### 9. Q5: the pre-existing robot-sim bugs stay

Reading (the agent's): "its fine" means leave them. The ledger's issues 1–17 stay unfixed, among them the trajectory start that includes a free base (issue 4), the cloud path that drops per-robot config (issue 7) and the cloud controller-id collisions (issue 17). As the ledger splits them: fixing 1–5, 7–13, 15 or 17 would change single-robot behaviour; 6 is a frozen fixture that may not be edited; 14 is the speed of headless software WebGL on the frozen meshes; 16 is an unrelated bridge test. The multi-robot paths keep avoiding the ones the ledger marks "Avoided".

### 10. Q6: npm `@mujoco/mujoco` 3.6.1 stays

robot-sim stays on npm `@mujoco/mujoco` 3.6.1, whose engine reports 3.7.0, so no frozen number moves. bimanual-fold's Python keeps `mujoco` 3.7.0 (decision 004). Whether that WASM build is the released 3.7.0 source stays UNVERIFIED (ledger, "MuJoCo version"), but it is no longer a question for Connor.

## What would reverse it

- **Only Connor.** The zone, Gate A's reading, the shirt, the license and the answers to Q2, Q4, Q5 and Q6 are his. The agent does not change them.
- **The hardware-phase refit** (RULES: the one planned change) replaces the shirt-size and shape priors with measured shirts and re-runs every sim gate. It does not change the Tier-1 zone.
- **The placement re-run failing.** If the placement study re-run on ±2 cm / ±7.5° finds no placement that passes Gate A with exact IK under this reading, that is a failed gate, and the run stops and asks Connor again. It does not widen or narrow the zone on its own.
- **The 2 cm margin.** A registered run showing that a smaller margin passes a larger zone would only be a question for Connor, because the zone is frozen. A measured template accuracy in the hardware phase could also make him want a different margin.
