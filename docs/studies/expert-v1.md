# Expert v1: a re-planning keypoint planner on the training cloth, floating grippers

Phase D, first step toward spec 8's expert. Spec 8: "a scripted planner that reads keypoint vertices from the simulator, plans the three folds (plus un-tuck moves, and flattening moves for Tier 2), and re-plans after every step. It must reach ≥ 90% Tier-1 success in full-arm sim before any student training." Connor's 5 Dec 2026 answer ([decision 037](../decisions/037-connor-answers-fold-rate.md), his own words): "Do the script work toward the expert's 90% on this cloth. One candidate: fold the sleeves back into the band. The ideal folds score higher with it."

This item builds the expert in floating-gripper mode on the training cloth `emp256_m0.5_2k_mu_mem256` and measures it on training seeds. It does **not** measure the ≥ 90% gate: that gate is measured in full-arm sim on its own frozen protocol later. Full-arm execution, the student, data generation and the data budget are later items.

Code: `training/expert/` (`primitive.py` spec 8's step, `planner.py` the planner, `episode.py` the floating executor and the episode, `run.py` the runs, ideal folds and clips); tests `tests/test_expert.py`; figures `figures/expert_v1.py`. Nothing in the cloth, the scene, the grasp model, decision 028's gripper timing, the metric or any bar changed.

## In brief

- **The expert** re-plans after every step from the cloth as it lies: it grasps the cloth farthest past each fold line and places its mirror, folds the sleeves back into the band (Connor's candidate), and folds back cloth past the target's edges only when spec 1's IoU is under 0.72 (decision 042).
- **Development** (seeds 1000–1049, grasp noise off): 50 of 50, against 38 of 50 for decision 028's scripted fold on the same seeds (12 gained, 0 lost, exact p = 0.00049), including all 7 right-sleeve tucks the scripted fold misses.
- **Confirmation** on 200 fresh training seeds (7000–7199), frozen at `ea36b97`, run once: **194/200 (Wilson 0.936–0.986) with grasp noise off**, **148/200 (0.675–0.796) with spec 6's miss and slip randomization on**, 135/200 (0.607–0.736) with decision 026's randomized material as well. All three are floating grippers: none is spec 8's ≥ 90% gate, which needs full arms (last bullet).
- **Layering** stays within Connor's 5 Dec ruling in every run, on the mean. Over all nine simulation runs: 0.16–0.28% after the left side fold, 0.27–0.46% after the right and 0.45–0.65% after the hem fold. Over the selected expert's five runs: 0.16–0.25%, 0.27–0.38% and 0.48–0.60%. Steps: 3.2 on the mean with noise off, 5.3 with it on. 208 episodes per hour on 10 processes with noise off, 149–152 with it on.
- **Weak point:** with grasp noise on, a redo from a half-done fold (a second step) finishes it 40–44% of the time on the confirmation seeds ((B) and (C)), and 29% on the development seeds' noise-on run, against 73% for a first attempt in all three. *(7 Dec 2026: "on the confirmation seeds" and the development figure added after PR #30's review.)*
- **Departure from spec 8's wording:** the planner plans from the whole vertex array, not from named keypoints, so spec 8's policy 1 ("the expert's planning code runs on the predicted keypoints") would need an adapter (decision 042, option 6).
- **Not spec 8's gate**: floating grippers only; the ≥ 90% gate is measured in full-arm sim later.

![Folds per run with 95% Wilson intervals](expert-v1/success.png)

## 1. Protocol (written before the first expert episode ran)

Sections 1.1–1.4 were committed before any expert episode was simulated (smoke runs of three seeds excepted, kept off the registry); results are in later sections.

### 1.1 Seed sets

- **Development: seeds 1000–1049** (50 seeds). Connor's "50 study seeds": decision 028's grid seeds, the fold-rate study's and the iteration-cap check's. Why: decision 028's scripted fold is recorded on them on this cloth (38 of 50, run `20261204-194012-B-flex-fold-rate`, reproduced episode for episode in `20261205-205439-B-friction-iter-check`, with the cloth after every phase), so every expert episode pairs with a scripted-fold episode on the same start, and the failures there are already diagnosed (23 tucked starts; the scripted fold folds 26 of 27 untucked starts and 0 of 7 with the right sleeve tucked). The cloth was chosen on these seeds and the expert is tuned on them, so they say nothing about how the expert does on fresh starts.
- **Confirmation: seeds 7000–7199** (200 seeds), fixed now. No registry line uses any of them (the training-range seeds the registry names so far, merged into spans: 0–199, 777, 1000–1049, 5000–5111, 6000–6049, 12345, 20000–21999, 35000–35005, 20,261,201–20,261,202, and four spans between 330,000,000 and 331,502,999; plus the reserved set `gateB_parity`). They are not run, read or rendered while the expert is developed. Why 200: four times the development set, which gives a 95% Wilson interval about ±4 points wide at 90% (e.g. 180 of 200: 0.851–0.934), and it fits the shared machine (section 1.3).
- **Never used:** Gate B's paired seeds 20000–21999 (the Gate B re-run on this cloth runs them now) and every reserved held-out seed. `run.py` refuses both before anything runs (`check_seeds`), and a test checks this item's registry lines.

### 1.2 What runs

- Cloth: `sweep.TRAINING_CLOTH` = `emp256_m0.5_2k_mu_mem256` at its solver cap of 100 (decision 037), the 2,000-vertex garment, decision 028's gripper timing (`sweep.candidate(TRAINING_CLOTH)`'s `FoldScript`), floating grippers, the attachment grasp with gathering.
- Each seed's garment, tuck, wrinkles and Tier-1 start are decision 027's and decision 020's, exactly as the scripted-fold runs draw them (`scripted_fold.seeded_garment`, `episode_rng`).
- **Grasp outcomes (spec 6's miss and slip randomization).** Off: no miss, no slip. On: per episode, a miss rate and a slip rate drawn uniformly from `grasp.py`'s PRIOR ranges (0–0.3 each, UNVERIFIED until the hardware-phase grasp test), drawn from the episode's own stream in the same order as `sweep.py`'s final stage, so each episode's rates are the ones that stage would draw for that seed.
- **Material.** Nominal (decision 026's nominal values, as every fold-rate run) unless a run says randomized: then decision 026's per-seed draws from the Gate B sampler (`gate_b.sample_material`).

### 1.3 Development and confirmation

1. **Ideal kinematic folds first** (cheap, no physics): each sequence candidate (section 2) folded rigidly along its lines from the flat rest shape and from each start state, on both seed sets, scored by spec 1's metric. They rank the candidates' geometry; they do not decide. (Clarified on 6 Dec, before any confirmation seed was touched: the ideal folds on seeds 7000–7199 run with the confirmation, after the expert is frozen, so that section 1.1's "not run, read or rendered while the expert is developed" holds.)
2. **Development in simulation**, on seeds 1000–1049, nominal material, grasp noise off, then on, as needed. Candidates and planner settings change only on what these runs show; every run is registered.
3. **Selection rule** (fixed now): the candidate and settings that go to confirmation are those with the most development successes with grasp noise off; ties go to the fewer steps on the mean. A candidate whose mean layering after a side fold is at or above 1%, or after the hem fold at or above 2%, on the development set (Connor's 5 Dec ruling, on the mean) is not taken.
4. **Confirmation**, once, on seeds 7000–7199 with the selected expert frozen at a commit: (A) nominal material, grasp noise off; (B) nominal material, grasp noise on. Then, as a third condition reported beside them and not used to select anything, (C) decision 026's randomized material with grasp noise on, the closest this floating-gripper setup gets to spec 8's randomization. Each is its own registered run. Nothing is changed between them, and no confirmation result changes the expert in this item.

### 1.4 What is reported

For every run: successes with the 95% Wilson interval; which of spec 1's four conditions fail; tucked and untucked starts apart; layering after each fold and at the end, on the mean with the episodes at or over 1% and 2%, against Connor's 5 Dec ruling (under 1% after each side fold, a mean under 2% after the hem fold); steps used (mean, histogram, why the expert said "done"); grasp misses and slips; stability (MuJoCo warnings, NaN, explosions, worst rest stretch); and episodes per hour measured on the run's processes with the power state. For the development set, each run is also paired with the scripted fold's recorded episodes (exact test on the discordant seeds).

## 2. The expert and the sequence candidates

**The step** (`primitive.py`) is spec 8's: for each arm, act or wait, pick point, grasp yaw, grasp mode, place point, lift height; a "done" output ends the episode; at most 12 steps. The floating executor (`episode.py`) runs a pinch with decision 028's gripper motion and timing (descend, close with gathering, a half-ellipse carry whose peak is the step's lift, release, rise, settle; carry time from decision 028's rule) and parks a waiting arm. It refuses the scoop: the attachment grasp models a pinch from above only, and nothing here needs a scoop.

**The planner** (`planner.py`) reads the cloth's vertex positions after every step (privileged state; the expert may use it, the student may not) and turns them into the shirt's starting frame. It plans from the whole vertex array, not from named keypoint vertices: support points over all vertices, residuals as shares of all vertices, and spec 1's full-mesh IoU for the corrections, in a frame from the privileged start pose. Spec 8's wording ("reads keypoint vertices"; policy 1 runs "the expert's planning code ... on the predicted keypoints") is departed from here. Decision 042's option 6 records the choice and what an adapter for policy 1 would have to predict. For each fold line (decision 005's: x = −W/4, x = +W/4, y = 0):

- **Grasps** are read off the cloth as it lies, not off the rest shape: of the vertices more than 1.5 cm past the line, the one farthest past it toward each end of the line (distance past the line ± half the coordinate along it). On a flat shirt these are the sleeve end and the hem corner, decision 028's keypoints; on a tucked sleeve they are the tuck's fold edge, where the sleeve actually is. Two grasps closer than 8 cm become one, and the other arm waits.
- **Places** mirror each grasp's current position across the line (a rigid flap turned over its line), so a tucked sleeve is laid where its folded-over cloth goes, not at the mirror of its rest tip (the scripted fold's failure on right-sleeve tucks, fold-rate study section 3).
- **Arms, yaw, lift** as decision 028: on a side fold the side's own arm takes the upper (sleeve) grasp and the other arm the lower (hem) one; on the hem fold each arm its own corner; the closing axis points from the pick toward the cloth's centroid; the lift is 0.8 × half the pick-place distance.
- **Re-planning.** A fold is done when at most 2% of the vertices lie more than 1.5 cm past its line; otherwise the same fold is planned again from the new state (a missed or slipped grasp, a flap that slid back), at most 3 steps per fold. Before a new fold's first step, an earlier fold whose cloth has come back past its line by the same measure is redone first (the right side fold pushing the left side out); once the hem fold has started, side folds are not redone.
- **Corrections.** After the last fold, while spec 1's IoU on the current state is under 0.72 (spec 1's bar of 0.70 plus 2 points; the first development runs used 0.80, section 3), at least 15 cm² of cloth lies past an edge of the target rectangle and the last correction raised the IoU, the planner folds back the cloth past the edge with the most cloth outside it (the same primitive across that edge), at most 4 times. Then "done".
- **No un-tuck moves** in v1: a tucked sleeve or corner is folded with its side, as it lies. Tucked and untucked starts are reported apart.

**Sequence candidates** (the order and the places; the planner above is the same for all three):

| Candidate | Steps planned | Places |
| --- | --- | --- |
| `mirror` | left side, right side, hem | each grasp's mirror across its line |
| `band` (Connor's, 5 Dec: "fold the sleeves back into the band") | left side, right side, hem | as `mirror`, but a side-fold place that lands past the far side of the band [−W/4, W/4] is folded back into it (`flat_shirt.fold_map`'s rule), so the sleeve ends inside the band instead of past it |
| `sleeves_first` | both sleeves in at the body's sides (x = ∓W/2, one arm each, one step), then as `band` | as `band` |

## 3. Ideal kinematic folds (run `20261206-054849-D-expert-ideal`, development seeds)

Each candidate folded rigidly along its lines (`fold_rate.fold_once`, one fabric thickness between layers), from the flat rest shape and from each seed's start state (wrinkles and any tuck, decision 027), scored by spec 1's metric. No physics, so no cloth slides, bunches or springs back; it ranks the candidates' geometry only.

| Candidate | From | Folds | IoU median (min, 10th percentile) | IoU lost at the left / right / bottom / top edge, mean (`fold_rate.iou_loss`: cloth past the edge or target left uncovered next to it, as a share of the union) |
| --- | --- | --- | --- | --- |
| `mirror` | rest | 50/50 | 0.941 (0.889, 0.903) | 4.1% / 1.3% / 1.0% / 0.2% |
| `band` | rest | 50/50 | 0.961 (0.943, 0.949) | 1.3% / 1.3% / 1.0% / 0.2% |
| `sleeves_first` | rest | 50/50 | 0.961 (0.943, 0.949) | 1.3% / 1.3% / 1.0% / 0.2% |
| `mirror` | start | 50/50 | 0.944 (0.893, 0.911) | 3.6% / 1.3% / 1.0% / 0.2% |
| `band` | start | 50/50 | 0.961 (0.942, 0.948) | 1.3% / 1.3% / 1.0% / 0.2% |
| `sleeves_first` | start | 50/50 | 0.961 (0.943, 0.949) | 1.3% / 1.3% / 1.0% / 0.2% |

Every candidate folds every start when the folds are perfect, so the ideal folds cannot separate them on success. Folding the sleeves back into the band raises the median IoU by about 2 points over the mirror fold, all of it at the left edge. That is the rigid geometry: mirrored across x = W/4, a right sleeve end that lies more than W/4 past the body's side lands past the band's left edge, and nothing folds it back after the right side fold (the left sleeve's overhang past the right edge is folded back by the right side fold). Folding the sleeves in first gives the same final geometry as `band` within 0.001 IoU, at the cost of one more step.

## 4. Development in simulation (seeds 1000–1049, nominal material, grasp noise off)

All five runs at commit `b8dbfa1` from a clean tree, 10 processes, on AC power (each registry line records the power state at start and end). The baseline is decision 028's scripted fold on the same cloth and seeds (run `20261204-194012-B-flex-fold-rate`, config `emp256_m0.5_2k_mu_mem256`: 38 of 50). "Paired" counts the seeds the expert folds and the scripted fold does not (gained) and the reverse (lost), with the exact two-sided sign test on those seeds. Tables and `docs/studies/expert-v1/success.png` from `figures/expert_v1.py`.

| Run | Expert | Folds (Wilson 95%) | Paired with the scripted fold: gained / lost, exact p | Untucked / tucked | Folded before any correction | Steps, mean (max) | Done because | Episodes per hour (10 processes) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | mirror, corrections below 0.80 | 43/50 (0.74–0.93) | +10 / −5, p = 0.30 | 23/27 / 20/23 | 48/50 | 4.56 (7) | last correction did not help 33, IoU reached 14, correction limit 3 | 166 |
| `20261206-054858-D-expert-dev` | band, corrections below 0.80 | 46/50 (0.81–0.97) | +11 / −3, p = 0.057 | 25/27 / 21/23 | 49/50 | 4.18 (7) | last correction did not help 27, IoU reached 23 | 184 |
| `20261206-071228-D-expert-dev` | band, no corrections | 49/50 (0.90–1.00) | +12 / −1, p = 0.0034 | 26/27 / 23/23 | 49/50 | 3.00 (3) | folds finished 50 | 207 |
| `20261206-072657-D-expert-dev` | sleeves_first, corrections below 0.72 | 49/50 (0.90–1.00) | +12 / −1, p = 0.0034 | 27/27 / 22/23 | 49/50 | 4.14 (6) | IoU reached 48, last correction did not help 2 | 174 |
| `20261206-065817-D-expert-dev` | **band, corrections below 0.72 (selected)** | **50/50 (0.93–1.00)** | **+12 / −0, p = 0.00049** | 27/27 / 23/23 | 49/50 | 3.10 (5) | IoU reached 50 | 212 |

| Run | Inside another layer after the sleeves / left / right / hem fold / at the end, mean (episodes ≥ 1%; ≥ 2% for hem and end) | Within Connor's 5 Dec ruling | Failing conditions | IoU median (min) | MuJoCo warnings / NaN / explosions | Worst rest stretch |
| --- | --- | --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | — / 0.18% (1) / 0.27% (3) / 0.45% (0) / 0.50% (1) | yes | IoU: 7 | 0.753 (0.630) | 0 / 0 / 0 | 1.248 |
| `20261206-054858-D-expert-dev` | — / 0.20% (1) / 0.32% (4) / 0.50% (0) / 0.54% (0) | yes | IoU: 4 | 0.785 (0.688) | 0 / 0 / 0 | 1.215 |
| `20261206-071228-D-expert-dev` | — / 0.20% (1) / 0.32% (4) / 0.50% (0) / 0.50% (0) | yes | IoU: 1 | 0.774 (0.699) | 0 / 0 / 0 | 1.215 |
| `20261206-072657-D-expert-dev` | 0.17% (1) / 0.28% (4) / 0.46% (9) / 0.65% (2) / 0.65% (2) | yes | IoU: 1 | 0.827 (0.650) | 0 / 0 / 0 | 1.210 |
| `20261206-065817-D-expert-dev` | — / 0.20% (1) / 0.32% (4) / 0.50% (0) / 0.50% (0) | yes | none | 0.774 (0.723) | 0 / 0 / 0 | 1.215 |

What the runs show:

1. **Reading the grasps off the cloth fixes the tucked right sleeve.** Every expert run folds all 7 starts with the right sleeve tucked under, which the scripted fold folds none of; every band run gains the same 12 seeds over it. With corrections below 0.72, the band expert folds every start, tucked or not, and the 12 seeds it gains against none lost give p = 0.00049.
2. **The folds go in one step each.** In the three band runs no fold was redone and no earlier fold re-checked: the left, right and hem folds each finished in one two-arm step on all 50 starts (the mirror run redid the left side twice on seed 1001 after the right side fold pushed it back out; `sleeves_first` redid the sleeves step on three right-sleeve tucks). With grasp noise off, re-planning matters through where it grasps and places, not through retries; the noise-on runs (sections 5 and 6) test the retries.
3. **Corrections up to IoU 0.80 cost more than they gained.** With corrections running while the IoU was under 0.80, the first correction's IoU change on the band expert averaged +0.003 (sd 0.038; 15 of 36 lowered it), and three starts that were folded before any correction ended below the bar (seeds 1019, 1024, 1049; on the mirror expert five: 1004, 1005, 1008, 1020, 1027). A correction's outcome was close to a coin toss. So corrections were limited to rescues: only while the IoU is under 0.72, spec 1's bar plus 2 points. On these seeds that ran four corrections (seeds 1015, 1027, 1042, 1044, from IoU 0.699–0.719), all of which raised the IoU (+0.012 to +0.058), and turned the one start the folds alone left at 0.699 (seed 1027) into a fold. The threshold was chosen on these same seeds; the confirmation tests it on fresh ones.
4. **Band against mirror.** At the same planner settings (corrections below 0.80) band folds 46 and mirror 43, and before any correction 49 and 48, with band's IoU on the mean 3 points higher after each side fold (0.277 against 0.249 after the left fold, 0.431 against 0.398 after the right) and 2 points higher after the hem fold (0.775 against 0.755), as the ideal folds predicted. `sleeves_first` gives the highest median IoU (0.827 against 0.774) but one more step, and its one failure (seed 1008, a right-hem tuck at 0.669 after the folds) was not rescued; its layering is higher after each fold.
5. **Layering is within Connor's ruling for every run**, and lower than the scripted fold's after the hem fold: for the selected expert 0.50% against 1.13% on the same seeds (38 seeds lower, 9 higher, 3 equal; paired Wilcoxon signed-rank p = 1.1e-5); after the side folds 0.20% and 0.32% against 0.27% and 0.33% (p = 0.17 and 0.78). Why the hem fold crosses fewer layers is not established here (UNVERIFIED; the expert's hem fold grasps the corners where they lie and places their mirror, the scripted fold the mirror of their rest positions).
6. **Where the cloth ends up.** After the hem fold the selected expert leaves on average 25 cm² of cloth past the left edge, 26 cm² past the right and 36 cm² past the top (collar) edge, and none past the bottom: the stack ends shifted toward the collar, with a strip of target uncovered along the fold line (`footprints.png`). That shift, not the side folds, is what keeps the IoU around 0.77.
7. **Speed.** 212 episodes per hour on 10 processes for the selected expert (3.1 steps), against 192 for the scripted fold's runs on this cloth (decision 037, the same machine). The solver runs at about 89 of its 100 iterations on average in every run.

**Selection** (section 1.3's rule, applied as written): the most development successes with grasp noise off is band with corrections below 0.72 (50 of 50); its layering is within the ruling. It is the default `PlannerConfig()` from commit `ea36b97`, which the confirmation runs use unchanged.

## 5. The frozen expert with grasp noise on, development seeds (run `20261206-082625-D-expert-dev`)

The selected expert at `ea36b97`, on seeds 1000–1049, nominal material, with spec 6's miss and slip randomization on: each episode draws a miss rate and a slip rate uniformly from 0–0.3 (grasp.py's PRIOR ranges, UNVERIFIED). This run decided nothing (the selection rule counts grasp noise off); it was run before the confirmation and the expert was not changed after it.

| Folds (Wilson 95%) | Untucked / tucked | Folded before any correction | Steps, mean (max); histogram | Done because | Misses / slips / grasps | Inside another layer after left / right / hem / end, mean | IoU median (min) | Episodes per hour (10 processes) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 35/50 (0.56–0.81) | 19/27 / 16/23 | 22/50 | 5.40 (11); 3: 12, 4: 10, 5: 8, 6: 8, 7: 4, 9: 4, 10: 2, 11: 2 | IoU reached 35, last correction did not help 14, correction limit 1 | 85 / 86 / 524 | 0.20% / 0.30% / 0.49% / 0.48% (within the ruling) | 0.733 (0.530) | 142 |

No NaN, explosion, MuJoCo warning or cloth off the table; worst rest stretch 1.220. There is no scripted-fold run with grasp noise on these seeds to pair it with.

**Why it fails.** Every failure fails on IoU alone. 13 of the 15 failures leave a fold unfinished after its three steps (more than 2% of the vertices still 1.5 cm past its line), and the retries are what is weak, not the first attempts:

| Step for a fold | Steps | Fold finished after it |
| --- | --- | --- |
| first | 150 | 109 (73%) |
| second (a redo) | 41 | 12 (29%) |
| third (a redo) | 29 | 4 (14%) |

58 of the 70 redos followed a miss or a slip in the step before. A redo starts from a fold that went part of the way (a flap dropped mid-carry, or dragged by one arm only) and grasps the cloth farthest past the line toward each end, as on a flat start; from those states that finishes the fold less than a third of the time. Corrections do much of the rescuing: 22 starts are folded after the three folds and 35 at the end. Three episodes lost more than 0.02 IoU in the final settle after a correction (seeds 1003, 1011, 1024); two of them (1011: 0.733 to 0.625, 1024: 0.724 to 0.685) had reached 0.72 and ended below the bar. The step's 0.5 s settle (decision 028's) is not always enough for a stack folded back across an edge.

Success falls with the drawn rates: 10 of 11 starts with p_miss + p_slip under 0.2, 10 of 14 between 0.2 and 0.35, 15 of 25 at 0.35 or above. (Corrected on 6 Dec after review, when `figures/expert_v1.py` was made to regenerate it: the first version gave 9 of 10 and 16 of 26, a miscount.)

## 6. Confirmation (seeds 7000–7199, the frozen expert at `ea36b97`)

Run once each, in the order fixed in section 1.3, with nothing changed between them; clean trees, 10 processes, on AC power. The battery fell from 98% to 80% during (B) and to 71% by the end of (C) (the adapter did not keep up at full load; each registry line records the state at start and end), so (B)'s and (C)'s episodes per hour may be lower than on a full charge. The ideal folds on these seeds (run `20261206-085737-D-expert-ideal`, after the freeze) fold all 200 with every candidate, median IoU band 0.960, sleeves_first 0.960, mirror 0.940, as on the development seeds.

| Condition | Run | Folds (Wilson 95%) | Untucked / tucked | Folded before any correction | Steps, mean (max) | Done because | Misses / slips / grasps | IoU median (min) | Episodes per hour (10 processes) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (A) nominal material, grasp noise off | `20261206-085810-D-expert-confirm` | **194/200 (0.94–0.99)** | 101/102 / 93/98 | 188/200 | 3.21 (7) | IoU reached 193, last correction did not help 7 | 0 / 0 / — | 0.777 (0.584) | 208 |
| (B) nominal material, grasp noise on | `20261206-095549-D-expert-confirm` | **148/200 (0.68–0.80)** | 71/102 / 77/98 | 104/200 | 5.28 (12) | IoU reached 143, last correction did not help 56, step limit 1 | 336 / 244 / 2042 | 0.752 (0.392) | 152 |
| (C) decision 026's randomized material, grasp noise on | `20261206-111501-D-expert-confirm` | **135/200 (0.61–0.74)** | 66/102 / 69/98 | 99/200 | 5.25 (12) | IoU reached 131, last correction did not help 67, correction limit 1, step limit 1 | 336 / 242 / 2019 | 0.733 (0.401) | 149 |

| Condition | Inside another layer after left / right / hem / end, mean (episodes ≥ 1%; ≥ 2% for hem and end) | Within Connor's 5 Dec ruling | Failing conditions | MuJoCo warnings / NaN / explosions / off the table | Worst rest stretch |
| --- | --- | --- | --- | --- | --- |
| (A) | 0.17% (6) / 0.27% (9) / 0.48% (1) / 0.48% (1) | yes | IoU: 6 | 0 / 0 / 0 / 0 | 1.226 |
| (B) | 0.16% (7) / 0.27% (10) / 0.51% (1) / 0.53% (1) | yes | IoU: 51; IoU and area: 1 | 0 / 0 / 0 / 0 | 1.270 |
| (C) | 0.25% (15) / 0.38% (22) / 0.60% (9) / 0.61% (9) | yes | IoU: 61; IoU and area: 4 | 0 / 0 / 0 / 0 | 1.257 |

![Final footprints in the shirt's starting frame: a development success on a right-sleeve tuck, two failures from (A) and one from (B)](expert-v1/footprints.png)

**(A), grasp noise off.** 194 of 200 fresh starts folded, 95% Wilson interval 0.936–0.986, against 50 of 50 on the development seeds. This is floating grippers, not spec 8's gate: that gate needs full arms in sim, on its own frozen protocol, and no arm ran here (section 7). Every failure is on IoU alone. Four of the six end within 0.05 of the bar (0.654–0.692); the other two end at 0.618 and 0.584 (seeds 7149 and 7066). *(Corrected 7 Dec 2026, after PR #30's review: this sentence said "all six are near the bar (0.584–0.692)".)* By tuck: untucked 101/102, right sleeve 22/22, left sleeve 28/29, left hem corner 22/25, right hem corner 21/22, so the three folds still lose most on hem-corner tucks. 173 episodes took 3 steps, 18 took 4, 9 took 5–7.

- The folds alone leave 188 starts folded and 12 below 0.70. Corrections ran on 26 starts (IoU under 0.72), raised the IoU in 23 of them (first correction +0.046 on the mean, sd 0.056), rescued 7 and took one folded start below the bar (seed 7031: 0.711 to 0.654).
- Redos were rare: five starts redid a side fold (the left on 7007, 7027 and 7066, the right on 7122 and 7148); three of those folds stayed unfinished after three steps (7027, 7066, 7122), and two of those starts failed (7066, 7122).
- One final-settle drop over 0.02 (seed 7142, 0.773 to 0.732; still folded).
- After the hem fold the stack again ends shifted toward the collar: on the mean 26 cm² of cloth past the left edge, 31 cm² past the right, 36 cm² past the top, none past the bottom.

**(B), grasp noise on.** 148 of 200, 95% Wilson interval 0.675–0.796, against 35 of 50 (0.56–0.81) on the development seeds: the noise-on result holds on fresh seeds. Misses and slips hit 580 of 2,042 grasps (28%). Every failure fails on IoU (one also on area). The development run's diagnosis holds: a fold's first step finishes it 437 of 600 times (73%), a redo 72 of 163 (44%) and a third step 23 of 98 (23%); 28 of the 52 failures leave a fold unfinished after its three steps. (A step's outcome is the fold's residual after the step; section 9. *Corrected 7 Dec 2026, after PR #30's review:* this said "a third step 21 of 91" and left out 7 re-checks here and 6 in (C) whose fold the planner does not look at again. Their outcomes are now read from the trajectory's state after the step: 2 of these 7 finished their fold, and the percentages do not change.) The folds alone leave 104 starts folded; corrections bring that to 148 (46 rescued, 2 taken below the bar: 7163, 7165). One episode reached the 12-step limit. Untucked starts do no better than tucked ones here (71/102 against 77/98): the drawn grasp rates matter more than the start (38 of 43 folded with p_miss + p_slip under 0.2, 62 of 88 between 0.2 and 0.35, 48 of 69 above). One start lost the bar in the final settle after a correction (seed 7164: 0.724 to 0.663).
**(C), randomized material, grasp noise on** (reported beside (A) and (B), not used to select anything). 135 of 200, 95% Wilson interval 0.607–0.736. Each seed draws the same miss and slip rates as in (B) (the same stream, checked on all 200), so (C) against (B) isolates decision 026's material draw: 24 seeds gained and 37 lost, exact p = 0.12, so no difference is shown at this size. Layering rises with the randomized material (0.60% after the hem fold, 9 episodes at or over 2%) but stays within the ruling on the mean. The retry pattern is (B)'s: first steps finish their fold 73% of the time (437 of 600), second 40% (67 of 166), third 22% (22 of 102; corrected 7 Dec 2026 from 66 of 165 and 21 of 97, with the re-checks the log gives no outcome for read from the trajectory, section 9); 38 of the 65 failures leave a fold unfinished. The largest final-settle drop of all runs is here: seed 7014 reached IoU 0.839 after a correction and ended at 0.659.

**Reading the three together.** With grasps that always hold, the frozen expert folds 97% of fresh starts (0.936–0.986) in 3.2 steps on the mean. Spec 6's miss and slip randomization at its PRIOR ranges takes it to 74% (0.675–0.796), and the randomized material to 68% (0.607–0.736), the gap with (B) not significant. Grasp outcomes, not the cloth or the start, are what the expert has to handle next: its redo from a half-done fold.


**Clips** (`python -m training.expert.run render`; top and 3/4 views, 640 × 480, with final stills, in `media/clips/`; raw 1280 × 960 frames in `../bimanual-fold-raw/runs/<run_id>/`). Each render re-ran its source episode at `ea36b97` and reproduced it exactly: the same IoU, steps and step labels. The tree was dirty (registry `dirty: true`): it held uncommitted record files (registry and manifest lines, the new clips) and no code change, as that worktree's `git status` still shows. A dirty run decides nothing; these only make the clips. *(7 Dec 2026: the flag is true for every render line by construction. `cmd_render` reads `record_fields()` for its registry line after it has written its own clips and manifest rows, so its own outputs make the tree dirty. The third render below ran in a fresh worktree at `ea36b97` whose `git status` was empty just before the run, and its line still says `dirty: true`.)*

- `expert-v1-right-sleeve-tuck-success-{top,persp}.mp4`, run `20261206-123554-D-expert-render`: development seed 1025 (from `20261206-065817-D-expert-dev`), right sleeve tucked under, folded in 3 steps to IoU 0.76.
- `expert-v1-typical-failure-{top,persp}.mp4`, run `20261206-124819-D-expert-render`: confirmation seed 7109 (from (A)), left hem corner tucked under; the folds end at 0.69, a correction across the left edge lifts it to 0.70 and one across the top drops it back to 0.69. This is a noise-off failure, typical of (A)'s six (four within 0.05 of the bar, mostly tucked hem corners). It is not the typical failure with grasp noise on: 52 of the 58 confirmation failures in (A) and (B) have noise on, and 28 of (B)'s 52 leave a fold unfinished after its three steps (seed 7125 of (B) in `footprints.png` is one). *(6 Dec: no clip of a noise-on failure was made then; rendering needed the heavy lock, which a paused Gate B job held. Made on 7 Dec, next bullet.)*
- `expert-v1-noise-on-failure-{top,persp}.mp4`, run `20261207-023209-D-expert-render` (added 7 Dec 2026, after PR #30's review): confirmation seed 7125 from (B) (`20261206-095549-D-expert-confirm`), grasp noise on (drawn p_miss 0.18, p_slip 0.16), untucked start. It re-ran at `ea36b97` and reproduced the record exactly: IoU 0.5526, 6 steps, the same step labels. The left side fold takes all three of its steps, and the left arm's grasp misses on the first and the third; the fold ends with 2.6% of the vertices past its line, over the 2% the planner calls finished. The right side and hem folds finish in one step each (IoU 0.575 after the folds). One correction across the left edge lowers IoU to 0.558, the planner stops ("last correction did not help"), and the final settle ends at 0.553. This is the noise-on failure the paragraph above describes: a fold left unfinished after its three steps.

## 7. What this does not show

- **Spec 8's gate.** Everything here is floating grippers: mocap fingertips that teleport above the pick and follow the carry arc exactly. No IK, reach, joint limits, arm–arm or arm–table collisions, gripper geometry beyond decision 028's jaw volume, or timing of real arms. The ≥ 90% gate is measured in full-arm sim on its own frozen protocol, later; none of these numbers is a reading of it.
- **The grasp noise ranges** are grasp.py's PRIORS (miss and slip rates 0–0.3 each, UNVERIFIED until the hardware-phase grasp test).
- **Randomization beyond grasp outcomes and material** (camera, lighting, depth noise, placement error of real arms): none; the expert reads privileged vertex positions.
- **Why the expert's hem fold crosses fewer layers** than the scripted fold's (section 4, item 5).
- **Whether a longer settle after a correction** would stop the final-settle drops (sections 5 and 6). Not tried.
- **The scoop** and **un-tuck moves**: not built (decision 042).
- **The tuned corrections threshold** (0.72) was chosen on the development seeds; the confirmation is its only test on fresh seeds.
- **Spec 8's policy 1 on this planner.** The planner reads the whole vertex array, the start pose and the rest shape, not named keypoints (decision 042, option 6). Whether an adapter that predicts its inputs from the observation grid, or a planner over named keypoints, folds as often is not tested.

## 8. Reproduce

```
# tests (heavy lock: they run short episodes)
.agent/bin/heavylock .venv/bin/python -m pytest -q tests/test_expert.py
# ideal folds, development runs (commit b8dbfa1), the frozen expert (ea36b97)
python -m training.expert.run ideal --seeds 1000:1050 --sets dev=1000:1050
python -m training.expert.run sim --sequence band --planner iou_done=0.72 --seeds 1000:1050 --seed-set development --slug expert-dev
python -m training.expert.run sim --sequence band --seeds 1000:1050 --seed-set development --noise on --slug expert-dev
# confirmation (ea36b97), once
python -m training.expert.run ideal --seeds 7000:7200 --sets confirm=7000:7200
python -m training.expert.run sim --sequence band --seeds 7000:7200 --seed-set confirmation --noise off --slug expert-confirm
python -m training.expert.run sim --sequence band --seeds 7000:7200 --seed-set confirmation --noise on --slug expert-confirm
python -m training.expert.run sim --sequence band --seeds 7000:7200 --seed-set confirmation --noise on --material randomized --slug expert-confirm
# figures and tables (every table of sections 4-6 and 9; --tables-only writes no figure)
python figures/expert_v1.py --runs "label=RUN_ID;..." --footprints RUN_ID:SEED,... \
    --compare 20261206-111501-D-expert-confirm:20261206-095549-D-expert-confirm
```

Each run's registry line holds its exact configuration (planner settings, cloth record, seeds, noise, material, power state) and is tagged `run/<run_id>` at its commit; raw episodes, per-seed trajectories at every step boundary and summaries are in `../bimanual-fold-raw/runs/<run_id>/`.

## 9. Diagnostics tables (regenerated from raw logs)

Added on 6 Dec after review, so that the fold-step (redo), correction, final-settle, per-tuck, grasp-rate and (C)-against-(B) numbers of sections 4–6 regenerate from the raw episodes: the output of `figures/expert_v1.py` with the runs of sections 4–6 and `--compare` as in section 8, copied verbatim. A few counts in the text are still not in a table (which redos followed a miss or slip, the cloth past each target edge, the per-fold IoU means); they were read from the same raw episodes. All nine simulation runs, in the order of sections 4, 5 and 6.

- **Fold steps.** A step's outcome is the fold's residual in the state after the step (finished: at most 2% of the vertices more than 1.5 cm past its lines). The planner logs that residual at the next step for every step of the fold in hand. For a re-check of an earlier fold it logs it only when it redoes that fold at the next step, which needs the re-check to have failed and the fold to have an attempt left. Those outcomes are read from the trajectory's state after the step (`traj/<seed>.npz`) with the run's own planner settings.
  *Corrected 7 Dec 2026, after PR #30's post-approval review.* Until then the figure counted those re-checks as unknown and left them out (1, 7 and 6 in the mirror development run, (B) and (C)). That kept only the failed re-checks that were redone: 3 of 3 failed, against 5 of the 14 left out that finished their fold. Recomputed from the trajectories, every outcome the log gives agrees exactly (0 differences over all nine runs, largest residual difference 0). The new counts change no percentage at the precision quoted: (B) third steps 23/98 (was 21/91); (C) second 67/166 (was 66/165), third 22/102 (was 21/97); the mirror run's third 1/1 (was none). Script: `figures/expert_v1.py` (`fold_step_outcomes`, `_residual_after`).
- **Corrections.** "Rescued": not folded after the three folds, folded at the end; "taken below the bar": the reverse. A final-settle drop is the IoU lost between the last step's state and the final state.
- **Grasp rates.** Each noise-on episode's drawn p_miss + p_slip; grasps are acting arms over all steps.
- **Paired.** (C) against (B), on the same seeds and the same grasp-noise draws.

| Run | First step for a fold: finished / steps | Second (a redo) | Third (a redo) | Of these, read from the trajectory (no outcome in the log): finished / steps | Unknown (no state) | Failures leaving a fold unfinished |
| --- | --- | --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | 150/150 (100%) | 0/1 (0%) | 1/1 (100%) | 1/1 | 0 | 0 of 7 |
| `20261206-054858-D-expert-dev` | 150/150 (100%) | — | — | — | 0 | 0 of 4 |
| `20261206-071228-D-expert-dev` | 150/150 (100%) | — | — | — | 0 | 0 of 1 |
| `20261206-072657-D-expert-dev` | 197/200 (98%) | 1/3 (33%) | 1/2 (50%) | — | 0 | 0 of 1 |
| `20261206-065817-D-expert-dev` | 150/150 (100%) | — | — | — | 0 | 0 of 0 |
| `20261206-082625-D-expert-dev` | 109/150 (73%) | 12/41 (29%) | 4/29 (14%) | — | 0 | 13 of 15 |
| `20261206-085810-D-expert-confirm` | 595/600 (99%) | 1/5 (20%) | 1/4 (25%) | — | 0 | 2 of 6 |
| `20261206-095549-D-expert-confirm` | 437/600 (73%) | 72/163 (44%) | 23/98 (23%) | 2/7 | 0 | 28 of 52 |
| `20261206-111501-D-expert-confirm` | 437/600 (73%) | 67/166 (40%) | 22/102 (22%) | 2/6 | 0 | 38 of 65 |

| Run | Starts corrected | First correction's IoU change, mean (sd); raised / lowered | Rescued | Taken below the bar | Final-settle drops over 0.02 IoU: seed (last step → final; after a correction; still folded) |
| --- | --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | 45 | +0.012 (0.032); 29 / 16 | 0 | 5 (1004, 1005, 1008, 1020, 1027) | none |
| `20261206-054858-D-expert-dev` | 36 | +0.003 (0.038); 21 / 15 | 0 | 3 (1019, 1024, 1049) | none |
| `20261206-071228-D-expert-dev` | 0 | — | 0 | 0 | none |
| `20261206-072657-D-expert-dev` | 2 | -0.015 (0.005); 0 / 2 | 0 | 0 | none |
| `20261206-065817-D-expert-dev` | 4 | +0.039 (0.019); 4 / 0 | 1 (1027) | 0 | 1044 (0.759 → 0.727; yes; yes) |
| `20261206-082625-D-expert-dev` | 31 | +0.089 (0.077); 28 / 3 | 13 | 0 | 1003 (0.592 → 0.530; yes; no), 1011 (0.733 → 0.625; yes; no), 1024 (0.724 → 0.685; yes; no) |
| `20261206-085810-D-expert-confirm` | 26 | +0.046 (0.056); 23 / 3 | 7 (7027, 7070, 7072, 7142, 7143, 7156, 7194) | 1 (7031) | 7142 (0.773 → 0.732; yes; yes) |
| `20261206-095549-D-expert-confirm` | 110 | +0.072 (0.079); 94 / 16 | 46 | 2 (7163, 7165) | 7044 (0.801 → 0.760; yes; yes), 7092 (0.824 → 0.755; yes; yes), 7164 (0.724 → 0.663; yes; no) |
| `20261206-111501-D-expert-confirm` | 114 | +0.056 (0.085); 75 / 39 | 42 | 6 (7024, 7048, 7082, 7156, 7167, 7199) | 7014 (0.839 → 0.659; yes; no), 7131 (0.769 → 0.729; yes; yes), 7164 (0.634 → 0.603; yes; no) |

| Run | untucked | hem_left | hem_right | sleeve_left | sleeve_right |
| --- | --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | 23/27 | 7/7 | 6/7 | 2/2 | 5/7 |
| `20261206-054858-D-expert-dev` | 25/27 | 6/7 | 7/7 | 2/2 | 6/7 |
| `20261206-071228-D-expert-dev` | 26/27 | 7/7 | 7/7 | 2/2 | 7/7 |
| `20261206-072657-D-expert-dev` | 27/27 | 7/7 | 6/7 | 2/2 | 7/7 |
| `20261206-065817-D-expert-dev` | 27/27 | 7/7 | 7/7 | 2/2 | 7/7 |
| `20261206-082625-D-expert-dev` | 19/27 | 5/7 | 6/7 | 1/2 | 4/7 |
| `20261206-085810-D-expert-confirm` | 101/102 | 22/25 | 21/22 | 28/29 | 22/22 |
| `20261206-095549-D-expert-confirm` | 71/102 | 19/25 | 17/22 | 24/29 | 17/22 |
| `20261206-111501-D-expert-confirm` | 66/102 | 20/25 | 14/22 | 21/29 | 14/22 |

| Run | Misses / slips / grasps | Folded with p_miss + p_slip under 0.2 | 0.2 to under 0.35 | 0.35 and over |
| --- | --- | --- | --- | --- |
| `20261206-060519-D-expert-dev` | 0 / 0 / 435 | — | — | — |
| `20261206-054858-D-expert-dev` | 0 / 0 / 416 | — | — | — |
| `20261206-071228-D-expert-dev` | 0 / 0 / 300 | — | — | — |
| `20261206-072657-D-expert-dev` | 0 / 0 / 406 | — | — | — |
| `20261206-065817-D-expert-dev` | 0 / 0 / 309 | — | — | — |
| `20261206-082625-D-expert-dev` | 85 / 86 / 524 | 10/11 | 10/14 | 15/25 |
| `20261206-085810-D-expert-confirm` | 0 / 0 / 1281 | — | — | — |
| `20261206-095549-D-expert-confirm` | 336 / 244 / 2042 | 38/43 | 62/88 | 48/69 |
| `20261206-111501-D-expert-confirm` | 336 / 242 / 2019 | 37/43 | 62/88 | 36/69 |

| Run | Against | Seeds | Gained / lost, exact p |
| --- | --- | --- | --- |
| `20261206-111501-D-expert-confirm` | `20261206-095549-D-expert-confirm` | 200 | +24 / −37, p = 0.12 |
