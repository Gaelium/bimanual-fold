# Expert v1: a re-planning keypoint planner on the training cloth, floating grippers

Phase D, first step toward spec 8's expert. Spec 8: "a scripted planner that reads keypoint vertices from the simulator, plans the three folds (plus un-tuck moves, and flattening moves for Tier 2), and re-plans after every step. It must reach ≥ 90% Tier-1 success in full-arm sim before any student training." Connor's 5 Dec 2026 answer ([decision 037](../decisions/037-connor-answers-fold-rate.md), his own words): "Do the script work toward the expert's 90% on this cloth. One candidate: fold the sleeves back into the band. The ideal folds score higher with it."

This item builds the expert in floating-gripper mode on the training cloth `emp256_m0.5_2k_mu_mem256` and measures it on training seeds. It does **not** measure the ≥ 90% gate: that gate is measured in full-arm sim on its own frozen protocol later. Full-arm execution, the student, data generation and the data budget are later items.

Code: `training/expert/` (`primitive.py` spec 8's step, `planner.py` the planner, `episode.py` the floating executor and the episode, `run.py` the runs, ideal folds and clips); tests `tests/test_expert.py`; figures `figures/expert_v1.py`. Nothing in the cloth, the scene, the grasp model, decision 028's gripper timing, the metric or any bar changed.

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

**The planner** (`planner.py`) reads the cloth's vertex positions after every step (privileged state; the expert may use it, the student may not) and turns them into the shirt's starting frame. For each fold line (decision 005's: x = −W/4, x = +W/4, y = 0):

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
