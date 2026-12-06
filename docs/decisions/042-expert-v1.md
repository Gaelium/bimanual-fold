# 042 — Expert v1: a re-planning keypoint planner that reads its grasps off the cloth as it lies, folds the sleeves back into the band, and corrects only below the bar (floating grippers, training cloth)

- **Date:** 2026-12-06
- **Phase:** D (spec 8, Expert and data)
- **Status:** Accepted for this item (made in Connor's place). Frozen at `ea36b97` for the confirmation; measured on training seeds in floating-gripper mode only. **The ≥ 90% gate is not measured here**: spec 8 measures it in full-arm sim on its own frozen protocol, later.
- **Made in Connor's place:** yes, for everything below except two things that are his: the training cloth `emp256_m0.5_2k_mu_mem256` and "do the script work toward the expert's 90% on this cloth. One candidate: fold the sleeves back into the band" (his 5 Dec 2026 answer, recorded as decision 037). Not decided here: anything about full-arm execution, the student, data generation or the data budget, and none of decision 031's six questions.
- **Commits / runs:** branch `training/expert`. Study: [expert-v1.md](../studies/expert-v1.md) (protocol committed at `9099cde` before any expert episode ran). Development runs `20261206-054849-D-expert-ideal`, `20261206-054858-D-expert-dev` (band), `20261206-060519-D-expert-dev` (mirror), `20261206-065817-D-expert-dev` (band, corrections below 0.72: the selected expert), `20261206-071228-D-expert-dev` (band, no corrections), `20261206-072657-D-expert-dev` (sleeves_first), `20261206-082625-D-expert-dev` (the selected expert at `ea36b97`, grasp noise on). Confirmation runs, at `ea36b97`: `20261206-085737-D-expert-ideal` (ideal folds), `20261206-085810-D-expert-confirm` (A: noise off), `20261206-095549-D-expert-confirm` (B: noise on), `20261206-111501-D-expert-confirm` (C: randomized material, noise on); clips `20261206-123554-D-expert-render`, `20261206-124819-D-expert-render`. Each run's registry line is tagged `run/<run_id>`.

## Context

Spec 8: "**Expert:** a scripted planner that reads keypoint vertices from the simulator, plans the three folds (plus un-tuck moves, and flattening moves for Tier 2), and re-plans after every step. It must reach ≥ 90% Tier-1 success in full-arm sim before any student training; it bounds the student." The step is spec 8's primitive: "For each arm: act or wait, pick point, grasp yaw, grasp mode (scoop along the table or pinch from above), place point and lift height. A "done" output ends the episode; the limit is 12 steps."

Decision 028's scripted fold is the precursor: it reads keypoint vertices, plans the three folds in the shirt's starting frame from the rest shape and runs them open loop. On the training cloth it folds 38 of the 50 study seeds (run `20261204-194012-B-flex-fold-rate`). Its failures are not spread evenly: it folds 26 of 27 untucked starts, 12 of 23 tucked ones, and none of the 7 with the right sleeve tucked under, because it places the sleeve at the mirror of the sleeve tip's rest position, which over-pulls a tucked sleeve (flex fold-rate study, section 3).

## Options

**1. What the expert reads and when.**
1. *Decision 028's plan:* keypoints from the rest shape, the three folds planned once, open loop.
2. *Re-plan after every step from the cloth's state:* grasps are the cloth farthest past each fold line toward each end of the line, places mirror each grasp's current position across the line; a fold is redone while more than 2% of the vertices lie 1.5 cm past its line (at most 3 steps per fold), and an earlier fold that has come back out is redone before the next fold starts. **Chosen** (spec 8 asks for it, and it is what removes the right-sleeve-tuck failure).

**2. Fold sequence** (study section 2).
1. *`mirror`:* every place is the grasp's mirror across its line.
2. *`band`* (Connor's candidate): as `mirror`, but a side-fold place past the far side of the band [−W/4, W/4] is folded back into it. **Chosen.**
3. *`sleeves_first`:* both sleeves in at the body's sides first (one two-arm step), then as `band`.

**3. Corrections after the three folds** (fold back cloth that lies past an edge of the target rectangle).
1. *None:* "done" after the hem fold.
2. *While spec 1's IoU on the current state is under 0.80* (the first setting).
3. *Only while the IoU is under 0.72, spec 1's bar of 0.70 plus 2 points* (a rescue). **Chosen.**

**4. Un-tuck moves.** Spec 8 lists them. *None in v1* (**chosen**): a tucked sleeve or corner is folded with its side as it lies, and tucked starts are reported apart. On the development seeds the selected expert folds all 23 tucked starts without one. On the confirmation seeds with grasp noise off, 5 of its 6 failures are tucked starts (93/98 tucked against 101/102 untucked; Fisher exact p = 0.11), three of them with the left hem corner tucked: a hint, not yet evidence, that an un-tuck move would pay.

**5. Grasp mode.** The step carries pinch or scoop; the floating executor models the pinch only (the attachment grasp is a pinch from above) and refuses a scoop. Nothing in v1 asks for one.

## Evidence

Development seeds 1000–1049, nominal material, grasp noise off, 10 processes, clean trees (study section 4). Baseline: decision 028's scripted fold on the same seeds and cloth, 38 of 50 (run `20261204-194012-B-flex-fold-rate`).

| Expert | Run | Folds (Wilson 95%) | Folded before any correction | Gained / lost against the scripted fold, exact p | Steps, mean (max) |
| --- | --- | --- | --- | --- | --- |
| mirror, corrections below 0.80 | `20261206-060519-D-expert-dev` | 43/50 (0.74–0.93) | 48 | +10 / −5, p = 0.30 | 4.56 (7) |
| band, corrections below 0.80 | `20261206-054858-D-expert-dev` | 46/50 (0.81–0.97) | 49 | +11 / −3, p = 0.057 | 4.18 (7) |
| band, no corrections | `20261206-071228-D-expert-dev` | 49/50 (0.90–1.00) | 49 | +12 / −1, p = 0.0034 | 3.00 (3) |
| sleeves_first, corrections below 0.72 | `20261206-072657-D-expert-dev` | 49/50 (0.90–1.00) | 49 | +12 / −1, p = 0.0034 | 4.14 (6) |
| **band, corrections below 0.72** | `20261206-065817-D-expert-dev` | **50/50 (0.93–1.00)** | 49 | **+12 / −0, p = 0.00049** | 3.10 (5) |

- **Re-planning from the cloth as it lies** folds all 7 right-sleeve tucks (the scripted fold: 0 of 7) in every expert run; the band runs gain the same 12 seeds.
- **Band over mirror:** the ideal folds rank band 2 points of median IoU above mirror (0.961 against 0.944, run `20261206-054849-D-expert-ideal`, all three candidates 50/50); in simulation band folds 46 to mirror's 43 at the same settings, with its IoU 3 points higher after each side fold. `sleeves_first` matches band's ideal geometry, costs a step and folds 49.
- **Corrections:** run up to IoU 0.80, a correction's IoU change averaged +0.003 (sd 0.038; 15 of 36 lowered it) and three starts folded before any correction ended below the bar. Limited to IoU under 0.72, four corrections ran, all raised the IoU, and the one start the folds left at 0.699 (seed 1027) was rescued. The threshold was tuned on these seeds.
- **Layering** stays within Connor's 5 Dec ruling: 0.20% / 0.32% after the side folds, 0.50% after the hem fold (the scripted fold 1.13% on the same seeds; 38 lower, 9 higher, Wilcoxon p = 1.1e-5).
- **Grasp noise on** (run `20261206-082625-D-expert-dev`, the frozen expert): 35/50 (0.56–0.81). First attempts finish their fold 73% of the time, redos 29% and 14%; 13 of the 15 failures leave a fold unfinished after its three steps.

Confirmation, seeds 7000–7199 (fresh, fixed before the first episode), the frozen expert at `ea36b97`, run once each (study section 6):

| Condition | Run | Folds (Wilson 95%) | Folded before any correction | Steps, mean (max) | Inside another layer after the hem fold, mean |
| --- | --- | --- | --- | --- | --- |
| (A) nominal, grasp noise off | `20261206-085810-D-expert-confirm` | **194/200 (0.936–0.986)** | 188 | 3.21 (7) | 0.48% |
| (B) nominal, grasp noise on | `20261206-095549-D-expert-confirm` | **148/200 (0.675–0.796)** | 104 | 5.28 (12) | 0.51% |
| (C) randomized material, grasp noise on | `20261206-111501-D-expert-confirm` | 135/200 (0.607–0.736) | 99 | 5.25 (12) | 0.60% |

On (A), corrections below 0.72 rescued 7 starts and took 1 below the bar. On (B) and (C), redos finish their fold 44% and 41% of the time against 73% for first steps, and 28 of 52 and 38 of 65 failures leave a fold unfinished. Every failure in every run fails on IoU (five also on area); no run had a NaN, an explosion, a MuJoCo warning or cloth off the table.

## Decision

Expert v1 is the re-planning keypoint planner of option 1.2 with Connor's band sequence (2.2), corrections only while spec 1's IoU is under 0.72 (3.3), no un-tuck moves (4) and the pinch only (5). It is `PlannerConfig()`'s defaults at `ea36b97`, selected on the development seeds by the study's rule fixed before the first episode (most successes with grasp noise off), and confirmed once on 200 fresh training seeds. In floating-gripper mode on the training cloth it folds 194 of 200 with grasp noise off (0.936–0.986) and 148 of 200 with spec 6's miss and slip randomization on (0.675–0.796), and 135 of 200 (0.607–0.736) with decision 026's randomized material as well. These are not spec 8's gate, which is ≥ 90% in full-arm sim on its own frozen protocol.

Its known weakness is a redo from a half-done fold: with grasp noise on, a fold's first step finishes it 73% of the time, a second step 29–44% and a third 14–23%. That is the next item's work, not a reason to change v1 after its confirmation.

## What would reverse it

- **Full-arm execution.** If the arms cannot reach the band places, the lift arcs or the waiting-arm park without collision, the sequence, the lift or the arm assignment changes for the full-arm expert.
- **A better redo.** An expert v2 whose redo from a half-done fold raises the noise-on success on fresh seeds replaces option 1.2's redo rule (same seeds protocol: develop on 1000–1049, confirm on fresh seeds).
- **Corrections.** If on a larger set the rescues below 0.72 take more folded starts below the bar than they lift above it (on the confirmation with noise off: 7 rescued, 1 taken below), corrections go back to option 3.1.
- **The sequence.** `sleeves_first` has the higher median IoU (0.827 against 0.774 on the development seeds) at one more step; if margin above the bar matters more than steps (for example under full-arm placement error), it is the candidate to try first.
- **Un-tuck moves.** If tucked starts stay over-represented among failures on more seeds (5 of 6 in the confirmation with noise off), an un-tuck move comes in, as spec 8 lists.
- **Grasp noise ranges.** The miss and slip ranges are PRIORS; the hardware-phase grasp test's rates replace them, and the noise-on numbers with them.
