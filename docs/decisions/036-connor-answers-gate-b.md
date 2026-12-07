# 036 — Connor's answers to the Gate B stop: flex `emp256_m0.5_2k` is the training cloth, four spec amendments to Gate B, XPBD stopped

- **Date:** 2026-12-04 (Connor's decision); recorded 2026-12-05
- **Phase:** B (spec 6: the bake-off and Gate B; spec 3 for the stop)
- **Status:** **Accepted: decided by Connor on 4 Dec 2026.**
  - It answers the stop of bimanual-fold PR #18 (decision [030](030-xpbd-cloth-backend.md): XPBD fails the stability and layering pre-checks). It accepts decision [029](029-cloth-bake-off-gate-b.md)'s candidate, flex `emp256_m0.5_2k`, as the training cloth, and amends four of Gate B's bars (`docs/SPEC.md`, Amendments).
  - **Gate B on flex under the amended bars, as of 4 Dec 2026: not passed, open on parity and the data budget.**
    - Stability: PASS.
    - Layering: PASS on the mean.
    - Throughput: now a data budget, not yet measured.
    - Browser: the live bar is dropped and the real-time factor is to be reported.
    - Depth render: out of Gate B; the heights per layer count are reported.
    - Parity: not yet measured.

    The table is in "Gate B's status under the amended bars" below.
  - *Since then (5 Dec 2026):* Connor chose the friction cloth `emp256_m0.5_2k_mu_mem256` as the training cloth (decision [037](037-connor-answers-fold-rate.md)), and Gate B is being re-run on it. See the dated paragraph at the end. *(7 Dec 2026: the re-run is done; its stability FAIL is kept on record and waived for that cloth by Connor, decision [043](043-gate-b-training-cloth-waiver.md).)*
- **Made in Connor's place:** no for the decision, the four amendments and the follow-ups. Yes for these, each marked below:
  - how his reply maps onto the stop's options and onto spec 6's rows ("Reading");
  - the one-line wording of each amendment in `docs/SPEC.md`;
  - the statement of Gate B's status under the amended bars;
  - the factual note on his parenthetical numbers;
  - the cost and risk stated for each option ("Options", added in review on 6 Dec 2026, from the evidence on record at the stop).
- **Commits / runs:** PR #18 (`training/xpbd-feasibility`). Records only: no new run, no code change for this decision. The evidence comes from:
  - Gate B on flex (decision 029): runs `20261203-094338-B-gate-fold`, `20261203-120606-B-gate-stress`, `20261203-141839-B-gate-throughput`, `20261203-164016-B-gate-depth`, `20261203-164259-B-gate-browser` and `20261203-164950-B-gate-score`;
  - the XPBD study (decision 030): runs `20261203-230032-B-xpbd-calibration`, `20261203-234816-B-xpbd-grid` and `20261204-004507-B-xpbd-grid`, and the three `B-xpbd-throughput` runs of 4 Dec;
  - the robot-sim issue for XPBD: [Gaelium/robot-sim#61](https://github.com/Gaelium/robot-sim/issues/61) (private repo).

## Context

Spec 6's bake-off takes "the first that passes Gate B": 1. MuJoCo flex, 2. XPBD in WGSL. Its fallback reads: "if neither candidate passes, stop and ask with the measured numbers. Do not lower a bar." By early 4 Dec 2026 neither candidate had passed:
- **Flex `emp256_m0.5_2k`** (decision 029, read under Connor's answers of 3 Dec) passed stability and the vertex layering bar on the mean. It failed three checks:
  - the depth render: 46.0% against 90%, under the order reading made in his place;
  - throughput: 423.8 episodes per hour on 14 processes against 500;
  - the browser: an upper bound of 0.25× real time against 0.5×.

  Parity could not be measured.
- **XPBD** (decision 030, a feasibility study on flex's 50 grid starts) failed stability and layering in every one of its 14 configurations, folded 0 of 50 starts, and was unstable at both of decision 026's hang range ends.

PR #18 stopped and asked. Its question, as asked (PR #18's stop):

> Neither bake-off candidate passes. … Which way should we go? (1) robot-sim work on the XPBD cloth: a cloth–cloth contact that does not push the layers through each other at 20–40 substeps, and a grasp attachment that holds a many-layered stack without tearing it. Then re-run this study at the new pin. (2) Take flex emp256_m0.5_2k (decision 029), which passes stability and layering but measured 417–424 episodes/h against the 500 bar. The throughput bar would be your call. (3) Another candidate.

The orchestrator relayed it to Connor in chat as Q1 of a stop report that also carried Q2 (robot-sim PR #58's shoulder grasps) and Q3 (a cloth-independent track to run meanwhile). The report is a chat message and is not in this repo. Its lettering of Q1's options is not in this repo either.

The same day, he answered Q2 and Q3 first and left Q1 waiting:
- **Q2, option (d):** PR #58's tests check only what works, and the jaws catching flat cloth on a tilted pinch becomes a Gate C check. That is already in `docs/SPEC.md`'s Amendments, 4 Dec, from decision [031](031-cloth-gripper.md).
- **Q3:** run the cloth-independent Phase C and E track meanwhile.

He then answered Q1 as quoted below.

### Connor's reply to Q1, verbatim

> Answer: (c). Flex emp256_m0.5_2k is the training cloth. Record these as spec amendments (Connor's decision, 4 Dec 2026):
> 1. Throughput: replace "≥ 500 episodes/h" with a data budget: Phase D's planned episodes must fit in 48 hours of Mac compute, measured.
> 2. Browser: drop the 0.5× live bar from Gate B. Flex runs in Simulo's worker; S1 runs there headless, in parallel; the demo plays logged episodes at 1×. Report the real-time factor.
> 3. Depth render: drop it from Gate B. Keep reporting heights per layer count, randomize a height scale and offset in Phase D's observations, and compare against real folded-shirt captures in the hardware phase.
> 4. Parity stays. Build flex into Simulo's worker (vertex streaming, the bending repairs, the collision patches) and measure it.
> Before Phase D, find out why the patch configurations fold less often (35% vs elliptic_margin's 78%, always on footprint IoU). Test first: emp256_m0.5_2k with elliptic cones and decision 026's cloth-cloth friction (0.404) on 50 seeds. Then score ideal kinematic folds with the metric to rule it out. The expert's ≥ 90% gate stands.
> Stop XPBD work in this run. Write up the findings and the stale-contact lead as a robot-sim issue for later.

He added that any action on it can wait until the run's current phases are done. His words, as the orchestrator's own record of his reply gives them: "Any action on this can wait until our current phases are done". This records item's brief paraphrased them.

## Options

The stop's three options (PR #18's question, quoted above), with cost and risk from the evidence below:

1. **(1) robot-sim work on the XPBD cloth, then decision 030's study again at the new pin.** Cost: a cloth–cloth contact in robot-sim that does not push the layers through each other at 20–40 substeps, a grasp attachment that holds a many-layered stack without tearing it, the study re-run, then Gate B on XPBD. Risk: XPBD failed stability and layering in all 14 configurations (best 20 of 50 stable, no episode under 1% after any fold, 0 of 50 folds); the cause is a lead, not a finding ([robot-sim#61](https://github.com/Gaelium/robot-sim/issues/61)); both of decision 026's hang range ends were unstable, a stop-and-ask of its own.
2. **(2) Flex `emp256_m0.5_2k`** (decision 029). Cost: as written, Gate B's throughput (423.8 against 500 per hour), browser (an upper bound of 0.25× against 0.5×) and depth render (46.0% against 90%) fail, so those bars become Connor's call; parity needs flex built into Simulo's worker. Risk: it folds 8 of 50 grid seeds on nominal material and 35% of Gate B's randomized fold episodes, a gap to the expert's ≥ 90% gate that nobody had explained yet.
3. **(3) Another candidate.** None was named. Cost: a new backend and its own feasibility study. Risk: unmeasured.

Connor chose (2), as "(c)" in the chat report's lettering (see "How the reply maps onto the question").

## Evidence

- **Flex `emp256_m0.5_2k`, Gate B under his 3 Dec readings** (decision 029; floating grippers, robot-sim `6ff624c`, seeds 20000–21999):
  - stability 2,000 of 2,000 and layering 0.26% / 0.34% / 0.82% on the mean after the three folds (run `20261203-164950-B-gate-score`);
  - throughput 423.8 episodes per hour on 14 processes (`20261203-141839-B-gate-throughput`);
  - browser upper bound 0.25× real time (`20261203-164259-B-gate-browser`);
  - depth render 46.0% of pixels under the order reading (`20261203-164016-B-gate-depth`);
  - parity not measurable (no flex in Simulo on 3 Dec).
- **XPBD** (decision 030; robot-sim `f84c02d`, the flex grid's seeds 1000–1049; [study](../studies/xpbd-feasibility.md)):
  - stability and layering fail in all 14 configurations; the recommended `s40_cal_detect4` keeps 5 of 50 stable and averages 77.1% / 85.3% / 90.4% inside another layer after the three folds; 0 of 50 fold (runs `20261203-234816-B-xpbd-grid`, `20261204-004507-B-xpbd-grid`);
  - the hang calibration reaches decision 026's range only at 40 substeps (`20261203-230032-B-xpbd-calibration`);
  - throughput 632–1,305 episodes per hour as measured, upper bounds because 87.5–100% of those episodes exploded and dropped out of later commands (the three `B-xpbd-throughput` runs of 4 Dec).
- "Gate B's status under the amended bars" below restates flex's numbers against the bars as amended.

## How the reply maps onto the question

| Connor's words | What it decides | Whose reading |
| --- | --- | --- |
| "Answer: (c). Flex emp256_m0.5_2k is the training cloth." | The bake-off ends with flex `emp256_m0.5_2k` (decision 029's configuration) as the training cloth | Connor's. **Reading** (the agent's): "(c)" is the chat report's letter for the option whose content he restates, PR #18's option (2) |
| "Record these as spec amendments" and items 1–4 | Four amendments to Gate B (spec 6), one line each at the top of `docs/SPEC.md`; the spec text stays verbatim | Connor's; the one-line wording is the agent's |
| "Before Phase D, find out why the patch configurations fold less often … Test first … Then score ideal kinematic folds" | A follow-up study before Phase D, in his order: his friction test on 50 seeds, then ideal kinematic folds scored by the metric | Connor's |
| "The expert's ≥ 90% gate stands." | Phase D's expert bar (spec 8: "≥ 90% Tier-1 success in full-arm sim before any student training") does not move | Connor's |
| "Stop XPBD work in this run. Write up the findings and the stale-contact lead as a robot-sim issue for later." | XPBD is not adopted and no XPBD work continues in this run; the findings go to a robot-sim issue | Connor's. The issue is [robot-sim#61](https://github.com/Gaelium/robot-sim/issues/61); its wording is the agent's |
| (not mentioned) | robot-sim PR #58 (XPBD in Simulo) | The orchestrator parked it as a draft on 4 Dec; it is not merged. **Reading** (the orchestrator's), from "Stop XPBD work" |

## What each amendment changes, and what stays

### 1. Throughput becomes a data budget

- **Before.** Spec 6's Gate B row: "Headless throughput: ≥ 500 floating-gripper Tier-1 episodes per hour across all cores".
- **After.** Phase D's planned episodes must fit in 48 hours of Mac compute, measured.
- **What stays.** It runs on this Mac (Gate B's "M5 Pro"), and the budget is "measured" (his word). *(Clarified 7 Dec 2026, after PR #18's review.)* This record first said "It is measured, not extrapolated". "Not extrapolated" is not in his reply or in spec 6. It is decision 029's 3 Dec reading of the old throughput bar, made in Connor's place and carried over here: a rate measured on one process count is never extrapolated to a process count that was not run (the report's Gate B readings, "Throughput"). It says nothing about the episode count: whether "measured" allows a measured rate multiplied by Phase D's planned episodes, or needs the plan's own compute time, is not settled by his words (next bullet).
- **Not settled by his words.** What counts as Phase D's plan, how its compute is measured, and the process count. Decision 029's 3 Dec reading lets a throughput measurement use more than 10 processes under the memory guard; the 10-process cap holds for every other job. The item that measures the budget states its own choice. Under decision 029's rule ("Not made in Connor's place: any reading that loosens a bar"), that item cannot choose a looser reading on its own, such as a measured rate times the planned episodes in place of the plan's measured compute time; a looser reading is Connor's answer to give. *(Added 7 Dec 2026, after PR #34's review.)*
- **The rate on record.** 423.8 episodes per hour on 14 processes, for flex `emp256_m0.5_2k` on Gate B's 1,000 fold episodes (run `20261203-141839-B-gate-throughput`); 421.2 on 10 processes. As arithmetic only, not a measurement of the budget: 48 h × 423.8 per hour is about 20,300 episodes.

### 2. The browser's live bar leaves Gate B

- **Before.** "The two-arm fold scene runs at ≥ 0.5× real time in Chrome".
- **After.** No longer a Gate B bar:
  - flex runs in Simulo's worker;
  - S1 runs there headless, in parallel;
  - the demo plays logged episodes at 1×;
  - the real-time factor is reported.
- **What stays.**
  - S1 is still measured in Simulo: spec 1's gates table, "S1 Tier-1 fold | Simulo, 50 held-out seeds, full randomization | ≥ 80% success". His words say where and how it runs, not its bar.
  - Decision 029's 3 Dec upper bound (0.25×, run `20261203-164259-B-gate-browser`) stays on record. It is not a bar any more.

### 3. The depth render leaves Gate B

- **Before.** The Layering row's second clause: "a depth render of the folded shirt shows the expected layer count".
- **After.** Not a Gate B bar. Three things replace it:
  - the heights per layer count are still reported (run `20261203-164016-B-gate-depth`);
  - Phase D randomizes a height scale and offset in its observations;
  - the hardware phase compares real folded-shirt captures against them.
- **What stays.**
  - The Layering row's first clause, "After each fold, < 1% of vertices inside another layer", read on the mean over episodes (Connor's 3 Dec answer 2, decision 029).
  - Decision 029's two depth readings and their numbers stay on record as measurements: 46.0% of pixels under the order reading, 17.6% under the protocol's D = E rule.
  - Decision [034](034-depth-pipeline.md)'s depth pipeline is not affected. It is E1's, not Gate B's.

### 4. Parity stays

- **The bar does not change.** "Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes".
- **What it needs.** Flex is built into Simulo's worker, with the vertex streaming, the bending repairs (the stencil-order fix and the seam hinges of decision 028) and the collision patches, and parity is measured there. Spec 6 already asked that "the worker must stream flex vertices to the renderer".

### What does not move

*"No other bar moves" is the agent's reading of his reply, not his words: his reply amends four bars and says that the expert's gate stands, and names no other bar (clarified 7 Dec 2026, after PR #18's review).*

- **No other bar.** These stay:
  - Gate B's stability row (2,000 randomized episodes, no NaN, explosion or solver halt, worst edge stretch < 1.3× at rest);
  - Gate B's vertex layering clause;
  - parity;
  - every S, T, R and Phase C/E gate;
  - Connor's 3 Dec readings of Gate B (decision 029: process count for throughput, the mean, off-table apart from stability).
- **The expert's ≥ 90% gate stands** (his words).
- **The real fit stays in the hardware phase:** hang sag within 1.5 cm RMS, bending length within 20%.
- **Spec 6's "full arms for every gate"** is not touched by his words. Decision 029 ran Gate B with floating grippers and lists full arms as not run. That stays an open item of Gate B, not a reading made here.
- **No frozen number, seed set, held-out seed or randomization range changes.**

## Follow-ups, in his order

Each waited until the design-phase run's current phases were done (his words above). What has happened since is in the dated paragraph at the end.

1. **Data budget** (amendment 1): measure Phase D's planned episodes against 48 hours of Mac compute.
2. **Browser** (amendment 2): flex in Simulo's worker, S1 headless there in parallel, the demo from logged episodes at 1×, the real-time factor reported.
3. **Depth** (amendment 3): heights per layer count reported; a height scale and offset randomized in Phase D's observations; real folded-shirt captures in the hardware phase.
4. **Parity** (amendment 4): build flex into Simulo's worker (vertex streaming, the bending repairs, the collision patches) and measure it.
5. **Before Phase D, the fold rate:** why the patch configurations fold less often.
   - First his test: `emp256_m0.5_2k` with elliptic cones and decision 026's cloth–cloth friction (0.404) on 50 seeds.
   - Then ideal kinematic folds scored by the metric.
6. **XPBD:** stopped in this run. The findings and the stale-contact lead go to a robot-sim issue for later: [robot-sim#61](https://github.com/Gaelium/robot-sim/issues/61), opened 5 Dec 2026.

## Gate B's status under the amended bars, as of 4 Dec 2026

Flex `emp256_m0.5_2k`, floating grippers, robot-sim `6ff624c`, Gate B's 2,000 episodes on seeds 20000–21999. Stated by this record (made in Connor's place). No number here is new: each comes from decision 029's runs.

| Check (spec 6, as amended) | Bar | Status on 4 Dec 2026 | Run |
| --- | --- | --- | --- |
| Stability | 2,000 randomized episodes with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest. A shirt off the table is reported apart (3 Dec answer 4) | **PASS**: 2,000 of 2,000 (1,000 folds, 500 pick-and-place, 500 drops); 0 numerical failures; worst rest stretch 1.287; one dropped shirt left the table (seed 21744) and 180 ended partly off, reported apart | `20261203-164950-B-gate-score` (scoring `20261203-094338-B-gate-fold` and `20261203-120606-B-gate-stress`) |
| Layering, vertices | After each fold, < 1% of vertices inside another layer, on the mean over episodes (3 Dec answer 2) | **PASS** on the mean: 0.26% / 0.34% / 0.82% after folds 1 / 2 / 3; per episode, 58 / 77 / 230 of 1,000 at or over 1%, 244 after at least one fold (reported) | `20261203-164950-B-gate-score` |
| Throughput (amendment 1) | Phase D's planned episodes fit in 48 hours of Mac compute, measured | **Not yet measured**: Phase D's episode plan does not exist yet. The measured rate it will use: 423.8 episodes per hour on 14 processes. *(Note, 7 Dec 2026, after PR #34's post-approval review: how the data budget is measured is not settled (amendment 1, "Not settled by his words", above), so no rate is the budget's rate yet, and 423.8 per hour is the 3 Dec cloth `emp256_m0.5_2k`'s. The training cloth `emp256_m0.5_2k_mu_mem256` (decision 037) ran about 196 floating-gripper fold episodes per hour on 10 processes (the 3 Dec cloth: 421.2 on 10): 196.1 on one clean 100-episode chunk (run `20261205-232834-B-gate-fold`, Gate B seeds 20000–20099, mains power, no other heavy job), PR #33's measurement in its Gate B re-run ([study](../studies/gate-b-friction.md), speed).)* | `20261203-141839-B-gate-throughput` (the rate) |
| Browser (amendment 2) | Not a bar: the real-time factor is reported | **Live bar dropped.** The real-time factor is to be reported once flex runs in Simulo's worker. The 3 Dec upper bound, 0.25×, stays on record | `20261203-164259-B-gate-browser` (the bound) |
| Depth render (amendment 3) | Not a bar: the heights per layer count are reported | **Out of Gate B.** The heights per layer count are reported (46.0% under the 3 Dec order reading, on record) | `20261203-164016-B-gate-depth` |
| Parity (amendment 4) | Simulo and headless agree on ≥ 90% of 50 episodes | **Not yet measured**: flex was not in Simulo's worker on 4 Dec | — |
| Real fit | Hang sag within 1.5 cm RMS, bending length within 20% | Hardware phase | — |

**So on 4 Dec, Gate B on flex was not passed.** It was open on parity and the data budget. Full arms were not run (spec 6, "Two modes").

## A note on his parenthetical numbers

Reading made in Connor's place, and only a note: it changes nothing he decided. "35% vs elliptic_margin's 78%, always on footprint IoU" checks against the records like this:
- **35%** is 350 of 1,000 successes in Gate B's fold run `20261203-094338-B-gate-fold`: randomized material, seeds 20000–20999.
- **78%** is `elliptic_margin`'s 39 of 50 in decision 028's grid `20261202-182144-B-flex-grid`: nominal material, seeds 1000–1049.
- **So the two numbers come from different experiments.** Like for like, on nominal material, `emp256_m0.5_2k` folds 8 of 50 on the grid's seeds (`20261203-040747-B-flex-layer-grid`) and 21 of 50 on seeds 6000–6049 (`20261203-051216-B-flex-layer-replicate`). `elliptic_margin` folds 39 and 36 of 50 on those seeds (`20261203-052359-B-flex-layer-replicate`).
- **"Always on footprint IoU" holds.** Every failed episode of the patch configurations fails the IoU condition. In Gate B's fold run, 26 of the 650 failures also fail the area condition (area ratio over 0.40), and none fails on the table or the step count.
- **What his test changes.** Elliptic cones were already on in `emp256_m0.5_2k`, and decision 026's 0.404 was already in its MJCF, inactive at contact dimension 1. So his test changes one setting: the cloth's contact dimension, from 1 to 3.

The flex fold-rate study ([`docs/studies/flex-fold-rate.md`](../studies/flex-fold-rate.md), section 0 and "Contact settings"; PR #26) established all of this from the records.

## Decision

Connor ended the bake-off with flex `emp256_m0.5_2k` (decision 029's configuration) as the training cloth, PR #18's option (2). He amended Gate B four ways: throughput becomes a data budget (Phase D's planned episodes fit in 48 hours of Mac compute, measured); the 0.5× live browser bar leaves Gate B (the real-time factor is reported); the depth render leaves Gate B (heights per layer count reported, a height scale and offset randomized in Phase D, real folded-shirt captures in the hardware phase); parity stays. The expert's ≥ 90% gate stands, and no other bar moves (the agent's reading; see "What does not move"). XPBD work stops in this run, with its findings and the stale-contact lead kept in robot-sim#61, and before Phase D the fold rate is examined, his friction test first. His reply gives no reason beyond the amendments themselves, and this record does not supply one.

## Since then (5 Dec 2026)

Added on 5 Dec 2026. It does not rewrite his decision above.
- **The fold-rate study** (PR #26, merged; [`docs/studies/flex-fold-rate.md`](../studies/flex-fold-rate.md)) found that the patch cloth's cloth–cloth friction was inactive at contact dimension 1.
  - At dimension 3 the 64 MB MuJoCo arena overflowed. With a 256 MB arena, friction raised the scripted fold from 8 to 38 of 50 (run `20261204-194012-B-flex-fold-rate`).
  - The cost: 1.13% of vertices inside another layer after the hem fold on the mean, and 192 against 407 episodes per hour on 10 processes.
  - Ideal kinematic folds pass the metric on 50 of 50 starts (`20261204-200649-B-flex-ideal-fold`), so the metric is not the cause.
- **Flex in Simulo.** Flex `emp256_m0.5_2k` was built into Simulo's worker and a headless runner, `flex-run` (robot-sim PR #60, decision 038, `feat/bimanual-fold` at `de51b86`).
- **Parity** was measured on `emp256_m0.5_2k` on nominal material: **FAIL, 40 of 50 agree** against 45 (decision [040](040-gate-b-parity-protocol.md), run `20261205-130047-B-gate-parity`).
  - flex-run stepped at 0.12× real time per process on 10 processes ([`docs/studies/flex-parity.md`](../studies/flex-parity.md), section 4).
  - Connor keeps that result as a check of the port.
- **The training cloth changed.** On 5 Dec 2026 Connor chose the friction cloth `emp256_m0.5_2k_mu_mem256` as the training cloth: `emp256_m0.5_2k` with cloth contacts at contact dimension 3, so decision 026's μ 0.404 acts, and a 256 MB arena. This is decision [037](037-connor-answers-fold-rate.md), written by another item (PR #29).
  - He also ruled the layering bar: under 1% after each side fold, as written, and a 2% mean after the hem fold.
  - Gate B is being re-run on that cloth as amended here. Its parity result must come from that cloth; reusing the `gateB_parity` seeds is fine.
  - *(Added 7 Dec 2026.)* He also said where the expert's script work goes: "Do the script work toward the expert's 90% on this cloth. One candidate: fold the sleeves back into the band." (decision 037). That work is expert v1, decision [042](042-expert-v1.md) (PR #30), in floating-gripper mode on training seeds. It is not spec 8's ≥ 90% gate, which is measured in full-arm sim on its own frozen protocol.
- **The iteration-cap check** of decision 037 (added 6 Dec 2026), on seeds 1000–1049 with the solver's cap at 200 (run `20261205-205439-B-friction-iter-check`): folds hold (41 of 50 against 38) and crossings do not fall (the hem fold's mean 0.92% against 1.13%, Wilcoxon p = 0.21). So the cap is not behind the hem fold's crossings, and the check did not stop the re-run.
- **This record's 4 Dec status table is not re-read for the new cloth.** Gate B's re-run decides it.
- *(Added 7 Dec 2026.)* **Gate B's re-run on the training cloth** (PR #33, run `20261207-013123-B-gate-score`, [study](../studies/gate-b-friction.md)): stability FAIL, 1,997 of 2,000 (3 fold episodes rest at 1.306–1.322× against < 1.3×); layering PASS on the 5 Dec ruling (0.283% / 0.412% / 1.410%). The run stopped and asked, as "What would reverse it" below says. Connor kept the FAIL on record and waived it for that cloth only, with a stretch flag on Phase D's episodes (decision [043](043-gate-b-training-cloth-waiver.md)). No bar moved.

## What would reverse it

- **Only Connor.** The training cloth, the four amendments and stopping XPBD are his. The agent does not change them.
- **Gate B's re-run on the training cloth falling short** of a bar as amended here (or by decision [037](037-connor-answers-fold-rate.md)) is a failed gate after the bake-off's fallback. The run stops and asks (spec 3). It does not lower a bar.
- **XPBD.** A robot-sim fix for [robot-sim#61](https://github.com/Gaelium/robot-sim/issues/61), followed by decision 030's study passing at a new pin, would be a reason to ask Connor again, not to switch on its own.
- **The hardware-phase refit** (RULES: the one planned change) replaces the material priors with measurements and re-runs every sim gate, Gate B included.
