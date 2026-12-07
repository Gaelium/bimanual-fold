# 043 — Gate B on the training cloth: the stability FAIL kept on record and waived for `emp256_m0.5_2k_mu_mem256` (Connor, 7 Dec 2026); the Phase D stretch flag

- **Date:** 2026-12-07
- **Phase:** B (spec 6, Gate B), and D (spec 8: the expert's and DAgger's episodes)
- **Status:** **Accepted: decided by Connor on 7 Dec 2026** (answer 1 of his answers that day, option (c) of PR #33's stop). Gate B's stability result on the training cloth stays **FAIL** on record: 1,997 of 2,000 episodes stable, where the bar needs all 2,000 (run `20261207-013123-B-gate-score`), and is **waived for `emp256_m0.5_2k_mu_mem256` only**. The Phase D stretch flag below is defined here and is not built here: the expert v2 item and Phase D's data-generation item build and enforce it.
- **Made in Connor's place:** no for the waiver, the cloth it covers, flagging every Phase D episode (expert and DAgger) with an edge over 1.3× at rest, leaving flagged episodes out of training, and the 1% stop. Yes for how they are read, each marked **Reading** below: "over 1.3×" read as Gate B's own boundary (at or over 1.3×); the stretch reading and where it is taken; which episodes the rule covers; what "out of training" covers; the 1% stop's denominators, its minimum of two flagged episodes and when it is checked; what "stop" means; how far the waiver reaches beyond this result; and the reasons to ask him again.
- **Commits / runs:** PR #33 (branch `training/gate-b-friction`). Harness `training/cloth/gate_b.py --cloth emp256_m0.5_2k_mu_mem256`; every chunk ran from bimanual-fold `17eaa2b` (plus the chunks' registry-line commits) at robot-sim `de51b86`, clean trees. Runs: the gate-deciding line `20261207-013123-B-gate-score` over 17 chunk runs (`20261205-232834-B-gate-fold` to `20261206-230609-B-gate-fold`, listed in the [study](../studies/gate-b-friction.md)); heights per layer count `20261207-013125-B-gate-depth`; clips `20261207-013401-B-gate-render`, `20261207-013622-B-gate-render`, `20261207-013733-B-gate-render`. No run was made for this record.

## Context

Spec 6, Gate B's stability check: "2,000 randomized episodes (drops, pick-and-place, all three folds) with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest". Connor's 3 Dec answer 4 (decision 029) kept "a stretch at rest of 1.3× or more" a failure, and his 4 Dec amendments (decision 036) left the bar as it was. Spec 6's fallback: "if neither candidate passes, stop and ask with the measured numbers. Do not lower a bar."

On 5 Dec he made `emp256_m0.5_2k_mu_mem256` the training cloth and asked for Gate B again on it (decision [037](037-connor-answers-fold-rate.md)). The re-run (PR #33, [study](../studies/gate-b-friction.md)) found:

- **Stability: FAIL**, 1,997 of 2,000. Folds 997 / 1,000, pick-and-place 500 / 500, drops 500 / 500. The 3 failures are fold episodes that rest at 1.322× (seed 20509), 1.319× (20386) and 1.306× (20170) after the hem fold and through the final settle. In each, a single edge of the back panel is at or over the bar, inside the folded stack (11–24 mm above the table, under 12–13 vertices of cloth); the second-worst edges are 1.19–1.25×, and each fold succeeds (IoU 0.768, 0.745, 0.810). No NaN, explosion, runner stop, MuJoCo warning (no `mjWARN_CNSTRFULL`) or error in any of the 2,000 episodes.
- **Layering: PASS** on Connor's 5 Dec ruling: 0.283% / 0.412% / 1.410% after the left side, right side and hem folds (95% intervals 0.253–0.314%, 0.374–0.450%, 1.336–1.488%) against < 1% / < 1% / < 2%.
- **Fold success** (informational, the scripted fold): 749 of 1,000, against 350 on the 3 Dec cloth on the same seeds.

So Gate B failed on the cloth Connor chose, after its fallback, and the item stopped and asked (spec 3).

## The question, as asked

PR #33's stop (journal, 7 Dec 2026), in the orchestrator's list of that day as "Gate B on the training cloth: (a) keep the bar so the cloth fails; (b) change the stretch reading; (c) keep the cloth, bar and FAIL, waive for this cloth." In full:

> - (a) Keep the bar and the result: the training cloth fails Gate B. Then either look for a variant of it that rests under 1.3× (a new candidate, and Gate B again on all 2,000 seeds), or go back to `emp256_m0.5_2k`, which passed stability and layering on 3 Dec but folds 35% with the script.
> - (b) Keep the cloth, and change the stretch reading for it: for example, count an episode as unstable only if more than one edge is at or over 1.3× at rest, or allow up to 0.5% of episodes over the bar when they show no other sign of instability. Under either example, this run passes.
> - (c) Keep the cloth, keep the bar and keep the record (Gate B stability: FAIL, 3 of 2,000), and waive this failure for this cloth. The 3 episodes are flagged so that training can leave such episodes out, and the work goes on with this cloth.

The item recommended (c).

## Connor's answer, verbatim

> 1c. Keep the FAIL on record and waive it for emp256_m0.5_2k_mu_mem256:
>     one edge per episode, inside the stack, folds succeed, no other sign
>     of instability. Flag every Phase D episode (expert and DAgger) with
>     any edge over 1.3x at rest, leave flagged ones out of training, and
>     stop if more than 1% get flagged.

His other answers of 7 Dec are recorded separately (decision 047, a records item), not here.

## Options

1. **(a) Keep the bar; the training cloth fails Gate B.** Then a variant search (a new candidate and Gate B again on all 2,000 seeds, about 75 CPU hours each) or the 3 Dec cloth, which folds 350 of 1,000 against 749. Cost: Phase D waits; the friction Connor chose for its realism is lost or re-tuned.
2. **(b) Change the stretch reading for this cloth** (more than one edge at or over 1.3×, or a share of episodes allowed over the bar). The run would pass, but the bar itself would move, against spec 6's "Do not lower a bar".
3. **(c) Keep the cloth, the bar and the FAIL; waive the failure for this cloth.** **Connor's choice**, with a Phase D rule so that stretched episodes do not reach training and a stop if they are not rare.

## Evidence

- **Gate B's result**: the Context above and the [study](../studies/gate-b-friction.md) (run `20261207-013123-B-gate-score`, recomputed by the orchestrator from the chunks' raw episodes). On the 3 Dec cloth the three seeds rest at 1.08–1.11×, and that cloth's worst over 2,000 episodes was 1.287×. On this cloth the fold distribution moved up: median worst rest stretch 1.132× against 1.095×, higher on 824 of 1,000 seeds, 39 episodes at or over 1.2×, 7 at or over 1.25×. Why the three edges stay stretched was not tested (cloth–cloth friction holding them is a guess).
- **Where Gate B's reading lives**, in `training/cloth/gate_b.py`:
  - `rest_worst(record)`: the largest finite value of the record's `rest_stretch` (after the start settle), each `steps[i]["rest_stretch"]` (after step i's settle, the jaws released and risen) and `final_rest_stretch` (after the final settle);
  - each of those is `Episode.stretch()` (`training/cloth/scripted_fold.py`): the largest ratio of current length to rest length over every edge of the garment mesh, at that moment;
  - `stable(record)` fails an episode on stretch when `rest_worst(record) >= GATE_B_STRETCH_AT_REST` (1.3, from `sweep.GATE_B_STRETCH_AT_REST`); the score line's `rest_stretch_at_or_over_1.3` counts the same episodes.
  - Phase D's runners already write those three fields at those points: expert v1's `ExpertEpisode` (`training/expert/episode.py`, decision 042) and the full-arm executor's `FullArmEpisode` (`training/executor/episode.py`, decision 045) are `Episode` subclasses, and each records `rest_stretch`, per-step `rest_stretch` after the step's settle, and `final_rest_stretch`. So `gate_b.rest_worst` reads their records unchanged.
- **Reference rates only** (none of these runs is counted by the rule below; they ran before it and none is a training set):
  - Gate B on this cloth: 3 of 1,000 scripted folds (0.30%), 0 of 1,000 pick-and-place and drop episodes, floating grippers.
  - Expert v1 on this cloth, floating grippers (decision 042): its three confirm runs (`20261206-085810-D-expert-confirm`, `20261206-095549-D-expert-confirm`, `20261206-111501-D-expert-confirm`; 600 episodes on seeds 7000–7199) rest at 1.270× at worst, and its six development runs (300 episodes on 1000–1049) at 1.248×. None would be flagged.
  - Full arms (decision 045): the executor's runs rest at 1.064× at worst, but expert v1 through the arms is out of reach at step 1 in every episode, so they say little about full-arm folds. The superseded exercise run `20261207-001158-D-executor-exercise` rested at 1.315× while its fingertip flexures chattered (5 of 48 steps past 20 m/s); that rest stretch came with other signs of instability, which the waiver does not cover.
  - Full-arm expert episodes differ from all of these (more steps, re-grasps, the arms in contact with the cloth, the fingertip press), so Phase D's rate is unknown until it is measured.
- **The stop's false alarms** (computed, binomial, at Gate B's fold rate of 0.30% taken as if it were Phase D's): the chance of 2 or more flagged in 100 episodes is 3.7%, in 150 is 7.5%; of 3 or more in 200 is 2.3%; of 11 or more in 1,000 is 0.03%.

## Decision

**The waiver.** Gate B's stability check on `emp256_m0.5_2k_mu_mem256` stays FAIL on record (1,997 of 2,000; run `20261207-013123-B-gate-score`), and Connor waives it for that cloth on his grounds: one edge per episode, inside the stack, folds succeed, no other sign of instability. The cloth stays the training cloth. Gate B on it now reads: stability FAIL, waived (this decision); layering PASS (Connor's 5 Dec ruling); parity PASS, 48 of 50 (decision [044](044-gate-b-parity-friction-cloth.md)); the data budget not yet measured (amendment 1, decision 036). Spec 6's bar and text are unchanged; the spec's Amendments block gets a dated line.

**The waiver's scope.**
- *This cloth only* (Connor's words). Any other cloth still has to pass the bar as written: every one of its 2,000 episodes under 1.3× at rest. **Reading:** "this cloth" is `emp256_m0.5_2k_mu_mem256` as `training/cloth/sweep.py` defines it today (decision 037's scene: contact dimension 3, elliptic cones, the 256 MB arena, the CG solver's cap of 100, the 2,000-vertex garment, decision 026's material ranges). A change to any of those makes another cloth.
- *The rest-stretch failures only.* **Reading:** NaN, explosion, solver halt, MuJoCo warnings and errors stay failures on this cloth too (none occurred). The waiver is for what Connor saw.
- *This result.* **Reading:** a later Gate B run on this cloth (for example the hardware-phase refit, which re-runs every sim gate, decision 036) records its own result against the bar. If it fails on rest stretch again, whether this waiver extends to it is Connor's call.

**The Phase D stretch flag.** Connor's rule: "Flag every Phase D episode (expert and DAgger) with any edge over 1.3x at rest, leave flagged ones out of training, and stop if more than 1% get flagged." Defined so that the items that build it need not guess:

1. **The reading.** `gate_b.rest_worst(record)` from `training/cloth/gate_b.py`, on the episode's record, taken where Gate B takes it: after the start settle (`rest_stretch`), after each step's settle (`steps[i]["rest_stretch"]`) and after the final settle (`final_rest_stretch`), each by `Episode.stretch()` over every mesh edge. The items call these, not copies. Not the stretch during motion (`peak_stretch`), which Gate B does not bar. **Reading:** a runner that adds rest points writes them into the same fields; one that cannot says so in its decision and maps its points onto these before it collects data.
2. **Flagged** when `gate_b.rest_worst(record) >= gate_b.GATE_B_STRETCH_AT_REST` (1.3). **Reading:** "over 1.3x" is read at Gate B's own boundary, at or over 1.3×, so that the flag counts exactly the episodes Gate B's stability check fails on stretch. A record without these fields is a runner error and never enters a training set.
3. **Which episodes.** Every Phase D episode on this cloth in which the expert acts or that a DAgger round rolls out: the expert's demonstrations, its development and gate runs, and DAgger rollouts (the student acting, the expert labelling), with floating grippers or full arms. **Reading:** the student's own evaluation episodes (Gate D's S1 and S2, the ablations) are outside the rule: they never enter a training set, and Gate D reports its own numbers. Runs made before the rule is built (decisions 042 and 045) are not counted.
4. **Logged, and left out of training.** A flagged episode is kept in its run's raw output, marked flagged with its reading and the first point (start settle, step i, final settle) where it reached 1.3×; the run's registry line gives the episode and flagged counts and the flagged seeds. **Reading:** the whole episode is left out (Connor: "leave flagged ones out"), not only its states after the stretch: none of its observations, actions, expert labels or states goes into a behaviour-cloning set, a DAgger aggregate, a dataset export (LeRobotDataset, if used) or a split used to choose a model. The flag changes no success count: the expert's ≥ 90% gate and Gate D score every episode as they do now, with the flagged ones reported beside. **Reading, recommended:** where the runner can, record how many edges were at or over 1.3× at the flagged reading, since Connor's grounds were one edge per episode.
5. **The 1% stop.** **Reading** (the denominators, the minimum and the timing; the 1% is Connor's). Count flagged episodes over the episodes of item 3, on two denominators:
   - *each run's own episodes*, so that one run's rate (a DAgger round whose student moves the cloth differently, say) is not hidden by earlier runs;
   - *cumulatively*, over every episode of item 3 on this cloth since the rule was built, expert and DAgger together, so that small runs add up.

   Phase D stops when, on either denominator, **more than 1% of the episodes are flagged and at least 2 are**. The minimum of 2: a single flagged episode in fewer than 100 is over 1% by itself, and one such episode is what Connor has just waived; it is left out and reported, and the cumulative count carries it. For example: 1 of 50 does not stop; 2 of 150 stops (1.33%); 2 of 200 does not (1.00% is not more than 1%); 3 of 200 stops. At Gate B's fold rate the chance of a stop from a run of 100 is 3.7% (Evidence).

   It is checked at the end of every run of item 3 and, for a run in chunks, at the end of every chunk, before the next run or chunk starts. Each check's two counts go in the registry line.
6. **"Stop" means**: no new run, chunk or DAgger round of item 3 starts on this cloth. The item finishes its records (the registry line with both counts, the flagged episodes with their readings, the journal) and returns a stop that asks Connor, with the numbers. **Reading:** whether training may use the unflagged episodes already collected is part of that question, and no new training run starts on them until he answers.
7. **Where it is enforced.** Not here. The **expert v2 item**, the first to run episodes under the rule, builds the flag, the registry counts and the stop check into the expert's runs (its development and gate runs, floating and full-arm), and starts the cumulative count. **Phase D's data-generation item** builds the exclusion into its dataset writers, and the flag, the counts and the stop into each collection run and its run driver, for expert demonstrations and DAgger rounds, carrying the cumulative count on from the expert's runs. Each builds it test-first: the flag calls `gate_b.rest_worst` and `gate_b.GATE_B_STRETCH_AT_REST`, a flagged record never reaches a dataset, and the stop fires on the counts of item 5. No Phase D training set exists yet, so nothing has been collected outside the rule.

## What would reverse it

- **Only Connor** for the waiver: the FAIL, its waiver and the rule are his. The agent does not extend the waiver to another cloth or another Gate B result.
- **The stop of item 5.** More than 1% flagged (and at least 2) in a run or cumulatively: Phase D halts and asks.
- **Episodes that contradict his grounds** (**Reading:** reasons to ask him again, reported with the run, not an automatic stop): a flagged episode with more than one edge at or over 1.3×, or a Phase D episode on this cloth with a NaN, explosion, solver halt or MuJoCo warning (the "other sign of instability" his grounds exclude).
- **A different training cloth**, or a change to this one's definition (Scope above): it meets the bar as written, with no waiver.
- **A cause found for the stretched edges** with a fix that changes the cloth: a new cloth, Gate B again.
