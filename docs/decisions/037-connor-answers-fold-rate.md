# 037 — Connor's answers to the fold-rate stop: the friction cloth `emp256_m0.5_2k_mu_mem256` is the training cloth, Gate B's layering bar after the hem fold is a 2% mean, and the iteration-cap check

- **Date:** 2026-12-05
- **Phase:** B (spec 6, Gate B; Phase D's expert)
- **Status:** **Accepted: decided by Connor on 5 Dec 2026.** The iteration-cap check he asked for ran on the 50 study seeds before Gate B's re-run (run `20261205-205439-B-friction-iter-check`). **Folds hold** (41 of 50 at cap 200, against 38) and **crossings do not fall** (the hem fold's mean 0.92% against 1.13%, Wilcoxon p = 0.21). So the cap is not behind the hem fold's crossings, and nothing stops the re-run (section "The iteration-cap check").
- **Made in Connor's place:** no for the answers. Yes for three things: reading "a 2% mean" as a mean under 2% (marked "Reading" below); how the check's "crossings fall" and "folds hold / fall" are measured (written before the run, in [the check's study](../studies/friction-iterations.md), section 2); and re-running the friction cloth at its cap of 100 beside the check (same study, section 1).
- **Commits / runs:** PR `training/friction-cloth`. The evidence is the [flex fold-rate study](../studies/flex-fold-rate.md) (PR #26, merged at `4f7c811`), runs `20261204-192313-B-flex-fold-rate`, `20261204-194012-B-flex-fold-rate`, `20261204-195549-B-flex-fold-rate`, `20261204-200312-B-flex-fold-rate`, `20261204-200649-B-flex-ideal-fold`, `20261204-211306-B-flex-fold-rate`, `20261204-212008-B-flex-fold-rate`. The check: run `20261205-205439-B-friction-iter-check` (code and reading at `55392b7`, tag `run/20261205-205439-B-friction-iter-check`).

## Context

The flex fold-rate study (Connor's 4 Dec item, recorded in decision 036 in PR #18) found why the Gate B cloth `emp256_m0.5_2k` folds 8 of 50 study seeds: its cloth–cloth contacts are frictionless, and once the collision patches stop the layers crossing, a folded side slides out from under the next flap. Turning on decision 026's cloth–cloth friction (contact dimension 3, so μ 0.404 acts; elliptic cones were already on), with MuJoCo's arena raised from 64 to 256 MB so that every constraint row fits, raised the scripted fold to 38 of 50. That changes the training cloth Connor accepted at Gate B, so the study adopted nothing and asked. Its question, as asked:

> Should I (a) adopt it as the training cloth and re-run Gate B (stability, layering, throughput, depth render) on it, (b) keep the Gate B cloth and try script changes aimed at the folded side being pushed out by the next fold, on the same 50 seeds, or (c) something else?

The study's note of 5 Dec reads option (a) against Gate B as Connor's 4 Dec amendments set it (decision 036, in PR #18): stability, layering on the mean, parity in Simulo's worker, and the data budget; all-core throughput, the 0.5× browser bar and the depth render are no longer Gate B checks.

## Connor's reply, verbatim

> 1. (a). Adopt emp256_m0.5_2k_mu_mem256 as the training cloth and re-run
>    Gate B on it, as amended on 4 Dec. Reason: without friction a folded
>    side slides out from under the next flap, which real shirts don't do,
>    and script fixes for that would train the expert on a sim artifact.
>
>    Layering, ruled now: < 1% after each side fold, as written. After the
>    hem fold, a 2% mean. The fold gain comes at the right side fold, where
>    crossings didn't change (0.33% vs 0.30%); they rise only in the hem
>    fold, where the stack is about as compact as an ideal fold.
>
>    Before the re-run, one check on the 50 study seeds. It is a check,
>    not a config change: run the same cloth with the solver's iteration
>    cap at 200 (it averages 91 against a cap of 100). If crossings fall
>    and folds hold, record that friction is doing the folding. If folds
>    fall along with the crossings, stop and report.
>
>    Gate B's parity result must come from this cloth. Reusing the
>    gateB_parity seeds is fine; nothing is tuned on them. If the old-cloth
>    parity run finishes first, keep it as a check of the port.
>
>    Do the script work toward the expert's 90% on this cloth. One
>    candidate: fold the sleeves back into the band. The ideal folds
>    score higher with it.
>
> 2. Yes. Fix the E-STOP bug with the new test and record the behavior
>    change.

Answer 2 is about robot-sim, not this repo: the single-arm E-STOP race found in robot-sim PR #59 (an E-STOP pressed while go-to-start's first write is out is followed by `set_torque(true)`, and mirroring starts). Connor approved the fix. It belongs to robot-sim's E2 item (decision 039, PR #59), which makes it with a new test and records the behaviour change in that PR's body and module docs. Nothing here changes for it, and whether the fix has landed is not checked from this repo.

## Options

The three options of the fold-rate study's question ([the study](../studies/flex-fold-rate.md), section 4), with cost and risk from the evidence below (seeds 1000–1049, nominal material):

1. **(a) Adopt `emp256_m0.5_2k_mu_mem256` as the training cloth and re-run Gate B on it.** Connor's choice. Cost: 192 episodes per hour on 10 processes against 407 for the Gate B cloth (about 9,200 against 19,500 in 48 hours), a 256 MB arena instead of 64 MB, Gate B measured again, and the cloth rebuilt into Simulo's worker for parity. Risk: the mean layering after the hem fold rises from 0.62% to 1.13%, over spec 6's 1% as written (hence his ruling); friction was measured on nominal material only.
2. **(b) Keep the Gate B cloth `emp256_m0.5_2k` and try script changes** aimed at the folded side being pushed out by the next fold, on the same 50 seeds. Cost: no Gate B re-run. Risk: the only script change measured (a lower hem-fold arc, aimed elsewhere) gave 10–11 of 50 against 8; the targeted changes were not tried; and, in Connor's words, script fixes for that "would train the expert on a sim artifact".
3. **(c) Something else**, left open by the question.

## How the reply maps

| Connor's words | What it decides | Whose reading |
| --- | --- | --- |
| "(a). Adopt emp256_m0.5_2k_mu_mem256 as the training cloth" | The training cloth is `emp256_m0.5_2k_mu_mem256` (`training/cloth/sweep.py`, now named by `sweep.TRAINING_CLOTH`) | Connor's |
| "and re-run Gate B on it, as amended on 4 Dec" | Gate B is re-run on it under his 4 Dec amendments (decision 036): stability, layering, parity, the data budget. Not in this record's PR: a later item re-runs it with Gate B's harness, now on `main` (PR #17, merged at `623580a`) | Connor's |
| "< 1% after each side fold, as written" | After the left and the right side fold, Gate B's bar stays spec 6's: under 1% of vertices inside another layer, on the mean over the fold episodes, with the per-episode counts reported. The mean is how Gate B reads the bar since Connor's 3 Dec answer 2 ([decision 029](029-cloth-bake-off-gate-b.md): "Whatever is easiest to pass"); "as written" keeps that reading | Connor's |
| "After the hem fold, a 2% mean." | After the hem fold, the bar is a mean over the fold episodes of under 2%, per-episode counts reported | Connor's for 2% and the mean. **Reading** (the agent's): "a 2% mean" is read as a mean under 2%, the same strict form as "< 1%" |
| "Before the re-run, one check on the 50 study seeds … iteration cap at 200" | The same cloth with `iterations` 200 on seeds 1000–1049, before the Gate B re-run. A check: the training cloth keeps its cap of 100 | Connor's. **Reading** (the agent's): how "crossings fall" and "folds hold / fall" are measured ([study](../studies/friction-iterations.md), section 2, written before the run) |
| "If folds fall along with the crossings, stop and report." | A fall in folds stops the item with the numbers | Connor's; the study's reading also stops when folds fall without the crossings (the brief that carried his answer says so, and his first sentence makes the check a condition for the re-run) |
| "Gate B's parity result must come from this cloth. Reusing the gateB_parity seeds is fine" | Gate B's parity is measured on `emp256_m0.5_2k_mu_mem256` in Simulo's worker, on the frozen set `gateB_parity` | Connor's |
| "If the old-cloth parity run finishes first, keep it as a check of the port." | Decision 040's result (40 of 50 on `emp256_m0.5_2k`, run `20261205-130047-B-gate-parity`) stays on record as a check of the port, not as Gate B's parity result | Connor's |
| "Do the script work toward the expert's 90% on this cloth. One candidate: fold the sleeves back into the band." | Phase D's scripted expert is developed on this cloth; folding the sleeves back into the band is one candidate (the ideal folds score higher with it: median IoU 0.961 against 0.944 on the 2,000-vertex garment, fold-rate study section 2) | Connor's |

## What changes

1. **The training cloth** becomes `emp256_m0.5_2k_mu_mem256`: decision 028's scene with the addendum's collision patches (16 × 8 per panel, 0.5 mm margin) on a 2,000-vertex garment, as `emp256_m0.5_2k`, plus:
   - cloth–cloth contacts at contact dimension 3 (vertex spheres, the shirt flex and the patches), so decision 026's μ 0.404 acts;
   - elliptic cones (already in `emp256_m0.5_2k`);
   - a 256 MB MuJoCo arena (`<size memory>`), up from 64 MB, so that every constraint row fits.

   The solver stays CG with 100 iterations and 50 line-search iterations. Everything else is `emp256_m0.5_2k`'s (fold-rate study, "Contact settings"; `tests/test_flex_fold_rate.py` checks that the friction cloth differs from the Gate B cloth only in the contact dimension and the arena).
2. **Gate B's layering bar**, as Connor ruled it: under 1% of vertices inside another layer after each side fold, and under 2% after the hem fold. Both are read on the mean over the fold episodes, and the episodes at or over 1% are reported next to it. Spec 6's text is unchanged; the ruling is a line in the spec's Amendments block. On the study seeds the friction cloth has 0.27% / 0.33% / 1.13% (run `20261204-194012-B-flex-fold-rate`), so it is within the ruled bars there. Gate B's own measurement is the 1,000 randomized fold episodes of the re-run.
3. **The iteration-cap check**, before the Gate B re-run (below).
4. **Gate B's parity result comes from this cloth**, on the `gateB_parity` seeds. That needs the friction cloth in Simulo's worker. The vendored bundle at robot-sim `de51b86` (decision 038) is `emp256_m0.5_2k`, at contact dimension 1 with a 64 MB arena, and `scripts/bimanual-flex/flex_scene.py` hard-codes `CANDIDATE = "emp256_m0.5_2k"`. That is robot-sim work, not this record's.
5. **Phase D's scripted-expert work toward the expert's ≥ 90% gate is done on this cloth.**

## What stays

- Connor's four amendments of 4 Dec 2026, recorded in decision 036 (in PR #18):
  1. throughput becomes a data budget: Phase D's planned episodes must fit in 48 hours of Mac compute, measured;
  2. the 0.5× live-browser bar leaves Gate B: flex runs in Simulo's worker, S1 runs there headless in parallel, the demo plays logged episodes at 1×, and the real-time factor is reported;
  3. the depth render leaves Gate B: the heights per layer count are still reported, Phase D randomizes a height scale and offset, and the hardware phase compares real folded shirts;
  4. parity stays.
- The expert's ≥ 90% gate. The scripted fold folds 38 of 50 study seeds on this cloth (76%), so the expert needs more than the cloth change.
- Every other bar, the held-out seeds, the randomization ranges, the depth pipeline and the success metric. Spec 6's text stays verbatim; the Amendments block gets two dated lines.
- The training cloth's solver settings, whatever the check shows: the check is "a check, not a config change".

## Evidence

From the [flex fold-rate study](../studies/flex-fold-rate.md), seeds 1000–1049, nominal material, 10 processes:

| Run | Cloth | Folds | Inside another layer after folds 1 / 2 / 3, mean (episodes ≥ 1%) | Solver iterations, mean of episodes (cap) | Episodes per hour |
| --- | --- | --- | --- | --- | --- |
| `20261204-195549-B-flex-fold-rate` | `emp256_m0.5_2k` (Gate B cloth) | 8/50 | 0.19% (3) / 0.30% (3) / 0.62% (10) | 89.1 (100) | 407 |
| `20261204-194012-B-flex-fold-rate` | `emp256_m0.5_2k_mu_mem256` | 38/50 (+33 / −3, p = 2.3 × 10⁻⁷) | 0.27% (2) / 0.33% (2) / 1.13% (25) | 91.3 (100) | 192 |
| `20261204-200312-B-flex-fold-rate` | `elliptic_margin` | 39/50 | 4.0% (47) / 9.0% (50) / 22.8% (50) | 81.6 (100) | 833 |

- Ideal kinematic folds along the script's lines pass spec 1's metric on 50 of 50 (run `20261204-200649-B-flex-ideal-fold`), so the metric, the target and the fold lines are not the cause.
- The Gate B cloth's left side is pushed back out past its line during the right side fold: 140 cm² against 40 cm² with friction. This is the moment Connor's reason names ("a folded side slides out from under the next flap").
- Lowering the hem fold's arc on the Gate B cloth gives 11 and 10 of 50: a script change of that kind does not do it.
- At 64 MB the friction cloth overflows MuJoCo's arena in 39 of 50 episodes (run `20261204-192313-B-flex-fold-rate`). On an overflowing step MuJoCo clears every constraint row, so the 256 MB arena is part of the cloth, not a tuning choice.

## The iteration-cap check

Connor: "run the same cloth with the solver's iteration cap at 200 … If crossings fall and folds hold, record that friction is doing the folding. If folds fall along with the crossings, stop and report." The reading, fixed before the run ([study](../studies/friction-iterations.md), section 2; made in Connor's place):

- **crossings fall**: the mean layering after the hem fold is below the friction cloth's recorded 1.13%, with a paired Wilcoxon signed-rank two-sided p < 0.05 over the 50 episodes;
- **folds fall**: fewer successes than its 38, with the paired exact (McNemar) two-sided p < 0.05, or 4 or more fewer;
- **otherwise folds hold**.

Result: run `20261205-205439-B-friction-iter-check`. It used seeds 1000–1049, one pool of 10 processes per cap, on AC power. The training cloth was re-run at its cap of 100 first, and reproduced run `20261204-194012-B-flex-fold-rate` exactly on 50 of 50 episodes.

| | Cap 100 (recorded, and reproduced) | Cap 200 |
| --- | --- | --- |
| Folds | 38/50 | **41/50** (+4 / −1, exact p = 0.375): **folds hold** |
| Inside another layer after the hem fold, mean (episodes ≥ 1%) | 1.13% (25) | 0.92% (20); 24 episodes lower, 23 higher, 3 equal, Wilcoxon two-sided p = 0.21: **crossings do not fall** |
| After the left / right side fold | 0.27% (2) / 0.33% (2) | 0.28% (3) / 0.64% (13); the right side's rise has p = 0.008 (descriptive, not read) |
| Solver iterations per step: mean, p95, steps at the cap | 91.3, 100, 74.7% (hem fold 85.0%) | 131.3, 200, 17.7% (hem fold 32.1%) |
| Warnings, NaN, explosions | none | none |
| Worst rest stretch, start / folded | 1.056 / 1.247 | 1.055 / 1.288 |
| Episodes per hour, 10 processes, same session | 204.4 | 153.6 |

**Outcome, as the reading fixes it: folds hold and crossings do not fall, so the solver's iteration cap is not behind the hem fold's crossings.** Connor's "record that friction is doing the folding" needs crossings to fall as well, so it is not recorded. What the check does show is narrower. At the training cloth's cap of 100, the CG solver stops at the cap on three quarters of the physics steps. Given 200 iterations it stops on under a fifth of them, and the folds do not fall. The training cloth keeps its cap of 100, as Connor said ("a check, not a config change"). Full tables, per-phase counts and the figure are in [the study](../studies/friction-iterations.md), section 4.

## Decision

`emp256_m0.5_2k_mu_mem256` is the training cloth, by Connor's choice of option (a). His reason: "without friction a folded side slides out from under the next flap, which real shirts don't do, and script fixes for that would train the expert on a sim artifact." Gate B is re-run on it under his 4 Dec amendments, with his layering ruling (under 1% after each side fold and a 2% mean after the hem fold, both on the mean over episodes), and its parity result comes from this cloth on the `gateB_parity` seeds. Phase D's script work toward the expert's 90% is done on it. First, the iteration-cap check runs on seeds 1000–1049, read as fixed before the run.

## What would reverse it

- The check did not trigger it (folds 41 against 38 at cap 200). A later finding that the folds fall at a cap where the solver converges would. At 200 the hem carry still stops at the cap on 43.7% of its steps, so a converged hem fold was not observed.
- Gate B's re-run on this cloth: a stability failure on the 2,000 randomized episodes, or a hem-fold mean at or above 2% (or a side-fold mean at or above 1%) on the 1,000 fold episodes. *(7 Dec 2026: the stability failure happened, 3 of 2,000 episodes resting at 1.306–1.322×; layering passed. Connor kept the cloth, kept the FAIL on record and waived it for this cloth, decision [043](043-gate-b-training-cloth-waiver.md).)*
- Parity on this cloth below its bar, or the data budget: at 192 episodes per hour on 10 processes (50 episodes, nominal material), the 48 hours hold about 9,200 episodes. If Phase D's plan needs more, the budget fails.
- Friction on randomized material. Every friction run so far used nominal material; whether friction lifts Gate B's randomized 35% the way it lifts the nominal 16% is UNVERIFIED.
