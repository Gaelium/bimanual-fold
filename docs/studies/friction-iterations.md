# Friction cloth: the iteration-cap check (decision 037)

Phase B, before Gate B is re-run on the training cloth. Connor's answer of 5 Dec 2026 (his own words, recorded in [decision 037](../decisions/037-connor-answers-fold-rate.md)) adopts `emp256_m0.5_2k_mu_mem256` as the training cloth and asks for one check first:

> Before the re-run, one check on the 50 study seeds. It is a check, not a config change: run the same cloth with the solver's iteration cap at 200 (it averages 91 against a cap of 100). If crossings fall and folds hold, record that friction is doing the folding. If folds fall along with the crossings, stop and report.

"Crossings" are vertices inside another layer (`training/cloth/layering.py`, decision 026's 0.8345 mm), the quantity of Gate B's layering bar. On the 50 study seeds the friction cloth has 0.27% / 0.33% / 1.13% of vertices inside another layer after the three folds, on the mean, against 0.19% / 0.30% / 0.62% without friction ([flex fold-rate study](flex-fold-rate.md), section 1): the rise is in the hem fold. Its CG solver used 91.3 iterations per step on the mean against a cap of 100 (the mean of the episodes' means; run `20261204-194012-B-flex-fold-rate`). If the solver stops at its cap before it converges, the contact forces it returns are not the solution of the contact problem, and an unconverged solve could both let layers pass into each other and hold flaps in place. The check asks whether the friction cloth's folds survive a solver given room to converge.

Code: the check-only variant `emp256_m0.5_2k_mu_mem256_it200` in `training/cloth/sweep.py` (`FRICTION_CHECK_CANDIDATES`; `iterations` 200, everything else the training cloth's, `ls_iterations` still 50; a test checks it), per-step solver iteration counts in `training/cloth/fold_rate.py` (`BoundaryRecorder` keeps a histogram per phase of every episode), its `run --sequential` mode, and `cap-check`, which applies the reading below; tests `tests/test_friction_iterations.py`. The training cloth (`sweep.TRAINING_CLOTH`) keeps its cap of 100. Nothing in the scene, the fold script, the metric or any bar changed.

## 1. What runs

- **Configurations, in this order, in one run**, each in its own pool of 10 worker processes (the memory rule's cap), under the heavy-job lock and the memory guard:
  1. `emp256_m0.5_2k_mu_mem256`, the training cloth at its cap of 100: a reproduction of run `20261204-194012-B-flex-fold-rate`;
  2. `emp256_m0.5_2k_mu_mem256_it200`: the same cloth with the solver's iteration cap at 200.
- **Seeds 1000–1049.** Connor's "50 study seeds": decision 028's grid seeds, the seeds of the fold-rate study, so every episode pairs with the friction cloth's recorded episode on the same start. They are training-range seeds (23 tucked starts). None of Gate B's paired seeds 20000–21999 and no reserved held-out seed is used.
- Nominal material, no grasp noise, decision 028's scripted fold, as in the fold-rate study.
- **Why the reference runs again (made in Connor's place).** The recorded run kept, per episode, only the mean and the largest iteration count, so it cannot give the 95th percentile of iterations per step or how often a step uses the whole cap. Re-running it with the per-step histograms gives those for both caps. It also measures both configurations' episodes per hour in the same session and power state, one pool each. The simulation code has not changed since that run (`git diff 54782e1` touches no scene, fold or metric code), so the reproduction should match it episode for episode; `cap-check` reports whether it does. **The paired tests below use the recorded run**, `20261204-194012-B-flex-fold-rate`, as the brief names it. The reproduction supplies the iteration counts and the same-session rate only. If it does not reproduce the recorded run exactly, both pairings are reported, and the reading still uses the recorded run.

## 2. How the check is read (made in Connor's place, written before the run)

Connor's words name two outcomes, "crossings fall" and "folds hold / fall", without saying how they are measured. This reading was fixed and committed before the run started; `fold_rate.cap_check` applies it and `tests/test_friction_iterations.py` checks each branch.

- **Crossings fall** when the mean over the 50 episodes of the fraction of vertices inside another layer after the hem fold is lower at cap 200 than in run `20261204-194012-B-flex-fold-rate` (1.13%), **and** the paired Wilcoxon signed-rank test over the 50 episodes gives a two-sided p < 0.05. The test is `scipy.stats.wilcoxon` with its defaults (scipy 1.18.1): episodes whose two values are equal are dropped, and the exact distribution is used when no difference is zero or tied, the normal approximation otherwise. The hem fold is where Connor puts the crossings ("they rise only in the hem fold"); the side folds are reported, not read.
- **Folds fall** when cap 200 has fewer successes (spec 1's metric, unchanged) than the recorded run (38 of 50), **and** either the paired exact (McNemar) test on the episodes that change, two-sided, gives p < 0.05, or the drop is 4 or more successes. **Otherwise folds hold**, including when cap 200 folds more.
- **Outcomes:**
  - folds hold and crossings fall: record "friction is doing the folding" (Connor's words) here and in decision 037;
  - folds hold and crossings do not fall: record that the cap is not behind the hem fold's crossings;
  - folds fall, with or without the crossings: finish the records and stop and ask with the numbers (his instruction: "stop and report").

Why this reading, and not another:

- The reading is the one the item's brief proposed. Each part was weighed and kept, with the reason below.
- Both tests are paired because both runs fold the same 50 starts. The fold test is the one the fold-rate study used for every comparison (`fold_rate.paired`). With p < 0.05 on 50 episodes it cannot see a drop of fewer than 6 folds, so the "4 or more fewer" clause is added. That clause is deliberately cautious. If 10 episodes flipped at random between the two runs, it would read "folds fall" about 17% of the time (7 or more of the 10 lost). For comparison, parity on this cloth's predecessor flipped 10 of 50 between native and WASM arithmetic (decision 040). A false "fall" costs one question to Connor. A missed fall would let Gate B be re-run on a cloth whose folds might rest on an unconverged solver.
- Crossings are read on the mean because Gate B's layering bar is read on the mean over episodes (Connor's 3 Dec answer 2, decision 029, and his 5 Dec ruling's "2% mean"). They are read with a paired test because the change, if any, may be smaller than the spread between episodes (after the hem fold, 25 of 50 episodes are at or over 1%).

## 3. What is reported

For both caps:

- successes and the paired exact test;
- layering after each fold: the mean, and the episodes at or over 1%;
- whether each mean meets Connor's ruling: under 1% after each side fold, under 2% after the hem fold;
- solver iterations per physics step: the mean, the median, the 95th percentile, and the share of steps at the cap, overall, per fold and per phase; also the episodes with at least one step at the cap;
- MuJoCo warnings, NaN, explosions and errors;
- rest stretch at the start and folded, and peak stretch;
- episodes per hour on 10 processes, measured.

The reference's recorded numbers (`iteration_summary_recorded`: the step-weighted mean and the episodes that reached the cap) are reported beside the reproduction's histograms.

## 4. Results

Pending: the run starts after this reading is committed.

## Commands

```
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_mu_mem256,emp256_m0.5_2k_mu_mem256_it200 \
    --sequential --slug friction-iter-check --notes "..."
python -m training.cloth.fold_rate cap-check --run <run_id> --out <path>
```
