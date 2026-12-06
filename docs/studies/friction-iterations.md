# Friction cloth: the iteration-cap check (decision 037)

Phase B, before Gate B is re-run on the training cloth. Connor's answer of 5 Dec 2026 (his own words, recorded in [decision 037](../decisions/037-connor-answers-fold-rate.md)) adopts `emp256_m0.5_2k_mu_mem256` as the training cloth and asks for one check first:

> Before the re-run, one check on the 50 study seeds. It is a check, not a config change: run the same cloth with the solver's iteration cap at 200 (it averages 91 against a cap of 100). If crossings fall and folds hold, record that friction is doing the folding. If folds fall along with the crossings, stop and report.

"Crossings" are vertices inside another layer (`training/cloth/layering.py`, decision 026's 0.8345 mm), the quantity of Gate B's layering bar. On the 50 study seeds the friction cloth has 0.27% / 0.33% / 1.13% of vertices inside another layer after the three folds, on the mean, against 0.19% / 0.30% / 0.62% without friction ([flex fold-rate study](flex-fold-rate.md), section 1): the rise is in the hem fold. Its CG solver used 91.3 iterations per step on the mean against a cap of 100 (the mean of the episodes' means; run `20261204-194012-B-flex-fold-rate`). If the solver stops at its cap before it converges, the contact forces it returns are not the solution of the contact problem, and an unconverged solve could both let layers pass into each other and hold flaps in place. The check asks whether the friction cloth's folds survive a solver given room to converge.

Code: the check-only variant `emp256_m0.5_2k_mu_mem256_it200` in `training/cloth/sweep.py` (`FRICTION_CHECK_CANDIDATES`; `iterations` 200, everything else the training cloth's, `ls_iterations` still 50; a test checks it), per-step solver iteration counts in `training/cloth/fold_rate.py` (`BoundaryRecorder` keeps a histogram per phase of every episode), its `run --sequential` mode, and `cap-check`, which applies the reading below; tests `tests/test_friction_iterations.py`. The training cloth (`sweep.TRAINING_CLOTH`) keeps its cap of 100. Nothing in the scene, the fold script, the metric or any bar changed.

**Result** (run `20261205-205439-B-friction-iter-check`, section 4):
- **Folds hold:** 41 of 50 at cap 200, against 38.
- **Crossings do not fall:** the hem fold's mean is 0.92% against 1.13%, Wilcoxon p = 0.21.
- So the solver's iteration cap is not behind the hem fold's crossings. No stop.
- At cap 100 the solver stops at its cap on 75% of physics steps, at cap 200 on 18%.
- Cap 200's right side fold has more vertices inside another layer (0.64% against 0.33%, p = 0.008), still under the ruled 1%.

Sections 1–3 are as committed at `55392b7`, before the run; section 4 and "Not verified" were added after it.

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

Run `20261205-205439-B-friction-iter-check` (code at `55392b7`, the commit that holds the reading above, tag `run/20261205-205439-B-friction-iter-check`; clean tree; 10 processes; heavy-job lock and memory guard; AC power throughout, battery 100% → 91% → 76%). Read by `python -m training.cloth.fold_rate cap-check --run 20261205-205439-B-friction-iter-check`. The output is kept beside the run as `../bimanual-fold-raw/runs/20261205-205439-B-friction-iter-check/cap-check.json`, with the run's stdout as `stdout.log`.

**Outcome: folds hold; crossings do not fall. So the solver's iteration cap is not behind the hem fold's crossings.** No stop.

- **Folds hold.** Cap 200 folds 41 of 50 against the recorded 38 (4 gained, 1 lost, exact p = 0.375). That is more, not fewer, so neither test of section 2 applies.
- **Crossings do not fall.** After the hem fold the mean falls from 1.13% to 0.92%, with 20 episodes at or over 1% against 25. But the episodes move both ways: 24 lower, 23 higher, 3 equal; Wilcoxon two-sided p = 0.21 (normal approximation, as scipy's default uses with zero differences). Under section 2 that is not a fall.
- Connor's sentence for "friction is doing the folding" needs both conditions, so it is **not recorded**. The narrower result: giving the solver twice the iterations cuts the steps that stop at the cap from 75% to 18%, and costs no folds.
- **The reproduction holds.** The training cloth at its cap of 100 reproduces run `20261204-194012-B-flex-fold-rate` exactly, 50 of 50: the same success, the identical IoU and the identical layering after every fold. Its mean over all physics steps, 91.311 iterations, equals the step-weighted mean of that run's recorded episode means. The fold-rate study quoted the plain mean of the episode means, 91.3. In both configurations every episode's histograms agree with its own counters, 50 of 50 (`histogram_matches_episode`), and the cloth was one island on every step (`nisland_max` 1).

### Folds and layering

| Run | Cap | Folds (Wilson 95%) | Paired with the recorded run | IoU median | Inside another layer after folds 1 / 2 / 3, mean (episodes ≥ 1%) | Within Connor's 5 Dec ruling (< 1%, < 1%, < 2% on the mean) |
| --- | --- | --- | --- | --- | --- | --- |
| `20261204-194012-B-flex-fold-rate` (recorded) | 100 | 38/50 (0.63–0.86) | — | 0.786 | 0.27% (2) / 0.33% (2) / 1.13% (25) | yes |
| this run, `emp256_m0.5_2k_mu_mem256` | 100 | 38/50, identical episode for episode | 0 gained, 0 lost | 0.786 | 0.27% (2) / 0.33% (2) / 1.13% (25) | yes |
| this run, `emp256_m0.5_2k_mu_mem256_it200` | 200 | **41/50 (0.69–0.90)** | +4 / −1, p = 0.375 | 0.771 | 0.28% (3) / **0.64% (13)** / **0.92% (20)** | yes |

- Every failure in every run is on IoU only.
- The four gained starts (1013, 1037, 1040, 1041) were near the bar at cap 100: IoU 0.644–0.677. The one lost start (1002) went from 0.703 to 0.699.
- Paired by start, cap 200 against the recorded run, per fold. Only the hem fold is read; the other two are descriptive.

| Fold | Lower / higher / equal | Wilcoxon two-sided p | Largest episode, cap 100 → 200 |
| --- | --- | --- | --- |
| left side | 16 / 14 / 20 | 0.85 | 2.18% → 1.41% |
| right side | 13 / **27** / 10 | **0.008** | 2.13% → 4.24% |
| hem | 24 / 23 / 3 | 0.21 | 3.73% → 2.48% |

- Episodes at or over 1% after at least one fold: 25 at cap 100, 24 at cap 200.

### Solver iterations per physics step

CG with tolerance 1e-8 (decision 028's, unchanged). "At the cap" means the solver stopped at its iteration cap (`solver_niter` equal to the cap). That is what was measured; it also counts a step that reached the tolerance on its last allowed iteration. The percentiles are nearest-rank over every physics step of the 50 episodes.

| Part of the episode | Cap 100: mean, median, p95, steps at the cap | Cap 200: mean, median, p95, steps at the cap |
| --- | --- | --- |
| all steps (117,303 / 117,272) | 91.3, 100, 100, **74.7%** | 131.3, 131, 200, **17.7%** |
| start settle | 46.9, 45, 100, 16.9% | 49.4, 41, 153, 2.3% |
| left side fold | 89.1, 100, 100, 71.7% | 117.7, 123, 200, 6.4% |
| right side fold | 92.7, 100, 100, 75.5% | 130.2, 128, 200, 16.7% |
| hem fold | 97.1, 100, 100, 85.0% | 155.2, 162, 200, 32.1% |
| final settle | 94.5, 100, 100, 65.5% | 120.3, 117, 165, 0.1% |

- In both configurations, every one of the 50 episodes has at least one step at the cap.
- The recorded run (episode means and maxima only): step-weighted mean 91.31, and all 50 episodes reached the cap. The 95th percentile and the share of steps at the cap were not recorded there; the reproduction above supplies them.
- Inside the hem fold the cap binds hardest in the carry: at cap 100, a mean of 99.0 iterations and 90.2% of its 27,870 steps at the cap; at cap 200, 167.3 and 43.7% of its 27,838. Phase by phase in `cap-check.json`.
- So at cap 200 the hem carry still stops at its cap on almost half its steps. A check at a higher cap was not run.

### Stability and speed

| Run | MuJoCo warnings | NaN / explosions / errors | Worst rest stretch: start / folded (p95 folded) | Peak stretch | Largest constraint count | Episodes per hour, 10 processes (wall) |
| --- | --- | --- | --- | --- | --- | --- |
| recorded, cap 100 | 0 | 0 / 0 / 0 | 1.056 / 1.247 (1.204) | 2.60 | 75,610 | 192.4 (935.7 s; AC, 88% → 78%) |
| this run, cap 100 | 0 | 0 / 0 / 0 | 1.056 / 1.247 (1.204) | 2.60 | 75,610 | **204.4** (880.5 s) |
| this run, cap 200 | 0 | 0 / 0 / 0 | 1.055 / 1.288 (1.199) | 2.43 | 75,610 | **153.6** (1,171.7 s) |

- Same session, one pool each, cap 100 first: cap 200 runs 25% fewer episodes per hour (mean episode 219.8 s against 168.2 s).
- The cap-100 reproduction ran 6% faster than the recorded run of 4 Dec, on the same episodes. Its machine state was not recorded beyond the power line.
- Cap 200's worst folded rest stretch, 1.288, is under Gate B's 1.3 but nearer it than cap 100's 1.247.

![The iteration cap at 100 and at 200](friction-iterations/iterations.png)

`figures/friction_iterations.py --run 20261205-205439-B-friction-iter-check` (reads the logs only).

## Not verified

- Randomized material: the check is on nominal material, like every friction-cloth run so far. Gate B's re-run is where the training cloth meets decision 026's ranges.
- Caps between 100 and 200, and above 200. At 200 the hem carry still stops at the cap on 43.7% of its steps, so a converged hem fold was not observed.
- The right side fold's rise (0.33% → 0.64% on the mean, p = 0.008): why a better-converged solve leaves more vertices inside another layer there was not looked into. It is a descriptive result outside section 2's reading, under the ruled 1%, and it does not affect the training cloth, which keeps its cap of 100.
- Whether the gained and lost starts would flip again under another arithmetic. All five were within 0.06 of the IoU bar at cap 100, the kind of episode that decision 040 saw flip between native and WASM.
- The cap-100 reproduction's 6% speed gain over the 4 Dec run: the cause (thermal state, other load) was not measured.

## Commands

```
python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_mu_mem256,emp256_m0.5_2k_mu_mem256_it200 \
    --sequential --slug friction-iter-check --notes "..."                     # 20261205-205439-B-friction-iter-check
python -m training.cloth.fold_rate cap-check --run 20261205-205439-B-friction-iter-check --out cap-check.json
python figures/friction_iterations.py --run 20261205-205439-B-friction-iter-check
```

The run ran under the heavy-job lock from a clean checkout of `55392b7`, the commit its registry line names. A one-seed smoke of the same command (`--seeds 1 --processes 2 --no-record`, seed 1000) ran before that commit to check the pipeline end to end. It is not registered and no number here comes from it.
