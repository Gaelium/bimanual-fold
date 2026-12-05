# Flex fold rate: why the patch configurations fold less often

Phase B follow-up, before Phase D. Connor's instruction of 4 Dec 2026 (decision 036, in PR #18; quoted from this item's brief): "Before Phase D, find out why the patch configurations fold less often (35% vs elliptic_margin's 78%, always on footprint IoU). Test first: emp256_m0.5_2k with elliptic cones and decision 026's cloth-cloth friction (0.404) on 50 seeds. Then score ideal kinematic folds with the metric to rule it out. The expert's >= 90% gate stands."

Code: `training/cloth/fold_rate.py` (runs with step-boundary states, ideal kinematic folds, IoU loss by edge, landing errors, the paired test), two candidates in `training/cloth/sweep.py` (`FOLD_RATE_CANDIDATES`), `--notes` and the lock's robot-sim commit in `training/cloth/render.py`; figures and tables from `figures/flex_fold_rate.py`; tests `tests/test_flex_fold_rate.py`. Nothing in the scene, the fold script, the metric or any bar changed.

<!-- RESULTS -->
