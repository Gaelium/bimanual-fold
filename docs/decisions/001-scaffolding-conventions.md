# 001 — Scaffolding conventions

- **Date:** 2026-12-01
- **Phase:** Setup
- **Status:** Accepted
- **Made in Connor's place:** yes. The spec fixes the records (section 10) but not these details.
- **Commits / runs:** setup PR (#1)

## Context

Section 10 requires a journal, decision records, an append-only registry, a media manifest, and held-out seeds fixed before any training (section 1). It leaves formats, seed generation, statistics and storage paths open.

## Options and decisions

1. **Run IDs.** `YYYYMMDD-HHMMSS-<phase>-<slug>`. They sort by time and are readable in file names. Chosen.
2. **Seed split.** Seeds are non-negative int32 values in `[0, 2^31-1)`, split into a training range `[0, 2e9)` and a reserved range `[2e9, 2^31-1)`. Seeds stay integers end to end (never float32, where nearby reserved seeds collide). The training-seed guard rejects by range, so it also covers derived seeds such as `base + i`. Every evaluation and gate set is drawn without overlap from the reserved range by `experiments/make_heldout_seeds.py`, which uses a fixed string seed. Sets: S2 (500), T2 (50), `validation` (500), `gateB_stability` (2000), `gateB_parity` (50), `gateC_grasps` (500) and `benchmark` (5).
   - **S1 = the first 50 seeds of S2.** This pairs the Simulo and native results seed by seed, so the "within 10 points" check compares like with like. The alternative, a separate S1 set, would add sampling noise to the S1–S2 gap. Two caveats: the pairing holds only as far as a seed gives the same start in both simulators, which Gate B parity checks; and S1's seeds are inside S2, which the spec uses to pick the shipped policy.
   - **A separate `validation` set** is used for comparisons and checks only: the 500-seed paired sensor study, ablations, model selection, and the expert-bound check (≥ 90%, run natively on all 500, a choice made here). Nothing is trained or tuned on it. The expert and every hyperparameter are tuned only on training-range seeds. The spec requires that the shipped policy be chosen on S2 (section 8), so that one choice uses S2; nothing else does.
3. **Statistics** (frozen here, before any experiment):
   - Success rates are reported with 95% Wilson score intervals.
   - Paired comparisons over the same seeds (sensor against free baseline, policy A against B, ablations) report the difference with a 95% paired-bootstrap percentile interval: 10,000 resamples of seeds, RNG seed 0. The sensor rule "beats the baseline by ≥ 5 points with a 95% interval above zero" means the point difference is ≥ 5.0 and the lower bound of that interval is > 0.
4. **Media.** Curated clips go in `media/clips/` under Git LFS. Raw footage goes in `../bimanual-fold-raw/`, a sibling of the checkout, so no machine-specific absolute path is committed.
5. **Commit identity.** This repo is public. Commits use the account's GitHub noreply address, not a personal email. This is set in repo-local git config only.
6. **Root commit.** The repo was empty, so a one-line README was pushed directly to `main` so that PRs have a base. Every later change goes through a PR.
7. **License: none chosen.** A public repo without a license is all-rights-reserved by default. Choosing one is Connor's call, so this is left as an open item. Any AM-ARM-derived meshes copied here keep their Apache-2.0 notice.
   - **2 Dec 2026:** Connor chose MIT ([decision 020](020-connor-answers-gate-a.md)). `LICENSE` at the repo root is MIT; the AM-ARM-derived files in `models/am-arm200-left/` and `models/am-arm200-right/` stay Apache-2.0 with their `LICENSE` and `NOTICE`.

## What would reverse it

- The seed file is frozen now (its sha256 is pinned in `test_heldout_seeds.py`). Changing it would need Connor's explicit decision and a new record, before any training.
- If the LFS quota becomes tight, move curated clips to release assets.
