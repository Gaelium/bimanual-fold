# Gate B on the training cloth `emp256_m0.5_2k_mu_mem256`

Connor's decision of 5 Dec 2026 (decision 037, in the friction-cloth PR): "(a). Adopt emp256_m0.5_2k_mu_mem256 as the training cloth and re-run Gate B on it, as amended on 4 Dec." This page holds the re-run's protocol, written and committed before its first episode ran, and then its results.

## Protocol (fixed before the first chunk)

**What Gate B is now** (spec 6 as amended on 4 Dec, decision 036, and ruled on 5 Dec, decision 037):

| Check | Bar | Here |
| --- | --- | --- |
| Stability | 2,000 randomized episodes (drops, pick-and-place, all three folds) with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest. A shirt that leaves the table is reported apart (Connor's answer 4, 3 Dec) | Run and decided by the `score` line |
| Layering | Connor's 5 Dec ruling: the mean over the 1,000 fold episodes < 1% after each side fold, and a 2% mean after the hem fold (read as a mean under 2%, made in Connor's place in decision 037); the per-episode counts reported | Run and decided by the `score` line |
| Depth render | Out of Gate B (amendment 3). Heights per layer count reported on 50 folded shirts, as decision 029 did | Reported, no gate |
| Throughput | Replaced by the data budget (amendment 1), measured later with Phase D's plan | Each chunk's rate, the per-episode CPU time and the rate of a clean 10-process chunk are reported; they are not the data budget |
| Browser | The 0.5× live bar is dropped (amendment 2) | Not run |
| Parity | Stays (amendment 4); from this cloth (decision 037) | A separate item |

**Episodes.** Exactly decision 029's: Gate B's paired seeds 20000–21999, the set every candidate runs on (folds 20000–20999 with no grasp noise, pick-and-place 21000–21499 and drops 21500–21999 with grasp noise), the garment, its Tier-1 start and decision 026's material drawn per seed by the same sampler, floating grippers. Only the cloth differs: `emp256_m0.5_2k_mu_mem256` is `emp256_m0.5_2k` with cloth–cloth contacts at contact dimension 3 (decision 026's μ 0.404 acts), elliptic cones and a 256 MB MuJoCo arena; the solver keeps its cap of 100 iterations (the friction-cloth PR's check). No held-out seed is used.

**Harness.** `training/cloth/gate_b.py --cloth emp256_m0.5_2k_mu_mem256`. The default cloth and the recorded 3 Dec readings are unchanged: `tests/test_gate_b_rescore.py` re-scores run `20261203-164950-B-gate-score`'s 2,000 inputs and gets every reading and verdict it recorded.

**Chunks.** The fold stage is about 5 hours and the stress stage about 3 hours on 10 processes at this cloth's ~190 episodes per hour, and one heavy-job hold that long would block every other job. So each stage runs in chunks of 100 seeds, each its own run, registry line (gate null) and tag, about 35 minutes under the heavy-job lock and the memory guard, at most 10 processes. The order alternates fold and stress chunks, and drops and pick-and-place among the stress chunks, so that each kind shows early:

`fold 20000–20099`, `stress 21500–21599`, `fold 20100–20199`, `stress 21000–21099`, `fold 20200–20299`, `stress 21600–21699`, `fold 20300–20399`, `stress 21100–21199`, `fold 20400–20499`, `stress 21700–21799`, `fold 20500–20599`, `stress 21200–21299`, `fold 20600–20699`, `stress 21800–21899`, `fold 20700–20799`, `stress 21300–21399`, `fold 20800–20899`, `stress 21900–21999`, `fold 20900–20999`, `stress 21400–21499`.

*Changed after the first nine chunks (5 Dec 23:28 to 6 Dec 06:53):* the last 11 chunks became 8, each still one heavy-lock hold under about 45 minutes: `stress 21700–21899`, `fold 20500–20624`, `stress 21200–21399`, `fold 20625–20749`, `stress 21900–21999`, `fold 20750–20874`, `stress 21400–21499`, `fold 20875–20999`. The heavy lock goes to whichever waiting job polls first, and with several other agents' jobs waiting, the tenth chunk waited six hours for it; fewer chunks need fewer turns. The interim readings of the first nine chunks had been read. Chunk boundaries change no episode: each episode depends only on its seed (the chunk test below), and `score` still needs every seed exactly once.

Each chunk runs from a clean tree in a run worktree; its registry line is committed and its tag set before the next chunk starts. A chunk starts only with at least 35% charge, on mains power or not, and after a pause only once the charge is back at 60%: the 60 W adapter does not keep up with 10 busy cores (the parity session's battery fell from 94% to 59% on mains power). Every line records the power state. (Changed during chunk 1, from "on mains power or with at least 40%", before any result was read.) *Changed again on 6 Dec, during the tenth chunk:* a chunk starts only on mains power and while no pause marker is set, because Connor asked that afternoon to pause the energy-intensive jobs while the Mac ran on battery. The tenth chunk (`stress 21700–21899`, started 12:51) ran through a sleep of the Mac (13:12:54–14:01:48, `pmset` log) and was then stopped with SIGSTOP from 14:04 at Connor's request, keeping the heavy lock, until mains power was back. Its outcomes are unaffected (nothing in the runner depends on wall-clock time), and its CPU time per episode is unaffected, but its wall-clock numbers (the chunk's rate, wall time per episode) are invalid and are left out of every rate below. `gate_b score --cloth emp256_m0.5_2k_mu_mem256` then reads all the chunks (17 after the change above) and decides stability and layering only if they cover seeds 20000–21999 exactly once, each registered clean at the same robot-sim commit as this cloth. A chunked run gives the same episodes as one run (`tests/test_gate_b_friction.py`).

**MuJoCo warnings.** Any warning fails an episode's stability, as decision 028's addendum defines it. `mjWARN_CNSTRFULL` (an arena overflow, which clears every constraint row for that step) is counted on its own: such an episode is invalid, as in the flex fold-rate study.

**Heights per layer count.** `gate_b_depth.py --cloth ...` on the first fold chunk's first 50 shirts (seeds 20000–20049), rendered as decision 029 rendered them. No gate.

**Clips.** Fold seed 20004 and drop seed 21857, the seeds of the 3 Dec clips on the old cloth, so the two pair with them.

**If a check fails.** If stability or layering fails, the records are finished and the item stops and asks with the numbers: Gate B would be failing after its fallback (spec 3).

## Results

**Stability FAILS; layering PASSES** (read by `20261207-013123-B-gate-score` over the 17 chunk runs, which cover seeds 20000–21999 exactly once, each registered clean at robot-sim `de51b86` on this cloth). 1,997 of 2,000 episodes are stable. The 3 that are not are fold episodes that end the hem fold with one edge stretched past 1.3× at rest. Nothing else failed: no NaN, explosion, runner stop, MuJoCo warning (`mjWARN_CNSTRFULL` included) or error in any episode. By the protocol, the item stopped here and asked Connor. *On 7 Dec 2026 he kept the FAIL on record and waived it for this cloth, with a stretch flag on Phase D's episodes ([decision 043](../decisions/043-gate-b-training-cloth-waiver.md); "Connor's answer" below).*

### Stability

| | Episodes | Stable | Rest stretch ≥ 1.3× | NaN, explosion, warning, error | Worst rest stretch (seed) | 99th percentile | Same seeds, 3 Dec cloth: worst, 99th percentile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Folds | 1,000 | **997** | **3** | 0 | **1.322×** (20509) | 1.236× | 1.287×, 1.196× |
| Pick-and-place | 500 | 500 | 0 | 0 | 1.258× (21026) | 1.127× | 1.223×, 1.106× |
| Drops | 500 | 500 | 0 | 0 | 1.206× (21607) | 1.125× | 1.152×, 1.117× |

The three failures:

| Seed (run) | Worst edge after the hem fold → after the final settle | Second-worst edge | Same seed, 3 Dec cloth | Fold |
| --- | --- | --- | --- | --- |
| 20509 (`20261206-171410-B-gate-fold`) | 1.322× → 1.318× | 1.245× | 1.111× | success (IoU 0.768) |
| 20386 (`20261206-040104-B-gate-fold`) | 1.301× → 1.319× | 1.192× | 1.082× | success (IoU 0.745) |
| 20170 (`20261206-002044-B-gate-fold`) | 1.306× → 1.306× | 1.188× | 1.101× | success (IoU 0.810) |

In each, a single edge of the back panel is at or over the bar. It lies inside the folded stack, 11–24 mm above the table with 12–13 vertices of cloth above it (the stack is 47–65 mm high there). In these three, the worst edge after either side fold is at most 1.066×. The stretch first passes 1.3× at the hem fold's settle and holds through the 0.5 s final settle. On the 3 Dec cloth the same seeds rest at 1.08–1.11×. The whole fold distribution has moved up. The median worst rest stretch is 1.132× against 1.095× on the 3 Dec cloth, it is higher on 824 of the 1,000 seeds, 39 episodes are at or over 1.2× and 7 at or over 1.25×. Cloth–cloth friction holding stretched edges in place is one explanation; it was not tested. The stress episodes, mostly single-layer, moved little (drops: higher on 248 of 500).

**Off the table** (reported apart, Connor's answer 4): no shirt left the table. 186 ended partly off (pick-and-place 92, up to 471 vertices; drops 90, up to 684; folds 4, one vertex each) and 1,814 on it. Seven more had a vertex off the table at a logged state but not at the last. Runner stops: none.

**MuJoCo warnings:** none of any type in 2,000 episodes, so no `mjWARN_CNSTRFULL` and no invalid episode. The 256 MB arena held.

### Layering (Connor's 5 Dec ruling, on the mean over the 1,000 fold episodes)

| After | Mean | 95% interval | Bar | Episodes ≥ 1% | Episodes ≥ the bar | Median, max | Same seeds, 3 Dec cloth (paired) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Left side fold | **0.283%** | 0.253–0.314% | < 1% | 89 | 89 | 0.101%, 3.66% | 0.259%; higher on 323, lower on 240 (Wilcoxon p = 0.0014) |
| Right side fold | **0.412%** | 0.374–0.450% | < 1% | 139 | 139 | 0.103%, 4.47% | 0.344%; 444 / 348 (p = 4.4 × 10⁻⁵) |
| Hem fold | **1.410%** | 1.336–1.488% | < 2% | 549 | 220 (≥ 2%) | 1.113%, 9.46% | 0.822%; 685 / 278 (p = 2.0 × 10⁻⁴⁹) |

All three means are under their bars: **PASS**. 565 episodes are at or over 1% after at least one fold (reported). Friction raises the crossings after every fold, most after the hem fold (+0.59 points). The fold-rate study saw the same on its 50 nominal-material episodes (1.13% after the hem fold against 0.62%).

### Fold success (informational: spec 1's metric, the scripted fold)

**749 of 1,000 (74.9%, Wilson 95% 72.1–77.5%)**, against 350 of 1,000 on the 3 Dec cloth on the same seeds and material. 443 fold only on this cloth and 44 only on the old one (exact p = 5.0 × 10⁻⁸⁴). Untucked starts fold 489 of 505, tucked starts 260 of 495. The script is decision 028's, not the expert's (decision 042).

### Heights per layer count (no gate; amendment 3)

`20261207-013125-B-gate-depth` (155.6 s, mains power) re-rendered the logged final states of the first 50 folded shirts (seeds 20000–20049, chunk `20261205-232834-B-gate-fold`) as decision 029 rendered them: ZED Mini left at HD2K. Heights above the table per mesh layer count (median, 10th–90th percentile), with the 3 Dec cloth's in brackets:

| Layers | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| Training cloth | 12.3 mm (4.8–33.8) | 30.3 (17.3–53.3) | 40.3 (28.3–52.3) | 51.3 (36.3–64.3) | 45.8 (36.8–64.3) | 57.3 (43.3–75.3) |
| 3 Dec cloth | 9.3 (4.8–28.8) | 26.3 (12.8–45.8) | 31.3 (17.3–50.3) | 40.8 (25.8–57.3) | 41.8 (30.8–58.8) | — |

The folded shirts stand 3–10.5 mm taller at each even count. As on 3 Dec, the counts overlap. Decision 029's order reading (no gate here) puts 41.0% of the scored pixels closest to their own count's median, against 46.0% on 3 Dec, and the medians rise with the count in 1 of 50 shirts (1 of 50 on 3 Dec). The still is `media/clips/gate-b-friction-depth-layers.png`.

### Speed (reported; not the data budget, which needs Phase D's plan)

| | CPU time per episode (mean) | 10-process chunks: episodes per hour |
| --- | --- | --- |
| Folds | 176.0 s | 193.7–203.1 (9 chunks; median 198.7) |
| Pick-and-place | 96.4 s | 339.8–384.3 (4 chunks; median 366.1) |
| Drops | 88.9 s | 388.1–407.1 (3 chunks; the fourth's wall time is invalid, below) |

A clean 10-process chunk is `20261205-232834-B-gate-fold`: 100 fold episodes in 1,836 s, **196.1 episodes per hour**, on mains power with no other heavy job (heavy lock). The 3 Dec cloth ran the same fold stage at 421.2 per hour on 10 processes, so a fold episode costs about 2.1 times as much here. Each chunk's rate is measured, never extrapolated. All 2,000 episodes took 74.6 CPU hours. The chunk `20261206-125118-B-gate-stress` (drops 21700–21899) ran through a sleep of the Mac (13:12:54–14:01:48) and was then stopped from 14:04 to 16:53 at Connor's request while the Mac ran on battery. Its outcomes and CPU times stand, but its wall times (114.5 per hour, 313 s per episode) do not, and they are left out above.

### Chunks

| Run | Seeds | Kind | Wall | Episodes per hour | CPU s per episode | Power (start → end) |
| --- | --- | --- | --- | --- | --- | --- |
| `20261205-232834-B-gate-fold` | 20000–20099 | folds | 1,836 s | 196.1 | 175.8 | mains 99% → mains 99% |
| `20261206-000559-B-gate-stress` | 21500–21599 | drops | 884 s | 407.1 | 85.7 | mains 99% → mains 99% |
| `20261206-002044-B-gate-fold` | 20100–20199 | folds | 1,784 s | 201.8 | 173.9 | mains 99% → mains 99% |
| `20261206-005029-B-gate-stress` | 21000–21099 | pick-and-place | 937 s | 384.3 | 90.7 | mains 99% → mains 98% |
| `20261206-014315-B-gate-fold` | 20200–20299 | folds | 1,789 s | 201.2 | 172.0 | mains 100% → mains 100% |
| `20261206-034110-B-gate-stress` | 21600–21699 | drops | 893 s | 403.2 | 86.4 | mains 100% → mains 100% |
| `20261206-040104-B-gate-fold` | 20300–20399 | folds | 1,823 s | 197.5 | 175.7 | mains 100% → mains 100% |
| `20261206-052800-B-gate-stress` | 21100–21199 | pick-and-place | 963 s | 373.7 | 92.2 | mains 100% → mains 100% |
| `20261206-062322-B-gate-fold` | 20400–20499 | folds | 1,772 s | 203.1 | 170.9 | mains 100% → mains 98% |
| `20261206-125118-B-gate-stress` | 21700–21899 | drops | 6,289 s (invalid: sleep, pause) | — (invalid) | 91.4 | mains 80% → mains 66% |
| `20261206-171410-B-gate-fold` | 20500–20624 | folds | 2,265 s | 198.7 | 176.4 | mains 77% → mains 77% |
| `20261206-180657-B-gate-stress` | 21200–21399 | pick-and-place | 2,009 s | 358.5 | 98.3 | mains 84% → mains 85% |
| `20261206-190158-B-gate-fold` | 20625–20749 | folds | 2,243 s | 200.6 | 175.1 | mains 99% → mains 99% |
| `20261206-203526-B-gate-stress` | 21900–21999 | drops | 928 s | 388.1 | 89.6 | mains 99% → mains 99% |
| `20261206-214658-B-gate-fold` | 20750–20874 | folds | 2,323 s | 193.7 | 180.5 | mains 99% → mains 100% |
| `20261206-223613-B-gate-stress` | 21400–21499 | pick-and-place | 1,059 s | 339.8 | 102.4 | mains 100% → mains 100% |
| `20261206-230609-B-gate-fold` | 20875–20999 | folds | 2,317 s | 194.2 | 181.5 | mains 100% → mains 100% |

### Clips and figure

- `20261207-013401-B-gate-render`: fold seed 20004 (`media/clips/gate-b-friction-fold-top.mp4`, `-persp.mp4` and their final stills): success (IoU 0.73), 0.00% / 0.00% / 0.45% inside another layer, rest stretch 1.133×. It pairs with the 3 Dec clip of the same seed (`media/clips/gate-b-fold-*`).
- `20261207-013622-B-gate-render`: drop seed 21857 (`media/clips/gate-b-friction-drop-*`): dropped from 35 cm, rest stretch 1.059×. It pairs with `media/clips/gate-b-drop-*`.
- `20261207-013733-B-gate-render`: fold seed 20509, the worst rest stretch (`media/clips/gate-b-friction-fold-stretch-*`): success (IoU 0.77), 1.322× after the hem fold. The stretched edge is inside the stack and cannot be seen.
- Each clip re-ran its seed at the chunks' code, and each is identical to its Gate B record on the compared fields.
- Figure: `docs/studies/gate-b-friction/gate-b.png` (`figures/gate_b.py --fold <9 fold chunks> --stress <8 stress chunks> --score 20261207-013123-B-gate-score --out docs/studies/gate-b-friction`): layering after each fold against the 5 Dec bars, and the worst rest stretch per episode by kind against 1.3×.
- The depth still: `media/clips/gate-b-friction-depth-layers.png` (`20261207-013125-B-gate-depth`).

### What this means

Spec 6's stability bar is "worst edge stretch < 1.3× at rest" in each of the 2,000 episodes, and decision 029 keeps "a rest stretch of 1.3× or more" a failure. On the training cloth, 3 of the 1,000 folds break it, by up to 0.022, in a single edge each. These are the first rest-stretch failures in any Gate B run. The 3 Dec cloth's worst was 1.287×. So Gate B fails on the cloth Connor chose for training, and spec 3 stopped the item until he decided. The layering ruling passes, and the cloth folds more than twice as often as the 3 Dec cloth. The question and its options are in the PR and in the journal (7 Dec 2026).

### Connor's answer (7 Dec 2026)

He chose option (c), in his words:

> 1c. Keep the FAIL on record and waive it for emp256_m0.5_2k_mu_mem256:
>     one edge per episode, inside the stack, folds succeed, no other sign
>     of instability. Flag every Phase D episode (expert and DAgger) with
>     any edge over 1.3x at rest, leave flagged ones out of training, and
>     stop if more than 1% get flagged.

[Decision 043](../decisions/043-gate-b-training-cloth-waiver.md) records it. Every result above stands as recorded, and the stability row stays FAIL. The waiver covers this cloth only; any other cloth still has to pass the bar. Decision 043 also defines the Phase D rule: the reading is `gate_b.rest_worst`, at the settles where Gate B takes it, flagged at 1.3× or more; flagged episodes are logged and left out of every training set; Phase D stops and asks Connor when more than 1% of its episodes (and at least 2) are flagged, in one run or cumulatively. The expert v2 and data-generation items build it. Gate B on the training cloth stands at: stability FAIL, waived; layering PASS; parity PASS (decision 044); the data budget not yet measured.
