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

Each chunk runs from a clean tree in a run worktree; its registry line is committed and its tag set before the next chunk starts. A chunk starts only on mains power or with at least 40% charge, and every line records the power state. `gate_b score --cloth emp256_m0.5_2k_mu_mem256` then reads all 20 chunks and decides stability and layering only if they cover seeds 20000–21999 exactly once, each registered clean at the same robot-sim commit as this cloth. A chunked run gives the same episodes as one run (`tests/test_gate_b_friction.py`).

**MuJoCo warnings.** Any warning fails an episode's stability, as decision 028's addendum defines it. `mjWARN_CNSTRFULL` (an arena overflow, which clears every constraint row for that step) is counted on its own: such an episode is invalid, as in the flex fold-rate study.

**Heights per layer count.** `gate_b_depth.py --cloth ...` on the first fold chunk's first 50 shirts (seeds 20000–20049), rendered as decision 029 rendered them. No gate.

**Clips.** Fold seed 20004 and drop seed 21857, the seeds of the 3 Dec clips on the old cloth, so the two pair with them.

**If a check fails.** If stability or layering fails, the records are finished and the item stops and asks with the numbers: Gate B would be failing after its fallback (spec 3).

## Results

Pending: the runs had not finished when this protocol was committed.
