# Gate B parity on the flex training cloth: native headless against Simulo's flex-run

Spec 6, Gate B, the parity row, which Connor's amendment 4 keeps (his answers of 4 Dec 2026, recorded as decision 036: parity stays; flex is built into Simulo's worker, with the vertex streaming, the bending repairs and the collision patches, and measured). Robot-sim's `feat/bimanual-fold` at `de51b86` (PR #60, robot-sim decision 038) has flex in Simulo's worker and its headless runner `flex-run`. Decision [040](../decisions/040-gate-b-parity-protocol.md) records the choices made in Connor's place; this report gives the method and the numbers.

**Headline: Gate B parity FAILS, measured on decision 026's nominal material, not Gate B's per-seed material draw** (decision 040), with floating grippers. On the frozen set `gateB_parity`, run once (`20261205-130047-B-gate-parity`), native and Simulo outcomes agree on **40 of 50** episodes against spec 6's 45 (80%, Wilson 95% interval 67–89%). The two sides fold equally often, 21 of 50 each, so spec 3's stop (success rates more than 10 points apart) is not reached. The 10 disagreements split 5 and 5: 16 episodes fold on both sides, 5 on native only and 5 on Simulo only (exact p = 1.0).

**Why they disagree.** The two sides run the same MuJoCo version (3.7.0: native Python, and npm `@mujoco/mujoco` 3.6.1, whose WebAssembly build reports 3.7.0) on byte-identical bundles, and Simulo replays the native actions exactly (0 of 50 episodes differ in any pick, yaw or place). The first grasp holds the same vertex ids on both sides in 49 of 50 episodes. But the cloth leaves the first fold step centimetres apart (median worst vertex 7.1 cm, mean vertex 0.8 cm), as decision 038 saw on its example, and the later grasps then catch different cloth: the same vertex ids in 29 of 50 episodes at the second step and 1 of 50 at the hem fold. Spec 1's outcome is a threshold on the footprint IoU, and every one of the 10 disagreements has an IoU within 0.05 of the 0.70 bar on at least one side. The native and Simulo IoUs of the same episode correlate at 0.62 (0.42 on the training seeds). So parity on this cloth measures how many episodes land near the IoU bar more than it measures the port.

**Informational, training seeds 1000–1049** (`20261205-123038-B-flex-parity`, decides nothing): agree 39 of 50; native folds 8, Simulo 11. The native side reproduces the fold-rate study's run of the same starts exactly (`20261204-195549-B-flex-fold-rate`: the same success and the identical IoU value on 50 of 50).

**Real-time factor (amendment 2).** On 10 processes, flex-run runs a 50-episode batch, the size of S1, in 630 s and 646 s (286 and 279 episodes per hour); native runs the same episodes in 416 s and 445 s (432 and 405 per hour). Each flex-run process steps the cloth at 0.12× real time (mean over episodes, compile excluded); with its 25 s compile per episode and the batch's tail, the batch gives 0.09 simulated seconds per wall second per process. Per process the rate falls as processes are added: flex-run runs 45, 164 and 286 episodes per hour on 1, 4 and 10 processes (stepping at 0.18×, 0.17× and 0.12× real time), native 65, 239 and 432.

What is not covered: Gate B's randomized material, Gate B's pick-and-place and drop episodes, full arms (flex-run has an arms mode but there is no native full-arm runner to compare it with), and Chrome (flex-run is the worker's code under Node, not the browser). The data budget stays unmeasured: it needs Phase D's plan.

## 1. Question

Spec 6, Gate B: "Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes". Decision 029 (PR #17, on hold) could not measure it: Simulo had no flex cloth at robot-sim `6ff624c`, and its protocol says only "Spec 6's check". Spec 3 adds a stop: "native and Simulo success differ by more than 10 points".

## 2. Protocol (frozen with the harness before the gate run)

The harness is `training/eval/flex_parity.py`; its docstring is the protocol, committed with its tests at `dd1fbac` before any gate seed ran. Decision 040 records the choices made in Connor's place.

- **Episode.** The Tier-1 floating-gripper scripted fold on the accepted training cloth `emp256_m0.5_2k`, exactly as robot-sim's `scripts/bimanual-flex/flex_scene.py` (at the pin `de51b86`) defines it: its bundle (`write_bundle`: this repo's `build_scene` exported as `floating.xml`, checked by flex_scene.py to recompile to the same model) and its `episode` (`scripted_fold.run_episode`, FoldScript defaults, no grasp noise). flex_scene.py is imported from the read-only robot-sim worktree, never copied.
- **Native** = `flex_scene.episode` on the bundle, MuJoCo 3.7.0 (Python), one process per episode. It writes the executed actions (`simulo-flex-actions/1`: each gripper's pick point, yaw and place point), the final vertices and the states at every step boundary. An observer on `AttachmentGrasp.close` records which vertices each grasp holds.
- **Simulo** = robot-sim's `flex-run` (Node, the worker's own `src/physics/flex/` code, `pnpm headless:build` at the pin) on the same bundle with the native episode's action list. flex-run uses an explicit pick over a pick vertex, so both sides pick, turn and place at the same points: the same seeds and actions, open loop. Each run also checks that flex-run executed exactly those numbers (`actions_max_abs_diff`). The WASM engine is npm `@mujoco/mujoco` 3.6.1, which reports engine version 3.7.0 (`mj_versionString`, recorded in each run's config): the same MuJoCo version, compiled to WebAssembly.
- **Outcome** = spec 1's success (IoU ≥ 0.70, footprint ≤ 40% of the flat footprint, no vertex off the table, ≤ 12 steps), scored by the same native scorer on each side's final vertices (`flex_scene.score`, which calls `training/eval/fold_metric.py`), and the episode ran to its end. Reported per episode as well: each condition, the vertex distances between the two final states and at every step boundary, the held counts per step, and whether both sides' grasps held the same vertex ids. Simulo's ids come from `tools/flex_parity/grasps.ts`, which re-runs each job on the pinned checkout's own modules with an observer on `grasp.close`; its final state must equal flex-run's byte for byte, or that episode's ids are not reported.
- **Material.** Decision 026's nominal values, as in every flex_scene.py bundle; not Gate B's per-seed draw (decision 040).
- **Seeds.** Informational: training seeds 1000–1049, decision 028's grid seeds, which pair with the fold-rate study (`20261204-195549-B-flex-fold-rate` ran the same 50 starts natively on `emp256_m0.5_2k`). Gate: the 50 seeds of the frozen set `gateB_parity` (`experiments/heldout_seeds.json`, "Gate B Simulo vs headless parity episodes"), bundled through the evaluation-only sampler `training/eval/heldout_sampler.py` and flex_scene.py's own writer, run once.
- **Gate number.** Episodes whose native and Simulo outcomes agree, of the 50. Bar: 45 (spec 6's 90%). Spec 3 stops the run if the two success rates differ by more than 10 points. A registry line decides `B-parity` only from clean trees at the pinned commit, on exactly the set's 50 seeds, with every episode run on both sides.
- **Descriptive, not the bar.** Most episodes on this cloth fail on both sides (the fold-rate study: 8 of 50 fold on seeds 1000–1049), so raw agreement is high by chance alone. The agreement expected by chance from the two success rates and Cohen's kappa are reported next to it; they do not change the bar.

## 3. Results

Tables from `python figures/flex_parity.py --run 20261205-130047-B-gate-parity --training 20261205-123038-B-flex-parity --pair 20261204-195549-B-flex-fold-rate --bench 20261205-133051-B-parity-bench-simulo,20261205-133729-B-parity-bench-simulo,20261205-134449-B-parity-bench-native,20261205-134925-B-parity-bench-native`. Both runs: clean trees, robot-sim at the pin `de51b86` (`pnpm headless:build` at the start of each run), 10 processes, under the memory guard and the heavy lock. The harness is the one committed at `dd1fbac` before any gate seed ran; the gate run's code commit `494501a` adds only the figure script and the training run's registry line.

### 3.1 Agreement

| Run | Seeds | Episodes | Native folds | Simulo folds | Difference (points) | Agree | Both fold | Native only / Simulo only, exact p | By chance; Cohen's kappa | Bar (45/50) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | training 1000–1049 | 50 | 8 | 11 | -6 | 39 | 4 | 4 / 7, p = 0.55 | 34.5; 0.29 | informational |
| `20261205-130047-B-gate-parity` | gateB_parity | 50 | 21 | 21 | +0 | 40 | 16 | 5 / 5, p = 1 | 25.6; 0.59 | FAIL |

![Gate B parity](flex-parity/parity.png)

*Left: native outcome against Simulo's (blue: the outcomes agree; orange: they differ). Middle: per episode, the worst-vertex distance (dot) and the mean vertex distance (dash) between the two final states, log scale, coloured by agreement. Right: the worst-vertex distance at each step boundary for every episode (thin) and the median (black).*

- **Gate (`gateB_parity`): 40 of 50, FAIL** against 45. Agreement expected by chance from two independent sides with these success rates is 25.6 of 50; Cohen's kappa 0.59.
- **Training seeds: 39 of 50** (informational). Chance alone gives 34.5, kappa 0.29: on these starts most episodes fail on both sides (35 of 50), so the raw agreement says little.
- **No side folds more often.** 21 and 21 on the gate set (5 and 5 discordant, p = 1.0), 8 and 11 on the training seeds (4 and 7, p = 0.55). Every failure on either side, in either run, is the IoU condition alone: no episode failed the area, table or step conditions, and every episode ran to its end on both sides (`ok` 50 of 50).
- **Median IoU** 0.689 native and 0.674 Simulo on the gate set (0.645 and 0.647 on the training seeds); the median absolute IoU difference within an episode is 0.039 (0.041).

### 3.2 Where the two sides split

| Run | Held counts equal: step 1 / 2 / 3 | Held vertex ids equal: step 1 / 2 / 3 | Worst-vertex distance, median (cm): start settle / left side / right side / hem up / final settle |
| --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | 50 / 37 / 4 | 50 / 30 / 1 | 0.00 / 7.44 / 9.26 / 12.21 / 12.17 |
| `20261205-130047-B-gate-parity` | 49 / 37 / 3 | 49 / 29 / 1 | 0.00 / 7.14 / 9.74 / 11.70 / 11.82 |

| Run | IoU, Simulo − native: median abs (largest) | IoU correlation, native vs Simulo | Episodes with an IoU within 0.05 of 0.70 (either side) | Disagreements with an IoU within 0.05 of 0.70 | Starts > 1 mm apart after the start settle (tucked) | Worst after the start settle (mm) | > 1 cm apart after the first fold step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | 0.041 (0.206) | 0.42 | 30 | 10 of 11 | 11 (9) | 11.8 | 49 of 50 |
| `20261205-130047-B-gate-parity` | 0.039 (0.259) | 0.62 | 35 | 10 of 10 | 16 (14) | 17.4 | 48 of 50 |

- **Before any grasp.** After the 1 s start settle, the median worst-vertex distance is 0.02 mm on the gate set (0.03 mm on the training seeds). But 16 of the 50 gate starts (11 of the training starts) already differ by more than 1 mm, 14 (9) of them tucked (a sleeve or corner under the shirt, decision 027), where cloth touches cloth from the first step; the largest is 17.4 mm. On one of them (seed 2025244799, 15.2 mm apart) the first grasp already catches different vertices.
- **The first fold step.** Both sides pick the same points (the native picks, replayed), and the first grasp holds the same vertex ids in 49 of 50 gate episodes (50 of 50 on the training seeds). By the end of that step the cloth is a median 7.1 cm apart at the worst vertex (0.8 cm on the mean vertex); 48 of the 50 gate episodes (49 of 50 on the training seeds) are more than 1 cm apart there.
- **The later steps.** Both sides still pick at the native points, but the cloth under them has moved: the grasps hold the same vertex ids in 29 of 50 episodes at the second step and 1 of 50 at the hem fold (held counts equal 37 and 3 of 50). The final states are a median 11.8 cm apart at the worst vertex (3.2 cm on the mean), at most 30.6 cm.
- **Near the bar.** 35 of the 50 gate episodes have an IoU within 0.05 of 0.70 on at least one side, and all 10 disagreements are among them (training seeds: 30 such episodes, 10 of the 11 disagreements). Spec 1 turns a continuous IoU into a pass or fail at 0.70, and the episodes that flip are the ones near it.
- **Tucked or not.** On the gate set 19 of 24 tucked starts agree and 21 of 26 untucked ones.

![The cloth at each step boundary](flex-parity/states.png)

*One gate episode whose outcomes agree (both fold, the smallest final distance among them) and one whose outcomes differ (the largest IoU difference), picked by the rule in `figures/flex_parity.py`. Each row is one side; each panel the cloth from above at a step boundary, shaded by height. Seed 2036887340 is a tucked start (right sleeve) 9.6 mm apart after the start settle. Both sides' first grasps hold the same vertices, but the left-side fold already leaves the shoulders 12.4 cm apart at the worst vertex; the later grasps hold different vertices, and after the hem fold Simulo's cloth lies bunched higher over a smaller footprint (area ratio 0.18 against 0.25): IoU 0.49 against native's 0.75.*

### 3.3 Checks on the measurement

| Run | Actions not replayed exactly | Grasp tool final state differs from flex-run's / missing | Native re-score differs from its record |
| --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | 0 | 0 / 0 | 0 |
| `20261205-130047-B-gate-parity` | 0 | 0 / 0 | 0 |

- **Same actions.** flex-run's `executed` record equals the native action list in every pick, yaw and place, exactly, in 100 of 100 episodes.
- **Same scorer.** Re-scoring each native final state with `flex_scene.score` gives the native episode's own record in 100 of 100.
- **Simulo's grasp ids belong to the scored episode.** The grasp tool's final state is byte-identical to flex-run's in 100 of 100.
- **The native side is the training cloth's native episode.** On seeds 1000–1049 it reproduces the fold-rate study's run of `emp256_m0.5_2k` (`scripted_fold.seeded_episode`, not flex_scene.py's bundle path) exactly: same success and identical IoU on 50 of 50.

| This run's native side | Paired run | Seeds in both | Same success | Same IoU, exactly | Largest IoU difference |
| --- | --- | --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | `20261204-195549-B-flex-fold-rate` | 50 | 50 | 50 | 0 |

- **The gate bundles are the training construction's.** For training seeds 1000 and 1001, the gate path (the evaluation sampler's start and flex_scene.py's own writer) writes the same scene, cloth and garment files byte for byte as `flex_scene.py bundle --seed N`, and `write_heldout_bundle` itself differs only in the manifest's labels (`tests/test_flex_parity.py`). *(7 Dec 2026, after PR #31's post-approval review: at the lock `7ef1a21`, where flex_scene.py's own default is the training cloth, these tests had silently written the training cloth, since the bundle writers fell back to that default. Every writer now needs its cloth, and these tests name `emp256_m0.5_2k` on both sides and check it. Their byte comparisons are unchanged, and no recorded run changes: the harness's `run` always named its cloth.)*
- **The gate set's fold rate.** 21 of 50 natively, against 8 of 50 on seeds 1000–1049. The same cloth folds 21 of 50 on seeds 6000–6049 (`20261203-051216-B-flex-layer-replicate`, nominal material) and 350 of 1,000 in Gate B (randomized material), so 8 of 50 is the low draw (the fold-rate study, PR #26).

## 4. Real-time factor and throughput (amendment 2)

| Run | Side | Processes | Episodes | Batch wall (s) | Episodes per hour | Stepping RTF, mean (min–max) | Aggregate sim-s per wall-s per process | Stepping wall per episode, mean (s) | Compile or build, mean (s) | Final states identical to the source run | Power (start → end) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261205-123038-B-flex-parity` | native | 10 | 50 | 416 | 432 | 0.158 (0.135–0.173) | 0.141 | 74.3 | 4.5 | — | AC Power; 94%; charging → AC Power; 79%; charging |
| `20261205-123038-B-flex-parity` | Simulo | 10 | 50 | 630 | 286 | 0.121 (0.106–0.132) | 0.093 | 97.5 | 24.9 | — | AC Power; 94%; charging → AC Power; 79%; charging |
| `20261205-130047-B-gate-parity` | native | 10 | 50 | 445 | 405 | 0.148 (0.128–0.165) | 0.133 | 79.8 | 4.6 | — | AC Power; 79%; charging → AC Power; 59%; charging |
| `20261205-130047-B-gate-parity` | Simulo | 10 | 50 | 646 | 279 | 0.118 (0.101–0.130) | 0.091 | 100.3 | 25.5 | — | AC Power; 79%; charging → AC Power; 59%; charging |
| `20261205-133051-B-parity-bench-simulo` | Simulo | 1 | 5 | 397 | 45 | 0.184 (0.168–0.197) | 0.144 | — | 17.2 | 5 of 5 (`20261205-123038-B-flex-parity`) | AC Power; 59%; charging → AC Power; 58%; charging |
| `20261205-133729-B-parity-bench-simulo` | Simulo | 4 | 20 | 439 | 164 | 0.170 (0.151–0.183) | 0.132 | — | 18.2 | 20 of 20 (`20261205-123038-B-flex-parity`) | AC Power; 58%; charging → AC Power; 57%; charging |
| `20261205-134449-B-parity-bench-native` | native | 1 | 5 | 276 | 65 | 0.220 (0.197–0.233) | 0.207 | — | 2.8 | 5 of 5 (`20261205-123038-B-flex-parity`) | AC Power; 57%; charging → AC Power; 57%; charging |
| `20261205-134925-B-parity-bench-native` | native | 4 | 20 | 301 | 239 | 0.210 (0.180–0.227) | 0.193 | — | 3.1 | 20 of 20 (`20261205-123038-B-flex-parity`) | AC Power; 57%; charging → AC Power; 56%; charging |

- **An S1-sized batch.** 50 episodes headless on 10 processes take 630 s (training seeds) and 646 s (the gate set), about 11 minutes. S1 itself runs a policy, not the scripted fold, so this is the cloth's cost for 50 episodes, not S1's.
- **Real-time factor per process.** flex-run steps the cloth at 0.184× real time on 1 process, 0.170× on 4 and 0.12× on 10 (each episode's simulated over stepping time, compile excluded). Each episode also compiles its scene afresh, 17–25 s against native's 3–5 s build; with that and the batch's tail, the aggregate is 0.144×, 0.132× and 0.09× simulated seconds per wall second per process. Native steps at 0.220×, 0.210× and 0.15×.
- **Episodes per hour.** flex-run 45 (1 process), 164 (4), 286 and 279 (10); native 65, 239, 432 and 405. On 1 process WASM steps at 0.84× native's speed (the same 5 episodes). On 10 processes a flex-run episode takes about 43 s longer than a native one, roughly half in stepping (97–100 s against 74–80 s) and half in the compile (25 s against 4.5 s), from the two parity runs' per-episode records.
- **Determinism.** The 1- and 4-process benches re-ran the first 5 and 20 training seeds of `20261205-123038-B-flex-parity`. Every final state is byte-identical to that run's, on both sides (25 of 25 each), so neither side's result depends on the process count or the run.
- **The data budget (amendment 1)** needs Phase D's planned episodes and is not measured. As arithmetic only: at the 10-process rates measured here, the 48 hours of Connor's data budget (decision 036) hold about 13,400–13,700 flex-run or 19,400–20,700 native scripted-fold episodes of this cloth on nominal material.

## 5. What could close parity

Nothing was tuned toward the bar, and the gate set is spent. Each of these is Connor's to choose; none was tried.

1. **The same arithmetic on both sides.** The split comes from native and WebAssembly arithmetic diverging in a chaotic system (robot-sim decision 038: the two builds' CG solves part between physics steps 5 and 20 on its example, `src/physics/flex/flexNative.mujoco.test.ts`). Episode-level agreement near 100% needs both sides to produce the same bits: either training headless on flex-run itself (Node, the worker's code: 286 against 432 episodes per hour on 10 processes here), or a native MuJoCo build with the WebAssembly build's floating-point behaviour. Whether a native build can match bit for bit is UNVERIFIED. The first changes what spec 1 calls S2's "headless native"; both are robot-sim or build changes.
2. **A reading of parity at the level of rates.** Spec 1 already compares Simulo and headless by rate for S1 and S2 ("within 10 points"). Read that way, the gate set gives 21 against 21 (0 points; 5 and 5 discordant, p = 1.0). This would change how a frozen gate is read, so it is Connor's call; it is not applied here.
3. **Episodes that land far from the bar.** All 10 disagreements are within 0.05 IoU of 0.70. A fold that lands well above the bar on both sides would agree more. That is Phase D's expert and Connor's pending question on the training cloth (in the fold-rate study, PR #26, open: cloth–cloth friction with a 256 MB constraint arena folds 38 of 50 on seeds 1000–1049, run `20261204-194012-B-flex-fold-rate`). Neither was measured for parity here.
4. **Parity where the two sides still match.** Robot-sim decision 038's own test (`src/physics/flex/flexEpisode.mujoco.test.ts`) gates the first fold step against native: the vertices each gripper holds exactly, the carry time and the physics-step count; the states it only reports. That is a check of the port, not of outcomes, and spec 6 asks for outcomes.

## 6. Not verified, limits

- **Material.** Nominal (decision 026), not Gate B's per-seed draw: flex_scene.py's `episode` and `score` load the nominal scene and refuse any other scene hash at `de51b86`, and Gate B's material sampler is in PR #17, not on `main`. A randomized-material parity run needs both (decision 040, "What would reverse it").
- **Episode kinds.** The scripted three-step fold only, no grasp noise; Gate B's pick-and-place and drops are not ported to flex-run.
- **Full arms.** Not measured: flex-run has an arms mode (joint commands), but there is no native full-arm flex runner to compare with. Spec 6 asks for full arms in every gate.
- **Chrome.** flex-run is the worker's code under Node; the browser itself was not run, and amendment 2 drops the live-browser bar.
- **Power.** Both runs and the benches were on mains power, but the battery fell (94% → 79% over the training run, 79% → 59% over the gate run, 57–59% through the benches): the charger did not keep up with 10 processes. Whether macOS slowed the processors is UNVERIFIED; the flex feasibility study measured the same episodes 15–17% faster per process on mains power than on battery (its section 3.9), but not a draining battery on mains power.
- **Memory.** Not recorded per process by this harness; robot-sim's FLEX-RUN.md measured 335–345 MB per floating-gripper process. No run was stopped by the memory guard.

## 7. Reproduce

```sh
# a clean checkout of this repo at the run's tag; robot-sim at robot_sim.lock.json's commit, pnpm install --frozen-lockfile done
export ROBOT_SIM_DIR=/path/to/robot-sim
.agent/bin/heavylock python -m training.eval.flex_parity run --stage training --processes 10   # informational
.agent/bin/heavylock python -m training.eval.flex_parity bench --source 20261205-123038-B-flex-parity --side simulo --processes 4 --episodes 20
python figures/flex_parity.py --run 20261205-130047-B-gate-parity --training 20261205-123038-B-flex-parity --pair 20261204-195549-B-flex-fold-rate --bench 20261205-133051-B-parity-bench-simulo,20261205-133729-B-parity-bench-simulo,20261205-134449-B-parity-bench-native,20261205-134925-B-parity-bench-native
python figures/flex_parity.py --states 20261205-130047-B-gate-parity
```

The gate stage (`--stage gate`) refuses to run again: `gateB_parity` is spent for this protocol. Raw outputs (bundles, both sides' final states and boundary states, logs) are in `../bimanual-fold-raw/runs/<run_id>/`.

## 8. The training cloth `emp256_m0.5_2k_mu_mem256` (decision 044)

Connor changed the training cloth on 5 Dec 2026 (decision 037) and ruled on parity in the same answer: "Gate B's parity result must come from this cloth. Reusing the gateB_parity seeds is fine; nothing is tuned on them. If the old-cloth parity run finishes first, keep it as a check of the port." Sections 1–7 above are that check of the port, on `emp256_m0.5_2k`; this section is Gate B's parity result.

### 8.1 What changed, and what did not

- **robot-sim `7ef1a21`** (`feat/bimanual-fold`, PR #63 with PR #62, pinned in `robot_sim.lock.json`): flex_scene.py writes both cloths (`--candidate`, default the training cloth), a bundle's manifest names its cloth, and `episode`, `score` and flex-run take it from there. flex-run records each episode's arena (`arena.bytes`, `arena.peakBytes`) and MuJoCo's warnings.
- **The harness** (decision 040's `training/eval/flex_parity.py`) chooses its cloth with `--candidate` and records it in every line (`config.candidate_name`). The default stays `emp256_m0.5_2k`, so decision 040's commands mean what they meant; at `7ef1a21` that cloth still bundles byte for byte as at `de51b86` (scratch check on seeds 1000 and 1001 against run `20261205-123038-B-flex-parity`).
- **Once per cloth** (decision 044). The gate stage counts earlier gate runs by the cloth their line or folder records; a run whose cloth cannot be read counts for every cloth. The old cloth keeps exactly its one run; a second run on this cloth is refused, as decision 040 refuses one.
- **Recorded with each run** (descriptive): flex-run's memory (RSS of its process tree from `ps`, each second) and whether a system sleep fell inside a timed batch (`pmset -g log`; a timed batch that spans one has invalid clocks and is re-run for timing only).
- **Unchanged:** decision 040's protocol (section 2): nominal material, the scripted Tier-1 fold with floating grippers and no grasp noise, agreement = spec 1's success on both sides by the same native scorer, bar 45 of 50, spec 3's stop at more than 10 points apart.
- **Gate B's per-seed material draw** cannot be carried at `7ef1a21` without a robot-sim change: flex_scene.py writes only a candidate's exact scene and refuses a bundle whose scene hash is not the candidate's (`tests/test_flex_parity_friction.py`), and the draw (`gate_b.sample_material`) refuses `gateB_parity`'s seeds by range. So there is no second number on randomized material.

### 8.2 Results

**Gate B parity on the training cloth PASSES: 48 of 50 `gateB_parity` episodes agree, against 45** (run `20261206-205100-B-gate-parity-friction`, run once; Wilson 95% interval 87–99%). Native folds 39 of 50, Simulo 37 (4 points apart, so spec 3's stop is not reached): 37 fold on both sides, 2 on native only, none on Simulo only (exact p = 0.5). Agreement expected by chance from the two success rates is 31.7 of 50; Cohen's kappa 0.89. Measured on decision 026's nominal material with floating grippers and the scripted fold, as decision 040's measurement; not on Gate B's per-seed material draw.

Both runs: clean trees, robot-sim at the pin `7ef1a21` (`pnpm headless:build` at the start of each run), 10 processes, under the memory guard and the heavy lock, on mains power, no system sleep inside a timed batch. The harness is the one committed at `b61886f` before any gate seed ran on this cloth; the gate run's code commit `bd0d554` adds only the training run's registry line. Tables from `python figures/flex_parity.py --run 20261206-205100-B-gate-parity-friction --training 20261206-194202-B-flex-parity-friction --pair 20261204-194012-B-flex-fold-rate --bench 20261206-222545-B-parity-bench-simulo-friction,20261206-225354-B-parity-bench-simulo-friction,20261206-234456-B-parity-bench-native-friction,20261207-003819-B-parity-bench-native-friction --out docs/studies/flex-parity/parity-friction.png`.

#### Agreement

| Run | Seeds | Episodes | Native folds | Simulo folds | Difference (points) | Agree | Both fold | Native only / Simulo only, exact p | By chance; Cohen's kappa | Bar (45/50) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | training 1000–1049 | 50 | 38 | 37 | +2 | 45 | 35 | 3 / 2, p = 1 | 31.2; 0.73 | informational |
| `20261206-205100-B-gate-parity-friction` | gateB_parity | 50 | 39 | 37 | +4 | 48 | 37 | 2 / 0, p = 0.5 | 31.7; 0.89 | PASS |

![Gate B parity on the training cloth](flex-parity/parity-friction.png)

*As the figure in section 3.1, for the training cloth: left, native outcome against Simulo's; middle, the worst-vertex (dot) and mean (dash) distance between the two final states per episode; right, the worst-vertex distance at each step boundary.*

- **Gate (`gateB_parity`): 48 of 50, PASS.** Both disagreements are tucked starts where one side lands within 0.006 IoU of the 0.70 bar (table below).
- **Training seeds 1000–1049 (informational): 45 of 50** (native 38, Simulo 37; chance 31.2, kappa 0.73). Its native side reproduces the fold-rate study's friction run `20261204-194012-B-flex-fold-rate` exactly (checks, below). Both seeds of robot-sim PR #63's 2-seed smoke come out as it reported, to three decimals: seed 1000 folds on both (IoU 0.886 native, 0.861 Simulo), seed 1001 splits (native folds at 0.723, Simulo fails at 0.642).
- Every failure on either side, in either run, is the IoU condition alone; every episode ran to its end on both sides. Untucked starts agree 26 of 26 on the gate set (26 of 27 on the training seeds), tucked ones 22 of 24 (19 of 23).
- **Against the old cloth** (section 3, decision 040; the same seeds, harness and protocol): 48 against 40 of 50 agree; kappa 0.89 against 0.59; the native and Simulo IoUs of an episode correlate at 0.89 against 0.62; 16 against 35 episodes have an IoU within 0.05 of the bar on either side. The two sides fold far more often on this cloth (39 and 37 against 21 and 21), and most folds land well above the bar (median IoU 0.782 native, 0.769 Simulo, against 0.689 and 0.674).

#### Where the two sides split

| Run | Held counts equal: step 1 / 2 / 3 | Held vertex ids equal: step 1 / 2 / 3 | Worst-vertex distance, median (cm): start settle / left side / right side / hem up / final settle |
| --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | 49 / 38 / 13 | 48 / 33 / 5 | 0.00 / 5.12 / 6.54 / 8.31 / 8.30 |
| `20261206-205100-B-gate-parity-friction` | 49 / 47 / 18 | 49 / 37 / 6 | 0.00 / 6.17 / 6.81 / 8.71 / 8.89 |

- **The trajectories still part.** After the start settle the two sides are a median 0.05 mm apart (11 tucked starts more than 1 mm apart, at most 23.3 mm). The first grasp holds the same vertex ids in 49 of 50 gate episodes (48 of 50 on the training seeds). By the end of the first fold step 48 of 50 are more than 1 cm apart (median worst vertex 6.2 cm against 7.1 cm on the old cloth), and the grasps hold the same vertex ids in 37 of 50 at the second step and 6 of 50 at the hem fold (29 and 1 on the old cloth). The final states are a median 8.9 cm apart at the worst vertex and 1.9 cm on the mean vertex.
- **Where the held vertices first differ** (gate set): at the hem fold in 30 episodes, the right side fold in 13, the left side fold in 1 (seed 2086280311, a tucked start 1.4 mm apart after the start settle); the same vertices at all three steps in 6.
- **So the agreement comes from the outcomes, not from the states.** The same arithmetic split as on the old cloth (decision 038: native and WebAssembly arithmetic part within the first steps); friction makes the folds land far enough from the IoU bar that the split rarely flips the outcome. This is decision 040's "What could close it", option 3, measured.

| Run | IoU, Simulo − native: median abs (largest) | IoU correlation, native vs Simulo | Episodes with an IoU within 0.05 of 0.70 (either side) | Disagreements with an IoU within 0.05 of 0.70 | Starts > 1 mm apart after the start settle (tucked) | Worst after the start settle (mm) | > 1 cm apart after the first fold step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | 0.026 (0.136) | 0.86 | 16 | 4 of 5 | 9 (9) | 15.7 | 48 of 50 |
| `20261206-205100-B-gate-parity-friction` | 0.031 (0.087) | 0.89 | 16 | 2 of 2 | 11 (11) | 23.3 | 48 of 50 |

#### The disagreements and their IoU margins

| Run | Seed | Tucked | Native: folds, IoU (margin), area | Simulo: folds, IoU (margin), area | Smaller margin | First step boundary > 1 cm apart | First grasp holding other vertices |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | 1001 | yes | yes, 0.723 (+0.023), 0.23 | no, 0.642 (-0.058), 0.23 | 0.023 | left side | hem up |
| `20261206-194202-B-flex-parity-friction` | 1002 | yes | yes, 0.703 (+0.003), 0.20 | no, 0.692 (-0.008), 0.20 | 0.003 | left side | right side |
| `20261206-194202-B-flex-parity-friction` | 1036 | yes | yes, 0.735 (+0.035), 0.28 | no, 0.676 (-0.024), 0.29 | 0.024 | left side | right side |
| `20261206-194202-B-flex-parity-friction` | 1037 | no | no, 0.644 (-0.056), 0.25 | yes, 0.780 (+0.080), 0.24 | 0.056 | left side | hem up |
| `20261206-194202-B-flex-parity-friction` | 1040 | yes | no, 0.677 (-0.023), 0.24 | yes, 0.734 (+0.034), 0.22 | 0.023 | left side | left side |
| `20261206-205100-B-gate-parity-friction` | 2133916591 | yes | yes, 0.702 (+0.002), 0.21 | no, 0.694 (-0.006), 0.19 | 0.002 | left side | right side |
| `20261206-205100-B-gate-parity-friction` | 2104129476 | yes | yes, 0.734 (+0.034), 0.28 | no, 0.699 (-0.001), 0.30 | 0.001 | left side | hem up |

Margin = IoU − 0.70 (spec 1's bar); "smaller margin" is the side nearer the bar. On the gate set both disagreements sit within 0.006 of the bar on the side that fails: Simulo's 0.694 and 0.699 against native's 0.702 and 0.734.

![The cloth at each step boundary, training cloth](flex-parity/states-friction.png)

*Picked by the rule in `figures/flex_parity.py`: the agreeing episode where both fold with the smallest final distance (seed 2005862028: both fold, IoU 0.815 and 0.816, 3.7 cm apart at the end) and the disagreement with the larger IoU difference (seed 2104129476, a tucked start: native folds at IoU 0.734, Simulo fails at 0.699). In the second, the sides hold different vertices from the hem fold on. (7 Dec 2026, after PR #31's post-approval review: regenerated from the same run with the labels' IoU to three decimals; the first version printed Simulo's 0.699 as "fails, IoU 0.70".)*

#### Checks on the measurement

| Run | Actions not replayed exactly | Grasp tool final state differs from flex-run's / missing | Native re-score differs from its record |
| --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | 0 | 0 / 0 | 0 |
| `20261206-205100-B-gate-parity-friction` | 0 | 0 / 0 | 0 |

- flex-run executed exactly the native picks, yaws and places in 100 of 100 episodes; the grasp tool's final state is byte-identical to flex-run's in 100 of 100; re-scoring each native final state gives the native record in 100 of 100.
- **Arena.** Every Simulo episode reports a 256 MiB arena with a peak use of 56.4–71.6 MiB; no episode on either side has `mjWARN_CNSTRFULL` (or any other MuJoCo warning). The worst folded rest stretch over both runs is 1.247 native and 1.217 Simulo.
- **The native side is the training cloth's native episode.** On seeds 1000–1049 it reproduces the fold-rate study's friction run exactly: the same success and the identical IoU on 50 of 50.

| This run's native side | Paired run | Seeds in both | Same success | Same IoU, exactly | Largest IoU difference |
| --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | `20261204-194012-B-flex-fold-rate` | 50 | 50 | 50 | 0 |

#### Real-time factor and throughput (amendment 2)

| Run | Side | Processes | Episodes | Batch wall (s) | Episodes per hour | Stepping RTF, mean (min–max) | Aggregate sim-s per wall-s per process | Stepping wall per episode, mean (s) | Compile or build, mean (s) | Final states identical to the source run | Power (start → end) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | native | 10 | 50 | 882 | 204 | 0.072 (0.065–0.088) | 0.066 | 163.6 | 5.2 | — | AC Power; 99%; finishing charge → AC Power; 99%; finishing charge |
| `20261206-194202-B-flex-parity-friction` | Simulo | 10 | 50 | 1120 | 161 | 0.062 (0.056–0.069) | 0.052 | 189.9 | 26.2 | — | AC Power; 99%; finishing charge → AC Power; 99%; finishing charge |
| `20261206-205100-B-gate-parity-friction` | native | 10 | 50 | 908 | 198 | 0.071 (0.060–0.087) | 0.065 | 167.1 | 5.3 | — | AC Power; 99%; finishing charge → AC Power; 99%; finishing charge |
| `20261206-205100-B-gate-parity-friction` | Simulo | 10 | 50 | 1172 | 154 | 0.060 (0.050–0.070) | 0.050 | 198.3 | 26.9 | — | AC Power; 99%; finishing charge → AC Power; 99%; finishing charge |
| `20261206-222545-B-parity-bench-simulo-friction` | Simulo | 1 | 5 | 621 | 29 | 0.106 (0.101–0.113) | 0.092 | — | 17.0 | 5 of 5 (`20261206-194202-B-flex-parity-friction`) | AC Power; 100%; charged → AC Power; 100%; charged |
| `20261206-225354-B-parity-bench-simulo-friction` | Simulo | 4 | 20 | 732 | 98 | 0.094 (0.084–0.102) | 0.079 | — | 18.7 | 20 of 20 (`20261206-194202-B-flex-parity-friction`) | AC Power; 100%; charged → AC Power; 100%; charged |
| `20261206-234456-B-parity-bench-native-friction` | native | 1 | 5 | 468 | 38 | 0.126 (0.118–0.133) | 0.122 | — | 2.8 | 5 of 5 (`20261206-194202-B-flex-parity-friction`) | AC Power; 100%; charged → AC Power; 100%; charged |
| `20261207-003819-B-parity-bench-native-friction` | native | 4 | 20 | 575 | 125 | 0.108 (0.098–0.119) | 0.101 | — | 3.4 | 20 of 20 (`20261206-194202-B-flex-parity-friction`) | AC Power; 100%; charged → AC Power; 100%; charged |

- **An S1-sized batch.** 50 episodes on 10 processes take 1,120 s (training seeds) and 1,172 s (the gate set) in flex-run, about 19 minutes, and 882 s and 908 s natively. The old cloth's took 630 s and 646 s in flex-run (section 4).
- **Real-time factor per process.** flex-run steps this cloth at 0.106× real time on 1 process, 0.094× on 4 and 0.060–0.062× on 10 (each episode's simulated over stepping time, compile excluded); native at 0.126×, 0.108× and 0.071–0.072×. On 1 process that is 0.58 and 0.57 of the old cloth's rates (0.184× and 0.220×), and WASM steps at 0.84× native's speed, as on the old cloth. Each flex-run episode still compiles its scene afresh, 17–27 s against native's 3–5 s build.
- **Episodes per hour.** flex-run 29 (1 process), 98 (4), 161 and 154 (10); native 38, 125, 204 and 198. The old cloth's: flex-run 45, 164, 286 and 279; native 65, 239, 432 and 405. So this cloth runs at about half to two-thirds of the old cloth's rate.
- **Determinism.** The 1- and 4-process benches re-ran the first 5 and 20 training seeds of `20261206-194202-B-flex-parity-friction`. Every final state is byte-identical to that run's, on both sides (25 of 25 each).
- **The data budget (amendment 1)** needs Phase D's planned episodes and is not measured. As arithmetic only: at the 10-process rates measured here, 48 hours hold about 7,400–7,700 flex-run or 9,500–9,800 native scripted-fold episodes of this cloth on nominal material.
- **Power and clocks.** Mains power throughout (99%, finishing charge, over the two 10-process runs; 100%, charged, over the benches). No system sleep fell inside any timed batch (`pmset -g log`, recorded in each line).

#### flex-run's memory with the 256 MB arena

| Run | Side | Processes | flex-run worker peak RSS, MiB: min / median / max (n) | Parent peak (MiB) | Tree peak total (MiB) | System sleep inside the timed batch |
| --- | --- | --- | --- | --- | --- | --- |
| `20261206-194202-B-flex-parity-friction` | native | 10 | — | — | — | none |
| `20261206-194202-B-flex-parity-friction` | Simulo | 10 | 385 / 399 / 425 (10) | 69 | 4046 | none |
| `20261206-205100-B-gate-parity-friction` | native | 10 | — | — | — | none |
| `20261206-205100-B-gate-parity-friction` | Simulo | 10 | 389 / 401 / 448 (10) | 68 | 4038 | none |
| `20261206-222545-B-parity-bench-simulo-friction` | Simulo | 1 | 423 / 423 / 423 (1) | 68 | 491 | none |
| `20261206-225354-B-parity-bench-simulo-friction` | Simulo | 4 | 424 / 436 / 451 (4) | 68 | 1795 | none |
| `20261206-234456-B-parity-bench-native-friction` | native | 1 | — | — | — | none |
| `20261207-003819-B-parity-bench-native-friction` | native | 4 | — | — | — | none |

- flex-run's worker processes peak at 423 MiB RSS on 1 process, 424–451 MiB on 4 and 385–448 MiB on 10 (median 399–401), each worker running about 5 episodes in turn; the parent at 68–69 MiB; the whole tree at 491, 1,795 and 4,038–4,046 MiB (about 3.9 GiB on 10 processes). `ps` each second over the batch.
- Robot-sim's FLEX-RUN.md at `7ef1a21` records 352–366 MB per process for 10 processes of this cloth on seeds 1000–1009, and 335–345 MB for decision 038's cloth (64 MB arena, 3 processes). The workers here peak higher; why is UNVERIFIED. The 256 MiB arena is not resident in full (FLEX-RUN.md: its untouched pages stay non-resident), and its peak use here is 56–72 MiB.
- No job was stopped by the memory guard.

#### Layering, mentioned only

Not part of parity, and not acted on here. The final state's fraction of vertices inside another layer averages 1.11% natively and 1.31% in Simulo on the gate set (1.10% and 1.10% on the training seeds; final settle, not after each fold). Robot-sim PR #63's reviewer measured its native example episode (the nominal garment, flat) at 1.58% after the left side fold, 1.12% after the right side fold and 3.52% after the hem fold: one nominal episode, not a gate reading. Gate B's layering bar (Connor's 5 Dec ruling: under 1% after each side fold, a 2% mean after the hem fold, on the mean over the fold episodes) is read by the Gate B re-run on its 1,000 randomized fold episodes, not here.

### 8.3 Not verified, limits

- **Material.** Nominal, as in decision 040: Gate B's per-seed draw cannot pass through flex_scene.py at `7ef1a21` (section 8.1). A randomized-material parity run needs a robot-sim change and an evaluation-only path for the draw on frozen seeds.
- **Episode kinds and arms.** The scripted three-step fold with floating grippers, no grasp noise; no pick-and-place, drops or full arms (section 6).
- **Chrome.** flex-run is the worker's code under Node; the browser was not run.
- **The pass rests on outcomes, not states.** The two sides' trajectories split as they did on the old cloth; agreement is high because the folds land away from the IoU bar. An expert or policy whose folds land near the bar would agree less (the old cloth's 40 of 50 shows how much less).
- **One gate run per cloth.** `gateB_parity` is now spent for both cloths.

### 8.4 Reproduce

```sh
# a clean checkout at the run's tag; robot-sim at robot_sim.lock.json's commit (7ef1a21), pnpm install --frozen-lockfile done
export ROBOT_SIM_DIR=/path/to/robot-sim
.agent/bin/heavylock python -m training.eval.flex_parity run --stage training --candidate emp256_m0.5_2k_mu_mem256 --processes 10
.agent/bin/heavylock python -m training.eval.flex_parity bench --source 20261206-194202-B-flex-parity-friction --side simulo --processes 4 --episodes 20
python figures/flex_parity.py --run 20261206-205100-B-gate-parity-friction --training 20261206-194202-B-flex-parity-friction --pair 20261204-194012-B-flex-fold-rate --bench 20261206-222545-B-parity-bench-simulo-friction,20261206-225354-B-parity-bench-simulo-friction,20261206-234456-B-parity-bench-native-friction,20261207-003819-B-parity-bench-native-friction --out docs/studies/flex-parity/parity-friction.png
python figures/flex_parity.py --states 20261206-205100-B-gate-parity-friction --out docs/studies/flex-parity/states-friction.png
```

The gate stage on this cloth (`--stage gate --candidate emp256_m0.5_2k_mu_mem256`) now refuses to run again, as it does on the old cloth.
