# XPBD feasibility: robot-sim's XPBD cloth as the training cloth, with floating grippers

> **Decided by Connor, 4 Dec 2026.** The bake-off was decided by Connor's decision of 4 Dec 2026, after this study stopped to ask. Flex `emp256_m0.5_2k` became the training cloth, with four amendments to Gate B, and XPBD work stopped ([decision 036](../decisions/036-connor-answers-gate-b.md); decision [030](../decisions/030-xpbd-cloth-backend.md): not adopted). On 5 Dec 2026 he moved the training cloth to `emp256_m0.5_2k_mu_mem256` (decision [037](../decisions/037-connor-answers-fold-rate.md)). The findings below and the stale-contact lead are kept for later in robot-sim issue [#61](https://github.com/Gaelium/robot-sim/issues/61). Every number below is as recorded at the stop, except where a dated correction says otherwise. The later edits are: this note; a dated note on the lock in section 2.1; a doubled backtick fixed in section 3.6 (5 Dec 2026); and, in PR #18's review on 6 Dec 2026, dated corrections of the contact-candidate counts (sections 3.2 and 3.3) and of the share of throughput episodes that exploded (the verdict, sections 3.4 and 3.5), a note on the throughput stage's new process cap (section 2.4) and the pin in section 6.

Spec 6, Phase B, bake-off candidate 2 (XPBD in WGSL, robot-sim `src/clothXpbd`), in floating-gripper mode, driven from Python through robot-sim's episode server `xpbd-serve`. Decision [030](../decisions/030-xpbd-cloth-backend.md) records the choices; this report gives the method and the numbers. It is a feasibility study on the flex grid's 50 starts, **not** Gate B (decision 029 in PR #17 sets Gate B's protocol on seeds 20000–21999, which this study does not touch).

**Verdict (feasibility, not Gate B).** At robot-sim `f84c02d` the XPBD cloth fails two of Gate B's pre-checks, stability and layering, in every one of the 14 training configurations tried, on the 50 starts flex was measured on (seeds 1000–1049, tucks on, no grasp noise). `xpbd_precheck_pass`: **false**.

- **Stability.** No configuration keeps every episode stable (edge stretch below 2× and positions finite and bounded throughout). Most stable: 20/50 without jaw colliders (16 of those 20 dragged partly off the table), 10/50 at the hang prior's stiff end, 9/50 and 5/50 for the recommended configuration with and without the server's largest contact capacity. At decision 026's nominal stretch with the solver's other defaults: 0/50. Both of decision 026's hang range ends are unstable (10/50 and 0/50), which decision 026 makes a stop-and-ask. Flex: 50/50.
- **Layering.** No episode of any configuration is under 1% inside another layer after any fold. The recommended configuration (`s40_cal_detect4`, section 4) averages 77.1% / 85.3% / 90.4% after the three folds (43, 37 and 5 episodes still stable to be measured), against flex's 4.00% / 8.96% / 22.80% (`elliptic_margin`) and 0.19% / 0.30% / 0.62% (`emp256_m0.5_2k`). The crossing starts before a gripper moves (35% after the 0.5 s start settle, flex 0.6% and 0.07%), and the cloth–cloth contact makes it: without that contact the front panel lands on the back with 2.6% of the vertices on a piercing edge, with it 35–73% at 40 substeps.
- **Folds.** No XPBD episode folds under spec 1's metric; flex folds 39/50 and 8/50 of the same starts.
- **Throughput** passes as measured: 632 floating-gripper episodes per hour on 1 process × 64 envs and 784 on 4 × 32 (Gate B: 500). These are upper bounds, since 89% of those episodes exploded and their envs dropped out of the later commands. *(Corrected 6 Dec 2026: 89% is the 1 × 64 run's 57 of 64; the 4 × 32 run lost 112 of 128, 87.5%, so 88.0% of the two runs' 192 episodes. Section 3.4.)*
- **Calibration.** The hang fixes the stretch compliance at 40 substeps (α = 0.0264 m/N for 2.9%; the prior's whole range is reachable only there). Bending is passed through unchanged: at nominal B and 40 substeps, fine cantilever strips bend 4× softer than B, and the garment's own spacing reads 1.74 cm bending length against 1.125 cm (+55%). None of the damping values tried (1, 5 and 20/s) makes the fold stable, and the hang with self-contact does not come to rest even at 10/s.

Spec 6's fallback applies ("if neither candidate passes, stop and ask with the measured numbers") together with decision 026's stop-and-ask on a range end. Section 4 lists what each way forward needs.

## 1. Question

Can the XPBD cloth at robot-sim `f84c02d` (the head of `feat/bimanual-fold`, with `xpbd-serve` protocol v1) run decision 028's scripted three-step fold of the youth XS shirt stably, with fewer than 1% of the vertices inside another layer after each fold, at Gate B's 500 floating-gripper Tier-1 episodes per hour, on the same starts as flex? And what do decision 026's fit tests (the cantilever bending length and the two-point hang) say about how the solver's parameters map to the priors?

## 2. Method

### 2.1 Backend and pin

- **robot-sim** `f84c02d412d6` (`robot_sim.lock.json` on this branch while the runs were made, moved from `4d71bb4`; it descends from PR #17's pin `6ff624c`. Since the rebase onto main on 5 Dec 2026 the lock pins `de51b86`, a descendant; the registry lines keep `f84c02d`), checked out detached in its own worktree, `pnpm install --frozen-lockfile` and `pnpm headless:build`. Every run's registry line records both commits (`tools.robot_sim.run_record_fields`), and every run here is from a clean bimanual-fold tree at that pin.
- **Server.** `node training/cloth-headless/dist/main.js xpbd-serve --executor gpu --max-envs N` (protocol `training/cloth-headless/XPBD-SERVE.md` at the pin): JSON lines on stdio, positions as base64 float32, one batch per process, all envs of a command in lockstep on the GPU (Apple Metal through Dawn). `training/cloth/xpbd_client.py` starts it, checks `hello` (protocol and version), sends one request at a time, reads replies with a hard line cap sized from the server's own caps (64 envs × 16,384 vertices), and raises on refusals, a dead server and timeouts (tests with a stand-in server, `tests/test_xpbd_client.py`).
- **Solver** (robot-sim `src/clothXpbd/DESIGN.md`): per step of 1/60 s, S substeps of h = 1/(60 S), each one XPBD iteration (Gauss-Seidel by colour) of edge-distance constraints (compliance α, m/N; 0 is inextensible) and bending constraints (`bendingRigidity` is the continuum B), Jacobi cloth–cloth contact (vertex–triangle and edge–edge with stored sides, thickness h_c, margin, friction), table and jaw colliders with positional Coulomb friction, velocity damping v ← v (1 − c h). Self-contact candidates are rebuilt every `detectEvery` substeps.

### 2.2 The same episode for both backends (`training/cloth/xpbd_episode.py`)

The XPBD driver runs decision 028's episode, not a copy of it:

- **Garment and start.** `scripted_fold.seeded_garment(seed)`: decision 027's randomized youth XS (about 1,460 vertices), wrinkled, tucked where the seed draws a tuck, placed at the seed's Tier-1 start (decision 020: ±2 cm, ±7.5°). The placed mesh is written as a garment-mesh v1 file whose start positions are already in the world frame.
- **Motion.** The fold plan, the pick and place points, the TCP rotations, the phase durations and the carry path come from `scripted_fold.plan_fold_motion` and `scripted_fold.path_point`, factored out of flex's `Episode.fold_step` and used by both backends. A characterization test pins flex's command trace from before the refactor (`tests/test_fold_motion.py`, a SHA-256 of every gripper command, grasp call and carry time of seed 1003's three folds). Each fold step becomes one `step` request per env: per gripper, keyframes on step boundaries (descend, close, carry sampled at up to 180 points of flex's minimum-jerk path, release, rise; at most 239 keyframes against the server's 256), then the settle (`step_timeline`, `tests/test_xpbd_episode.py`).
- **Grasp.** The server's attachment grasp with flex's jaw volume (the same box, `grasp.JawVolume`) and gathering on. Miss and slip are drawn on the client from the episode's stream by `grasp.draw_grasp` (factored out of flex's `AttachmentGrasp.close`, three uniforms per close in flex's order) and sent as `draws`, so both backends draw the same numbers for a seed. This study runs without grasp noise, like flex's grid.
- **Grippers.** Floating, decision 028's park poses, the stock AM-ARM200 jaw with its URDF collision boxes as kinematic colliders (`stock`), or the same jaw with no colliders (`nojaw`: the grasp still attaches).
- **Scoring.** The same functions as flex: `fold_metric.evaluate` (spec 1's footprint test, flex's table rectangle ±0.5 × ±0.4 m for the off-table check) and `layering.inside_other_layer` at τ = 0.8345 mm (decision 026's merged thickness) after the start settle and after each fold's settle. Rest stretch is the worst edge length over rest length after the start settle and after each fold's settle. **Stable** means every position finite and no edge at 2× its rest length or more (the server's `exploded`) and no vertex beyond 3 m (flex's bound); an episode stops at its first unstable step, and its later folds have no layering reading. Leaving the table is reported apart and is not instability (Connor's answer 4, 3 Dec).

### 2.3 Calibration (`training/cloth/xpbd_calibration.py`)

Decision 026: "XPBD compliances are calibrated with the same cantilever and hang tests." Both tests run through `xpbd-serve` (no table, the jaw without colliders, gather off so every caught vertex is pinned, velocity damping 10/s for the calibration only; damping does not move a static equilibrium). The positions are read five times over the last 2 s of an 8 s hold, and the readings are averaged.

- **Cantilever (ASTM D1388 option A).** A near-equilateral strip (rows alternating a half-cell, straight ends), clamped over its first cells, overhang l. Instead of bisecting l for a 41.5° chord, the measured chord at a known l is inverted through the inextensible heavy elastica (θ'' = −λ (1 − s) cos θ, λ = w l³ / B, shooting on θ'(0); at λ = 8 the chord is 41.49°, the D1388 relation, `tests/test_xpbd_calibration.py`), which gives the strip's effective B and its bending length c = (B / w)^(1/3). Strips at B's prior low end, nominal and high end, each at a fine spacing (c / 8: 8 cells per bending length, overhang 2c) and at the garment's mean edge (1.97 cm: 0.32, 0.57 and 0.98 cells per bending length, overhangs of 1, 1 and 2 cells).
- **Two-point hang.** The nominal youth XS mesh (×1.0, unperturbed), flat in the air, held at its two shoulder points (one shared front–back vertex each) at their flat distance. Hang elongation = (mean shoulder height − mean height of the hem-centre front and back vertices) / the flat length − 1, decision 026's "body length against the flat length". Run without self-contact (section 3.1 says why), over a stretch-compliance grid (0 to 0.1 m/N), then interpolated log-log to decision 026's 0.77%, 2.9% and 4.03% and checked at the interpolated values. One more hang at the fitted nominal with the server's default self-contact.
- **Solver settings:** 10, 20 and 40 substeps, detection twice per step (every 5, 10, 20 substeps).

### 2.4 Sweeps (`training/cloth/xpbd_sweep.py`)

Each candidate runs as one lockstep batch of 50 envs in one server process (one simulation process at a time, under `heavylock`) on the flex grid's starts: training seeds 1000–1049 (23 tucked), tucks on, no grasp noise, so the seeds pair with flex's grid episode by episode. Episodes per hour of a batch = 50 × 3,600 / the batch's wall time (reset, three folds, final settle; server start excluded). The throughput stage starts P processes of B envs together and divides all episodes by the wall time from the first start to the last exit. *(Added 6 Dec 2026, review of PR #18: the stage now refuses more than 5 workers before anything runs, `xpbd_sweep.MAX_PROCESSES`. Each worker starts its own `xpbd-serve`, so 5 workers are the memory rule's 10 processes. The runs here used 1 and 4.)*

Candidates (`training.cloth.xpbd_sweep.CANDIDATES`; detection twice per step unless named). The work item names substeps, compliances, collision thickness, friction and damping; each, and the jaw colliders and contact detection, is varied one at a time from the calibrated configuration `s40_cal`:

| Candidate | What it varies | Setting |
| --- | --- | --- |
| `default` | — | the server's defaults: 10 substeps, α = 0 (hangs 4.02%, the prior's high end), damping 1/s, h_c 1.5 mm, margin 3 mm, μ 0.456 / 0.404, stock jaws |
| `s20_cal` | substeps | 20 substeps, α = 0.01857 (hang 2.9%) |
| `s40_cal` | substeps, compliance | 40 substeps, α = 0.02637 (hang 2.9%): the calibrated configuration |
| `s40_cal_hang_low`, `s40_cal_hang_high` | compliance at decision 026's range ends | α = 0.004829 (0.77%) and 0.03879 (4.03%) |
| `s40_cal_detect4` | contact detection | every 4 substeps instead of 20 |
| `s40_cal_damp5` | damping | 5/s |
| `s40_cal_hc1mm` | collision thickness | h_c 1.0 mm (margin 3 mm) |
| `s40_cal_mu_low` | friction | the prior's low ends: table 0.237, cloth–cloth 0.269 |
| `s40_cal_nojaw` | jaw colliders | none (the grasp still attaches) |
| `s40_cal_noself` | (diagnostic, not a training candidate) | no cloth–cloth contact |
| `default_cap64`, `s40_cal_cap64`, `s40_cal_detect4_cap64` | contact capacity (supplementary grid) | 64 vertex–triangle and 64 edge–edge candidates (the server's maximum) instead of 16 |
| `s40_cal_damp20` | damping (supplementary grid) | 20/s |

## 3. Results

### 3.1 Calibration (`20261203-230032-B-xpbd-calibration`, 27 s on AC power)

**Stretch: the two-point hang.** Hang elongation of the nominal youth XS held at its shoulder points, without self-contact (mean of five readings over the last 2 s; the spread over the five is at most 0.008 percentage points):

| Stretch compliance α (m/N) | 0 | 0.001 | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 substeps | 4.02% | 4.11% | 4.20% | 4.46% | 4.89% | 5.74% | 8.18% | 11.99% |
| 20 substeps | 1.07% | 1.17% | 1.27% | 1.58% | 2.07% | 3.02% | 5.67% | 9.70% |
| 40 substeps | 0.21% | 0.32% | 0.47% | 0.79% | 1.30% | 2.29% | 5.00% | 9.07% |

Interpolated to decision 026's prior and checked at the interpolated value:

| Substeps | 0.77% (prior low end) | 2.9% (nominal) | 4.03% (high end) |
| --- | --- | --- | --- |
| 10 | out of reach (4.02% at α = 0) | out of reach | α = 0 (4.02%) |
| 20 | out of reach (1.07% at α = 0) | α = 0.01857 → 2.886% | α = 0.03042 → 3.970% |
| 40 | α = 0.004829 → 0.770% | α = 0.02637 → 2.894% | α = 0.03879 → 4.025% |

**Why the inextensible cloth stretches.** With one iteration per substep and the multiplier starting at 0 (DESIGN.md "Solver"), each substep corrects a constraint by Δλ = −C / (Σ w |∇C|² + α / h²). Under a steady load F = λ / h² that leaves C = −F (α + h² Σ w |∇C|²): the solver adds h² Σ w |∇C|² to every compliance. That term falls with the square of the substep count, and the measured elongation at α = 0 falls with it (4.02%, 1.07% and 0.21% at 10, 20 and 40 substeps: 3.8× and 5.0× per doubling, against 4× for the term alone). So a compliance means a different cloth at each substep count, and the hang prior's whole range is reachable only at 40 substeps. The derivation is from DESIGN.md's update rule; it was not checked against the WGSL.

**Bending: the cantilever.** `bendingRigidity` is passed as B. Effective bending length read through the heavy elastica (target c = (B / w)^(1/3) at 0.18 kg/m²):

| B | Target c | Fine strip (c / 8 spacing): chord at overhang 2c, 10 / 20 / 40 substeps | Effective c, 40 substeps | Garment spacing (1.97 cm): cells per c, overhang | Effective c, 10 / 20 / 40 substeps |
| --- | --- | --- | --- | --- | --- |
| 4.53e-7 N·m (low end) | 0.635 cm | 86.1° / 82.5° / 75.0° | beyond the inversion (> 72.4°) | 0.32, 1 cell (2.4 cm) | 1.20 / 1.36 / 1.49 cm |
| 2.51e-6 N·m (nominal) | 1.125 cm | 84.8° / 80.1° / 69.8° | 0.71 cm (B × 0.25) | 0.57, 1 cell (2.4 cm) | 1.38 / 1.55 / 1.74 cm (+23% / +38% / +55%) |
| 1.27e-5 N·m (high end) | 1.929 cm | 83.4° / 76.9° / 64.2° | 1.38 cm (B × 0.37) | 0.98, 2 cells (4.3 cm) | 2.06 / 2.28 / 2.54 cm (+7% / +18% / +32%) |

A correct B on a fine strip reads 41.5°. XPBD's fine strips hang far softer, softening more at fewer substeps: the same extra compliance h² Σ w |∇C|², which grows as the edges shrink (w with 1/area, |∇C|² with 1/edge²). At 10 and 20 substeps every fine strip is past the inversion's range (λ = 40, 72.4°). So on this solver a finer garment mesh would bend far softer than B unless the substep count rose with it. At the garment's spacing the strips read stiffer than B, more so at more substeps. There the overhang is 1–2 cells (0.3–1 cell per bending length), which decision 026 already found too coarse for a cantilever, so these readings mix the solver's bending with the discretization's. Gate B's real-fit bar (bending length within 20%) is the hardware phase's; at the garment's spacing the nominal B misses it by 23–55%.

**The hang with self-contact.** The same hang with the server's default cloth–cloth contact (h_c 1.5 mm, margin 3 mm, μ 0.404), at the fitted nominal α (α = 0 at 10 substeps), never settles. After 8 s at 10/s velocity damping its fastest vertex still moves at 0.17, 0.39 and 1.04 m/s at 10, 20 and 40 substeps, against 0.001–0.013 m/s without self-contact. At 40 substeps the body length swings by 10 percentage points over the last 2 s (reading −13.9%). In a trial run before the recorded one (not registered), h_c 3 mm with a 5 mm margin at 40 substeps ended at 2–26 m/s. The hanging front and back panels lie against each other, and the contact keeps feeding energy into them. That is why the stretch calibration runs without self-contact.

**Two-point hang profile at the nominal priors** (40 substeps, α = 0.02637, no self-contact; decision 026: "Phase B computes it at the nominal priors"): below the shoulder points, the high points of the shoulder sit 1.7–1.8 cm lower, the front collar 7.7 cm, the back collar 3.4 cm and the hem centre 53.6 cm (the flat length is 52.1 cm). 20 substeps at its own nominal α gives the same profile to within 0.1 cm. The real-fit bar (sag within 1.5 cm RMS) needs the hardware measurement.

### 3.2 Grid: 11 candidates on the flex grid's 50 starts (`20261203-234816-B-xpbd-grid`)

550 episodes, one GPU batch of 50 per candidate, 26 min on AC power. Two earlier attempts at this run stopped on driver bugs and were not recorded (section 3.8). Its first three candidates match the second attempt's to the last digit in every count and mean (the server is deterministic on one adapter), so their numbers are not sensitive to the restart.

| Candidate | Stable | Exploded in the start settle / fold 1 / 2 / 3 | Folds (spec 1) | Inside another layer after the start settle: all (untucked / tucked) | After folds 1 / 2 / 3: mean (episodes measured) | Worst rest stretch: start settle / after folds of stable episodes | Peak stretch, median | Episodes/h, 1 process, batch 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `default` | 0/50 | 0 / 16 / 14 / 20 | 0/50 | 7.2% (1.9% / 13.5%) | 39.6% (34) / 71.2% (20) / — (0) | 1.087 / — | 5.18 | 3,467 |
| `s20_cal` | 1/50 | 0 / 4 / 2 / 43 | 0/50 | 47.7% (31.4% / 66.9%) | 84.1% (46) / 91.8% (44) / 95.0% (1) | 1.086 / 1.421 | 7.73 | 2,302 |
| `s40_cal` | 0/50 | 0 / 33 / 14 / 3 | 0/50 | 72.8% (60.9% / 86.9%) | 94.7% (17) / 97.5% (3) / — (0) | 1.316 / — | 3.07 | 1,632 |
| `s40_cal_hang_low` | 10/50 | 0 / 6 / 23 / 11 | 0/50 | 59.7% (40.0% / 82.9%) | 91.7% (44) / 94.8% (21) / 97.1% (10) | 1.190 / 1.682 | 2.62 | 1,301 |
| `s40_cal_hang_high` | 0/50 | 4 / 34 / 12 / 0 | 0/50 | 81.3% of 46 (69.6% / 94.1%) | 96.6% (12) / — (0) / — (0) | 1.457 / — | 4.27 | 2,241 |
| `s40_cal_detect4` | 5/50 | 0 / 7 / 6 / 32 | 0/50 | 35.0% (10.3% / 63.9%) | 77.1% (43) / 85.3% (37) / 90.4% (5) | 1.214 / 1.905 | 2.88 | 732 |
| `s40_cal_damp5` | 1/50 | 0 / 22 / 12 / 15 | 0/50 | 70.7% (57.7% / 86.0%) | 92.9% (28) / 95.4% (16) / 97.5% (1) | 1.237 / 1.250 | 2.76 | 2,006 |
| `s40_cal_hc1mm` | 0/50 | 0 / 9 / 18 / 23 | 0/50 | 77.4% (66.1% / 90.6%) | 95.4% (41) / 97.6% (23) / — (0) | 1.304 / — | 2.78 | 1,924 |
| `s40_cal_mu_low` | 0/50 | 1 / 27 / 19 / 3 | 0/50 | 78.1% of 49 (69.9% / 87.3%) | 94.4% (22) / 97.5% (3) / — (0) | 1.544 / — | 3.18 | 1,493 |
| `s40_cal_nojaw` | 20/50 | 0 / 9 / 15 / 5 (1 in the final settle) | 0/50 | 72.8% (60.9% / 86.9%) | 94.9% (41) / 96.7% (26) / 97.6% (21) | 1.316 / 1.289 | 2.28 | 1,072 |
| `s40_cal_noself` (diagnostic) | 2/50 | 0 / 0 / 4 / 44 | 0/50 | 93.6% (93.5% / 93.7%) | 89.7% (50) / 90.4% (46) / 95.2% (2) | 1.032 / 1.482 | 6.87 | 8,457 |
| flex `elliptic_margin` (`20261202-182144-B-flex-grid`) | 50/50 | 0 / 0 / 0 / 0 | 39/50 | 0.6% (0.0% / 1.2%) | 4.00% / 8.96% / 22.80% (50 each) | 1.054 / 1.133 | 1.41 | 834 on 10 processes |
| flex `emp256_m0.5_2k` (`20261203-040747-B-flex-layer-grid`) | 50/50 | 0 / 0 / 0 / 0 | 8/50 | 0.07% (0.03% / 0.11%) | 0.19% / 0.30% / 0.62% (50 each) | 1.059 / 1.188 | 1.29 | 417 on 10 processes |

"Stable" is no NaN, no edge at 2× rest or more and no vertex beyond 3 m in the whole episode (two `s40_cal_hang_low` episodes and one `s40_cal_nojaw` episode passed 3 m). Layering after a fold is read only on episodes still stable after that fold's settle, so its means cover fewer episodes than the stability column does. No episode went non-finite. Every episode of every candidate with self-contact overflowed a candidate capacity at some step (16 vertex–triangle and 16 edge–edge candidates). Episodes per hour are one process with one batch of 50 from reset to the final settle. A fold step's command lasts until the slowest env in it has finished; an env that has exploded is left out of the later commands (`XpbdBatch.fold_steps`), so its remaining folds cost nothing, and a fold that no env reached is missing from the time (`s40_cal_hang_high` has no hem fold in it). The rates of candidates that lose envs early are therefore higher than the same cloth's would be if it did not explode. Real-time factor of the batch: 7.4 (`default`), 6.6 (`s20_cal`), 2.2 (`s40_cal`) simulated seconds per wall second for all 50 envs together.

Off the table without exploding (Connor's answer 4: reported apart, not instability): 16 of `s40_cal_nojaw`'s 20 stable episodes, 6 of `s40_cal_hang_low`'s, 2 of `s40_cal_detect4`'s; none elsewhere.

**Paired with flex on the same 50 starts.** No XPBD candidate folds any seed. `elliptic_margin` folds 39 (+0 / −39 against every XPBD candidate, exact two-sided sign test p = 3.6e-12) and `emp256_m0.5_2k` 8 (+0 / −8, p = 0.0078). Every flex episode is stable, and every XPBD candidate with self-contact loses 30 to 50 of its 50.

**Reading.**

- **Stability fails everywhere.** The best candidates keep 20/50 (`s40_cal_nojaw`, without jaw colliders; 16 of its 20 end partly off the table, and its footprint IoU is 0 at the median over its 50 episodes) and 10/50 (`s40_cal_hang_low`, the stiffest calibrated cloth). Decision 026's hang range ends are both unstable at 40 substeps: 10/50 at 0.77% and 0/50 at 4.03%, where 4 starts explode in the start settle alone. That is decision 026's stop-and-ask condition ("Phase B finding the ... XPBD cloth unstable at a range end"); the nominal is no better (0/50). No range is narrowed here.
- **The layers cross from the start, and the contact makes the crossing.** Before any gripper moves, the 0.5 s start settle leaves 7.2% of the vertices inside another layer at the server's defaults and 35–81% at 20 or 40 substeps (flex: 0.6% and 0.07%). Untucked starts are wrinkled, not stacked, and cross too (1.9% at the defaults, 10–70% at more substeps); tucked starts cross more. The layering function separates a vertex within one fabric thickness of another layer (shell) from a vertex on an edge that passes through a triangle (pierce). Without cloth–cloth contact (`s40_cal_noself`) the front panel falls onto the back: 93.1% shell and 2.6% pierce (46 piercing edges on average). With the contact the layers are held apart and pass through each other instead: 0.4% shell and 7.1% pierce (108 edges) at the defaults, 0.3% and 47.7% (830) at 20 substeps, 3.4% and 72.8% (1,575) at 40, 0.1% and 34.9% (596) at 40 with detection every 4 substeps. So the crossing grows with the substep count at the same detection interval in time, and falls with a shorter one at 2.2× the cost. Every episode with self-contact overflowed the 16 contact candidates per vertex and per edge (up to 51 and 92 wanted), but the server's largest capacity, 64, changes none of this (section 3.3). *(Correction, 6 Dec 2026, review of PR #18: "up to 51 and 92 wanted" is not what the raw episode log says, and where it came from is not recorded. The per-episode maxima of `capacity.max_vt_candidates` and `max_ee_candidates` in `../bimanual-fold-raw/runs/20261203-234816-B-xpbd-grid/episodes.jsonl` reach 752 vertex–triangle and 1,236 edge–edge candidates (`s40_cal_hang_high`), and 154 / 252 for `s40_cal_detect4`. Even the stable episodes reach 72 / 131 (`s40_cal_nojaw`). The median of the per-episode maxima over the 500 episodes with self-contact is 54 / 101. The overflow is larger than written. [7 Dec 2026, after the same review: 752 / 1,236 and 154 / 252 each come from an episode that exploded; every one of `s40_cal_hang_high`'s 50 episodes exploded. Each maximum is taken over every server reply up to and including the one that reported the explosion (`training/cloth/xpbd_episode.py`, `_absorb`), so these maxima include blow-up episodes and may count the blow-up itself. The median 54 / 101 is over the same 500 episodes, 463 of which exploded, so it is mostly over blow-up episodes too. Only the 37 stable episodes' maxima are free of them: at most 72 / 131 (`s40_cal_nojaw`), median 48 / 76, all well above the capacity of 16 (re-read from the raw log, 7 Dec 2026).] That capacity is not the cause rests on section 3.3's measurement at 64, which stands.)*
- **Self-contact is behind the early explosions; without it the hem fold explodes.** Without cloth–cloth contact no episode explodes in the first fold (0 of 50, against 33 for `s40_cal`), 4 explode in the second and 44 in the hem fold. Three frame-logged scratch probes (not registry runs: seeds 1000–1002 at `s40_cal_noself`, positions every step, each identical to its grid episode through the second fold; script and log in `../bimanual-fold-raw/scratch/20261204-xpbd-hem-probes/`) show where. The side folds leave the shirt crumpled (91–93% of the vertices inside another layer after the second fold), so the hem-corner vertices the plan picks are far from where a flat fold puts them: the two grippers start 6.5, 10.3 and 6.0 cm apart, where the same vertices lie 18.6, 22.7 and 18.0 cm apart on the rest shirt and the places are 20.4, 20.8 and 19.8 cm apart; each grasp catches 6–35 vertices through 4–8 layers. Seed 1000 passes 2× during the close itself; seeds 1001 and 1002 during the carry, as the two grippers' paths bring them within 3.2 and 2.6 cm of each other (seed 1001 from 10.3 cm). robot-sim's own probe found carrying by attachment necessary for its explosions (XPBD-SERVE.md "Known issue"); these probes add that the hem grasps here hold many layers of a crumpled stack and explode as they close or converge. Neither isolates a single cause.
- **The jaw colliders cost stability**: 20/50 stable without them against 0/50 with them, at the price of grasps that drag the shirt off the table.
- **Damping, collision thickness and friction do not rescue it.** 5/s damping: 1/50; a 1 mm collision thickness: 0/50; the friction low ends: 0/50 and one start-settle explosion.
- **Throughput is not the obstacle, with a caveat.** One process with one GPU batch of 50 runs 732 (`s40_cal_detect4`) to 3,467 (`default`) episodes per hour, against Gate B's 500, and the whole-machine runs of section 3.4 agree. These rates include the savings of envs dropped once they exploded (above), so they are upper bounds for the same cloth folding without exploding. The candidates where most envs reach the hem fold, `s20_cal` (44 of 50 measured after fold 2) and the contact-free diagnostic (46), run 2,302 and 8,457.

### 3.3 Supplementary grid: contact capacity and heavier damping (`20261204-004507-B-xpbd-grid`)

Added after the grid. Every episode with self-contact there overflowed the server's 16 contact candidates per vertex and per edge, so missed contacts were a candidate cause of the crossings; and decision 026 asks for the damping range stability needs, which 1/s and 5/s did not reach. Same 50 starts, 200 episodes, 11 min on AC power.

| Candidate | Changes | Stable | Exploded in the start settle / fold 1 / 2 / 3 | Folds | Inside another layer after the start settle (untucked / tucked) | After folds 1 / 2 / 3: mean (episodes measured) | Worst rest stretch: start / after folds of stable episodes | Peak stretch, median | Episodes/h, 1 process, batch 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `default_cap64` | `default`, capacities 64 | 0/50 | 0 / 12 / 14 / 24 | 0/50 | 6.8% (1.9% / 12.5%) | 38.5% (38) / 68.7% (24) / — (0) | 1.087 / — | 6.49 | 3,178 |
| `s40_cal_cap64` | `s40_cal`, capacities 64 | 0/50 | 0 / 27 / 20 / 3 | 0/50 | 72.5% (59.7% / 87.4%) | 93.5% (23) / 95.1% (3) / — (0) | 1.370 / — | 3.14 | 1,430 |
| `s40_cal_detect4_cap64` | `s40_cal_detect4`, capacities 64 | 9/50 | 0 / 2 / 7 / 32 | 0/50 | 34.5% (10.3% / 62.9%) | 75.9% (48) / 85.2% (41) / 89.5% (9) | 1.084 / 1.761 | 3.47 | 692 |
| `s40_cal_damp20` | `s40_cal`, damping 20/s | 4/50 | 0 / 3 / 15 / 28 | 0/50 | 66.2% (51.8% / 83.2%) | 90.9% (47) / 94.3% (32) / 95.4% (4) | 1.218 / 1.635 | 3.46 | 2,079 |

- **Capacity is not the cause.** At 64 (the server's maximum) every candidate's crossings stay where they were at 16: 6.8% against 7.2% after the start settle at the defaults, 72.5% against 72.8% at `s40_cal`, 34.5% against 35.0% with detection every 4 substeps; after the first fold within 1.2 points, after the second within 2.5 (on the 3–41 episodes still stable there). 47–50 of each candidate's episodes still overflow (edge–edge candidates up to 92 wanted; a reach limit counts too). *(Correction, 6 Dec 2026, review of PR #18: "up to 92 wanted" is not what the raw log says. In `20261204-004507-B-xpbd-grid`'s episode log the per-episode maxima reach 574 vertex–triangle and 930 edge–edge candidates (`s40_cal_cap64`), and 201 / 333 for `s40_cal_detect4_cap64`; the median of the per-episode maxima over the 200 episodes is 50 / 96. The crossings and stability above are unchanged.)* *(7 Dec 2026: 574 / 930 and 201 / 333 each come from an episode that exploded; all 50 of `s40_cal_cap64`'s episodes exploded. As in section 3.2, the maxima include blow-up episodes and may count the blow-up itself. So does the median 50 / 96, over 200 episodes of which 187 exploded. Only the 13 stable episodes' maxima are free of them: at most 61 vertex–triangle and 121 edge–edge candidates, median 46 / 75 (re-read from the raw log, 7 Dec 2026). Of the 13, 9 are `s40_cal_detect4_cap64`'s, at capacity 64 (at most 61 / 121), and 4 are `s40_cal_damp20`'s, which runs at the server's default capacity of 16 (at most 55 / 115).)* Stability moves by chance-sized amounts: `s40_cal_detect4_cap64` keeps 9 against `s40_cal_detect4`'s 5, a different set of seeds (+8 / −4, exact sign test p = 0.39).
- **Damping.** 20/s keeps 4/50 (5/s: 1/50; 1/s: 0/50) and leaves 90.9% inside another layer after the first fold. No damping tried, 1 to 20/s, gives a stable fold, so this study cannot give decision 026 the range stability needs: damping is not the lever here.
- Off the table without exploding: 3 of `s40_cal_detect4_cap64`'s episodes.

### 3.4 Throughput on the whole machine

The throughput stage starts P server processes of B envs together on seeds from 1000 upward (training seeds, the grid's 50 and the next 78) and divides all episodes by the wall time from the first start to the last exit, setup included (garment generation, server start, open). Connor's answer 1 allows more than 10 processes for this measurement; robot-sim's own benchmark found one process doing at least as well as several at the same number of envs (XPBD-SERVE.md "Measured performance": 64 envs, 3,810 episodes per hour on 1 × 64 against 3,502 on 4 × 16 and 2,762 on 8 × 8), as expected if the GPU is the limit, so these runs use 1 and 4 processes. AC power, one heavy job at a time.

| Run | Candidate | Processes × batch | Episodes | Wall | Episodes per hour | Exploded |
| --- | --- | --- | --- | --- | --- | --- |
| `20261204-002604-B-xpbd-throughput` | `s40_cal_detect4` | 1 × 64 | 64 (seeds 1000–1063) | 364.8 s (44.5 s setup) | **632** | 57 / 64 |
| `20261204-003209-B-xpbd-throughput` | `s40_cal_detect4` | 4 × 32 | 128 (1000–1127) | 587.5 s (28–29 s setup each) | **784** | 112 / 128 |
| `20261204-004158-B-xpbd-throughput` | `s40_cal` | 1 × 64 | 64 (1000–1063) | 176.5 s (43.1 s setup) | **1,305** | 64 / 64 |

Both readings pass Gate B's 500 per hour, with the caveat of section 3.2: an exploded env drops out of the later commands, and 89% (`s40_cal_detect4`) and 100% (`s40_cal`) of these episodes exploded, so a cloth that folded without exploding would cost more per episode. How much more was not measured; the grid's one-batch rates of candidates whose envs mostly reach the hem fold are the nearest evidence (section 3.2). Four processes beat one here (784 against 632), unlike robot-sim's benchmark at the defaults; the per-process wall times (554–587 s for 32 envs against 365 s for 64 in one process) show the GPU shared, not idle.

*Correction (6 Dec 2026, review of PR #18): "89% (`s40_cal_detect4`)" holds only for the 1 × 64 run, 57 of 64 (89.1%). The 4 × 32 run lost 112 of 128 (87.5%), so `s40_cal_detect4`'s two runs pool to 169 of 192 (88.0%), and the three runs range from 87.5% to 100%. The table's counts are as logged in each run's `summary.json`; the verdict's and section 3.5's "89%" read the same way.*

### 3.5 Gate B pre-checks (not Gate B)

Read as decision 029 (PR #17) reads Gate B under Connor's answers of 3 Dec: the layering bar on the mean over episodes (answer 2), off-table apart from stability (answer 4), throughput on more than 10 processes allowed (answer 1).

| Gate B check | Bar | This study (`s40_cal_detect4`, 50 grid seeds; every other configuration in brackets) | Reading |
| --- | --- | --- | --- |
| Stability | 2,000 randomized episodes with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest | 45 of 50 exploded (edge stretch ≥ 2×): 7, 6 and 32 in folds 1, 2 and 3; none non-finite. Worst rest stretch 1.214× after the start settle, 1.905× after the folds of the 5 stable episodes. 57 of 64 exploded in the throughput run. [Best: 20/50 without jaw colliders, 10/50 at the hang's stiff end, 9/50 at capacity 64; 0/50 at nominal stretch with the solver's other defaults, and at the server's defaults] | **fails** |
| Layering | < 1% of vertices inside another layer after each fold (mean over episodes); a depth render shows the layer count | 77.1% / 85.3% / 90.4% after folds 1 / 2 / 3 (mean over the 43, 37 and 5 episodes stable there); no episode under 1% after any fold [none in any configuration; lowest means 38.5% / 68.7% at the server's defaults with capacity 64]; no depth render | **fails** |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores | 632 per hour on 1 process × 64 envs, 784 on 4 × 32 (section 3.4), with 89% of the episodes exploded and dropped from later commands (*corrected 6 Dec 2026: 57 of 64 and 112 of 128, 88.0% together; section 3.4*) | passes as measured; an upper bound |
| Browser | ≥ 0.5× real time in Chrome | not measured | — |
| Parity | Simulo and headless agree on ≥ 90% of 50 episodes | not measured | — |
| Real fit | hang sag within 1.5 cm RMS, bending length within 20% | hardware phase. At the nominal priors the garment-spacing cantilever reads c = 1.74 cm against B's 1.125 cm (+55%, 40 substeps); the hang profile is in section 3.1 | — |

`xpbd_precheck_pass` = layering under 1% after each fold **and** every episode stable = **false**.

### 3.6 Side by side with flex on the same seeds

The same 50 starts (seeds 1000–1049, 23 tucked), the same fold plan, grasp volume, metric and layering function; flex's numbers are from its recorded grid runs, re-read from their episode files.

| | flex `elliptic_margin` | flex `emp256_m0.5_2k` | XPBD `s40_cal_detect4` |
| --- | --- | --- | --- |
| Run | `20261202-182144-B-flex-grid` | `20261203-040747-B-flex-layer-grid` | `20261203-234816-B-xpbd-grid` |
| Stable | 50/50 | 50/50 | 5/50 (45 exploded: 7 / 6 / 32 in folds 1 / 2 / 3) |
| Folds (spec 1) | 39/50 | 8/50 | 0/50 |
| Inside another layer after the start settle | 0.6% | 0.07% | 35.0% |
| After folds 1 / 2 / 3 (mean, episodes measured) | 4.00% / 8.96% / 22.80% (50 each) | 0.19% / 0.30% / 0.62% (50 each) | 77.1% (43) / 85.3% (37) / 90.4% (5) |
| Episodes under 1% after folds 1 / 2 / 3 | 3 / 0 / 0 | 47 / 47 / 40 | 0 / 0 / 0 |
| Worst rest stretch: start settle / after folds | 1.054 / 1.133 | 1.059 / 1.188 | 1.214 / 1.905 (the 5 stable episodes) |
| Peak edge stretch, median over episodes | 1.41 | 1.29 | 2.88 |
| Episodes per hour | 834 on 10 processes | 417–420 on 10 processes | 732 for one batch of 50; 632 on 1 × 64 and 784 on 4 × 32 (section 3.4) |

Paired, seed by seed: no seed folds on XPBD; `elliptic_margin` folds 39 of them (+0 / −39, exact two-sided sign test p = 3.6e-12) and `emp256_m0.5_2k` 8 (+0 / −8, p = 0.0078). Every flex episode is stable; XPBD loses 45 of the same seeds. On every seed where XPBD can be measured, it has more vertices inside another layer than both flex configurations after every fold (43, 37 and 5 seeds after folds 1, 2 and 3); the most flex reaches on those seeds is 8.5% / 18.1% / 38.5% (`elliptic_margin`) and 1.2% / 1.1% / 1.1% (`emp256_m0.5_2k`), the least XPBD reaches is 67.7% / 79.7% / 87.8%.

### 3.7 Renders (`20261204-002317-B-xpbd-render`)

`training/cloth/xpbd_render.py` re-runs one seed with positions logged every 2 XPBD steps (30 frames per second of simulated time) and draws them with MuJoCo's renderer in the flex scene of the same placed garment (nothing in it is stepped). Seed 1023 at `s40_cal_detect4`: one of its five stable grid episodes, untucked, which flex `elliptic_margin` folds (IoU 0.78). The logged episode is the grid's to the last digit (the steps reached, no explosion, 74.6% / 84.1% / 88.7% inside another layer after the folds; the comparison is in the run's registry line).

- `media/clips/xpbd-first-fold-rigtop.mp4` and `-final.png`: XPBD's first simulated fold in the rig's top camera (`models/rig/camera.json`: the left optical centre, straight down, collar up, the prior intrinsics' 45.2° vertical field of view, 1104 × 621 raw, 640 × 360 curated), from the start settle to the end of the first fold's settle;
- `media/clips/xpbd-first-fold-persp.mp4` and `-final.png`: the same in the flex renders' 3/4 view;
- `media/clips/flex-vs-xpbd-hem-persp.mp4` and `-final.png`: the hem fold side by side, flex `elliptic_margin` on the left and XPBD on the right, aligned at the hem fold's start, in real time; the shorter clip holds its last frame. For the video beat "the cloth solver that could not train and the bake-off that replaced it". XPBD's hem carry is shorter (1.4 s against flex's 2.9 s): the carry time follows the pick-to-place distance on each backend's own folded cloth.

Raw frames and full-size MP4s are in `../bimanual-fold-raw/runs/20261204-002317-B-xpbd-render/`, with manifest rows for all of them.

### 3.8 Failures kept

None of these wrote a registry line; each fix has a test that failed first.

- **Grid, first attempt (`20261203-232618`).** The step request for 50 envs (3.4 MB) was over `xpbd-serve`'s default 1 MiB line cap; the server's refusal carries no request id, and the client misread it as a reply out of order. Fix: the client asks for a cap sized from the batch (`request_cap`), refuses an oversized line itself and reports an id-less refusal by its code (`d4cc3f3`).
- **Grid, second attempt (`20261203-233523`).** Stopped in the summary of `s40_cal_hang_high`, where 4 envs exploded in the start settle and had no start-settle layering reading (`91806ba`). Its first three candidates match the recorded run exactly.
- **First render and throughput attempt (`20261204-001519`, `-001520`, `-001521`).** The throughput stage's per-process log directories did not exist. The render's titles had a misplaced outline (OpenCV 5.1 advances a thicker stroke further per glyph; the helper is shared with flex's renders, `training/cloth/render.py`, where the dark top of the 3/4 view hides it). And its seed 1043 at `s40_cal` left the grid's episode in the second fold: the frame log splits a fold step into 2-step commands, a command holds a gripper that has no keyframe in it, and a long carry has one keyframe per 3 steps, so the grippers stood still through some chunks and caught up after. Chunks now carry a keyframe at their end on the line between their neighbours (`d2b816d`), and the render compares its episode with the recorded one. A batch of 1 without the frame log reproduces the grid's seed 1043 exactly, as robot-sim's tests say (an env's results do not depend on its batch).

## 4. Recommendation and the stop

**For the record: `s40_cal_detect4`** (`training.cloth.xpbd_sweep.candidate("s40_cal_detect4")`): 40 substeps of 1/2,400 s, cloth–cloth contact detected every 4 substeps, stretch compliance 0.02637 m/N (the hang's 2.9% at 40 substeps), bending rigidity passed as decision 026's B (2.51e-6 N·m), damping 1/s, the server's contact defaults (h_c 1.5 mm, margin 3 mm, μ 0.404 cloth–cloth and 0.456 on the table, 16 candidates), the stock jaws. It is the calibrated configuration with the one change that measurably helps: detection every 4 substeps halves the crossing after the start settle (35% against 73%) and lowers it after every fold. Capacity 64 on top keeps 9 episodes stable against 5, a change of chance size (section 3.3), so the record keeps the default; its throughput is the one measured on the whole machine, and its seed 1023 is the render. **It fails the pre-checks** (section 3.5), and so does every other configuration.

**What it would take**, from what these runs separate and what they do not:

1. **The cloth–cloth contact (robot-sim `src/clothXpbd`).** It is what makes the layers cross (section 3.2: 2.6% of vertices on a piercing edge without it, 35–73% with it at 40 substeps), it gets worse with more substeps at the same detection interval, and the hanging shirt does not come to rest with it (section 3.1). Capacity, thickness, friction and damping do not change that. The layering bar needs a contact that does not push layers through each other, at the 20–40 substeps the hang calibration needs.
2. **The hem fold on a crumpled stack.** Without cloth–cloth contact 44 of 50 episodes explode in the hem fold. In three probes the hem grasps catch 4–8 layers each of a shirt the side folds left crumpled, and the explosion comes during the close or as the two grippers converge late in the carry (section 3.2). A contact that keeps the side folds flat (item 1) changes the state this fold starts from; a grasp attachment that cannot tear a many-layered stack would be the robot-sim side. The probes do not isolate it.
3. **Calibration needs 40 substeps**, because the solver's one iteration per substep adds h² Σ w |∇C|² to every compliance (section 3.1), which costs throughput against the 500 bar once episodes stop exploding.

Spec 6: "if neither candidate passes, stop and ask with the measured numbers. Do not lower a bar." Decision 026: XPBD unstable at a range end is a stop-and-ask, not a narrowing. Both apply; nothing here narrows a range or lowers a bar. The ways forward are Connor's: robot-sim work on items 1 and 2, then this study again; or flex's `emp256_m0.5_2k`, which passes stability and layering and misses throughput (decision 029), with whatever he decides about that bar; or another candidate. Decision [030](../decisions/030-xpbd-cloth-backend.md) records the choices made here.

## 5. Not verified

- **Not Gate B.** 2,000 episodes, drop and pick-and-place starts, grasp noise, per-episode material randomization, full arms, the browser, parity and the depth render were not run. PR #17's Gate B seeds (20000–21999) were not touched.
- **Grasp noise.** Every episode ran without misses or slips; the client's draws are tested to match flex's (`tests/test_xpbd_episode.py`), not run.
- **The mechanisms in section 4** are readings of these runs, three scratch probes and robot-sim's own probes. The hem-fold explosions were located in three scratch probes, not isolated; why the contact makes crossings worse at more substeps was not examined in robot-sim's code; the derivation of the extra compliance was not checked against the WGSL.
- **Throughput of a cloth that does not explode.** The measured rates include the savings of exploded envs; how much a stable fold costs is UNVERIFIED. Whether the GPU still computes an env that is not listed in a lockstep command was not checked.
- **Bending.** B is passed through unchanged; the garment's own spacing reads 23–55% longer bending lengths at nominal B and fine strips far shorter ones (section 3.1). A B rescaled to match either was not run.
- **Damping and friction ranges** were run at single values (damping 1, 5 and 20/s; friction at the nominal and the low ends). The calibration's 10/s damping was not tried in the fold.
- **Determinism.** One batch of 50 reproduced the earlier attempt's numbers exactly, a batch of 1 reproduced a seed of the batch of 50 exactly, and the frame-logged render reproduced its seed exactly. Across machines, GPUs or Dawn versions it was not checked.
- **Speed** was measured with other agents' light work possibly sharing the machine; heavy jobs held the machine-wide lock.

## 6. Reproduce

```sh
# each run from its run/<run_id> tag, with robot-sim at the registry line's robot_sim_commit (f84c02d), built:
# pnpm install --frozen-lockfile && pnpm headless:build; ROBOT_SIM_DIR points at it
python -m pytest -q tests/test_xpbd_client.py tests/test_xpbd_episode.py tests/test_xpbd_calibration.py tests/test_xpbd_sweep.py \
    tests/test_xpbd_render.py tests/test_fold_motion.py
# one heavy job at a time, under the memory guard
python -m training.cloth.xpbd_calibration                                   # 20261203-230032-B-xpbd-calibration
python -m training.cloth.xpbd_sweep grid --configs default,s20_cal,s40_cal,s40_cal_hang_low,s40_cal_hang_high,s40_cal_detect4,\
s40_cal_damp5,s40_cal_hc1mm,s40_cal_mu_low,s40_cal_nojaw,s40_cal_noself      # 20261203-234816-B-xpbd-grid
python -m training.cloth.xpbd_sweep grid --configs default_cap64,s40_cal_cap64,s40_cal_detect4_cap64,s40_cal_damp20   # 20261204-004507
python -m training.cloth.xpbd_sweep throughput --configs s40_cal_detect4 --processes 1 --batch 64 --seeds 1000,64
python -m training.cloth.xpbd_sweep throughput --configs s40_cal_detect4 --processes 4 --batch 32 --seeds 1000,128
python -m training.cloth.xpbd_sweep throughput --configs s40_cal --processes 1 --batch 64 --seeds 1000,64
MUJOCO_GL=cgl python -m training.cloth.xpbd_render --seed 1023 --config s40_cal_detect4 --flex-config elliptic_margin \
    --source-run 20261203-234816-B-xpbd-grid                                 # 20261204-002317-B-xpbd-render
```

The grid takes about 26 minutes, the supplementary grid 11, each throughput run 3–10 and the render 1. Each run's code commit is its `run/<run_id>` tag.
