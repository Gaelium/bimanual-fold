# Flex feasibility: MuJoCo 3.7.0 flex as the training cloth, with floating grippers

Spec 6, Phase B, bake-off candidate 1 (MuJoCo flex), in floating-gripper mode. Decision [028](../decisions/028-flex-scene-configuration.md) records the choices; this report gives the method and the numbers. It is a feasibility study on a few hundred episodes, **not** Gate B (2,000 episodes, browser, parity and full arms are not part of it).

**Verdict (feasibility, not Gate B).** MuJoCo 3.7.0 flex runs the garment stably and fast enough, and a scripted two-gripper fold reaches spec 1's footprint test, but the cloth's layers pass through each other. In the recommended configuration (`elliptic_margin`, section 4): no NaN, explosion or MuJoCo warning in 162 episodes; worst edge stretch at rest 1.054×; **1,006 floating-gripper Tier-1 episodes per hour measured on 14 processes** (Gate B's bar: 500); the scripted fold succeeds on 39 of 50 starts without grasp noise (78%, 95% Wilson 65–87%; 26/27 untucked, 13/23 tucked). **But 4.0%, 9.0% and 22.8% of the vertices are inside another layer after the first, second and hem fold (means over 50 episodes), against Gate B's < 1%.** No configuration tried gets the hem fold below 1%; the best (`elliptic_margin_flexself`) reaches 0.4%, 1.6% and 11.7% and folds 28 of 50. As configured here, flex fails Gate B's layering check by a factor of about 20 after the hem fold. Spec 6's next candidate is XPBD.

## 1. Question

Can MuJoCo 3.7.0's 2-D flex, driven natively from Python, simulate decision 027's sewn T-shirt well enough and fast enough to train on? Concretely, for candidate configurations of the solver, integrator, timestep, iterations, elasticity, material (within decision 026's priors), damping, edge constraints, self-collision, contact settings and friction, measure on randomized Tier-1 starts:

- stability: NaN, explosions, MuJoCo warnings (auto-reset is off, so a reset cannot hide an explosion), worst edge stretch at rest and at its peak;
- layering after each fold (fraction of vertices inside another layer);
- the scripted fold's success under spec 1's metric;
- simulated real-time factor per process and episodes per hour across 14 processes (Gate B's bar: 500 per hour).

## 2. Method

### 2.1 Scene (`training/cloth/scene.py`)

World frame = decision 005's zone frame: origin at the nominal shirt centre on the table top (z = 0), +y toward the collar at the nominal pose.

- **Table.** One static box, top face at z = 0, 1.0 × 0.8 m centred on the zone origin. The size is a **PLACEHOLDER** until the rig and task packages (Phase A) fix the work surface; it covers the youth XS Tier-1 sweep (about 0.76 × 0.62 m at ×1.1) with margin. Friction μ = 0.456 (decision 026's cloth-on-surface prior) with contact priority 1, so its friction is used against the cloth (MuJoCo otherwise takes the element-wise maximum).
- **Garment.** Decision 027's `<flexcomp type="direct" dim="2" dof="full">` (rest shape in the XML, the randomized start written into qpos), placed at the seed's Tier-1 start (decision 020: ±2 cm, ±7.5° about the nominal pose). Material from decision 026 (snapshot, PR #9): areal density 0.18 kg/m², thickness 0.919 mm, bending rigidity B = 2.51e-6 N·m, Poisson 0.45, giving young = 2 (1 + ν) B / (k t³) = 75.1 kPa with k = 1/8 (decision 026's interior factor on a near-equilateral mesh).
- **Elasticity.** `elastic2d="bend"` with inextensible edges (`<edge equality="true">`, one equality row per edge, solref time constant 2 × timestep, solimp (0.95, 0.99, 1 mm)). Decision 026's mapping holds in this mode: only young · t³ matters. MuJoCo refuses stretch elasticity together with edge equalities; the `stretch_elastic` candidate drops the equalities instead.
- **Bending repairs** (`training/cloth/bending.py`). (1) Decision 026's stencil-order finding: MuJoCo 3.7.0 builds each interior edge's 4 × 4 bending matrix and curved-reference coefficient in the first listing triangle's vertex order and applies them in `flex_edge`'s sorted order. On the garment 2,087 of 4,233 interior edges are reversed. The fix permutes the matrix back and negates the curved-reference coefficient (it multiplies the gradient of a triple product that changes sign when two vertices swap); it is idempotent and cross-checked against a replay of MuJoCo's stencil construction. (2) Seam hinges: the 78 interior edges whose two triangles lie on different panels (the seams, where the rest shape is a hairpin fold) get zero bending. Rest force at the nominal prior, ×1.0 shirt (scratch probe, then `tests/test_cloth_scene.py`): 2.15e-3 N as compiled, 1.73e-3 N after the order fix, 1.64e-4 N after the seam hinges, against a vertex weight of 5.7e-4 N. Zeroing every stencil that touches a seam vertex (574) removes it entirely (the `seams_band` candidate).
- **Collisions: a sphere on every vertex.** MuJoCo 3.7.0 keeps at most 50 contacts per body–flex, flex–flex or flex–self pair (`filterFlexContacts` in `engine_collision_driver.c`; decision 027). Each flex vertex is its own body, so the scene gives every vertex body a sphere geom (radius 1.5 mm): sphere–table contacts are ordinary geom pairs, and sphere–triangle contacts are one body–flex pair per vertex, so the cap never binds. MuJoCo skips a sphere's own incident triangles (`mj_collideGeomElem`: "skip if element has vertices on the same body as geom"). The flex's own triangles (radius 0.5 mm) collide only with the spheres, never with the table and not with each other (no flex self-collision). Contact distance: 1.5 mm to the table, 2.0 mm between layers, which decision 027's stacked start (back 2 mm up, front 5 mm above it) clears.
- **Contact stiffness.** solref time constant 2 × timestep (MuJoCo's lower limit), solimp (0.95, 0.99, 0.5 mm). MuJoCo's default (0.02 s) lets the front layer fall through the back layer (section 3).
- **Cloth–cloth friction.** Frictionless (`condim` 1 on the spheres and the flex; the table keeps condim 3 through its priority). With decision 026's cloth–cloth friction 0.404 and pyramidal cones, MuJoCo's CG solver hits its iteration cap on every step and the layers cross; elliptic cones converge but run about twice as slow (section 3, `elliptic_friction`).
- **Solver.** CG, `implicitfast`, 100 iterations, tolerance 1e-8, 5 ms step, auto-reset disabled. Newton is not usable here: its Hessian over 4,419 dofs needs more than the 64 MB arena (`mj_stackAlloc: out of memory ... at MakeHessian`), and with a 600 MB arena it took 3.6 s per step (scratch probe). MuJoCo 3.5's implicit flex integration covers only trilinear and quadratic flex dofs (`engine_forward.c`, `flexInterp_*`), not this 2-D shell, so the shell's elastic and bending forces stay explicit; edge damping is the only flex term `implicitfast` treats implicitly.
- **Floating grippers.** Two mocap bodies whose frames are the stock AM-ARM200 gripper's tool centre point (TCP) frame (decision 006: Fixed_Jaw frame shifted to (−0.003, 0, 0.093) m), carrying the stock jaws' URDF collision boxes as visuals, and a second mocap body per gripper for the moving jaw posed at the commanded gripper angle. They collide with nothing. Each gripper has 16 inactive `connect` equalities for attachment.

### 2.2 Grasping by attachment (`training/cloth/grasp.py`)

- **Jaw volume (prior until Phase C).** A box in the TCP frame between the stock jaws at the opening used for a pinch from above: along the closing axis from the fin's grip face (x_F = −0.0100 m, URDF) to the moving jaw's inner face at 0.5 rad (x_F = +0.0417 m, where its tip is level with the fin's tip to within 1.1 mm; compiled URDF boxes), 51.7 mm; across, the fin's width, 24 mm; along the approach, the last 10 mm before the fingertip plane (z_F = 0.104 m) plus 1 mm past it (the 10 mm is UNVERIFIED). Fingertips on the table catch every layer under the footprint; fingertips held between the layers catch only the top one (`tests/test_cloth_grasp.py`).
- **Close.** Every flex vertex inside the box attaches, keeping its offset in the gripper frame. While the jaws close (0.2 s) the offsets along the closing axis shrink to zero: the moving jaw sweeps the cloth into the gap. Without this gathering, a gripper that does not turn carries the caught patch (up to 4.5 cm deep) unflipped through the fold and drags the flap past its fold line (section 3, `script_no_gather`).
- **Mechanisms.** `connect` (default): a caught vertex takes one of the gripper's inactive connect equalities, re-targeted at run time (`eq_obj2id` ← the vertex body, `eq_data[0:3]` ← its offset in the gripper frame, `eq_data[3:6]` ← 0, `eq_active` ← 1); release clears `eq_active`. If more vertices are caught than there are slots, the nearest to the TCP are kept and the overflow is logged. `kinematic`: the caught vertices' qpos and qvel are written from the gripper pose before every step.
- **Miss and slip.** A grasp misses (catches nothing) with probability p_miss; one that holds slips (lets go of everything) with probability p_slip, at a time uniform over its carry. Both rates are drawn per episode from U(0, 0.3) in the `final` run, a **prior** range (UNVERIFIED) meant to be wide (spec 6); the other runs use 0, so they measure the cloth, not the grasp noise. The draws come from the episode's own stream, `SeedSequence(seed, spawn_key=(28,))`.

### 2.3 Scripted fold (`training/cloth/scripted_fold.py`)

A precursor of Phase D's expert, not the expert: it reads keypoint vertices from the simulator, plans in the shirt's starting frame and runs open loop (no re-planning, un-tucking or retries).

| Step | Left gripper | Right gripper | Place |
| --- | --- | --- | --- |
| 1. left side | left sleeve tip | left hem corner | across x = −W/4: the hem corner onto the centre line, the sleeve tip to its mirror image |
| 2. right side | right hem corner | right sleeve tip | across x = +W/4, the same |
| 3. hem up, both at once (decision 020's hem2) | strip corner (−W/4, −L/2) | strip corner (+W/4, −L/2) | (−W/4, +L/2) and (+W/4, +L/2), the collar line |

The strip corners are the hem vertices whose rest positions are nearest (±W/4, −L/2). Per step, both grippers start 4 cm above their picks (floating grippers need no transit), descend at 0.15 m/s until the fingertips touch the table, close (0.2 s, attach and gather), carry, stop with the fingertips 1 cm above the table, release (0.1 s), rise 4 cm (0.2 s) and wait 0.5 s. The carry is a half-ellipse about the horizontal axis through the pick–place midpoint, perpendicular to the move, with its peak 0.8 × half the pick–place distance above the line: the grasped point turns over the fold line as a rigid flap's would (a semicircle at 1.0). Both grippers take the same time, set by the longer arc at an average of 0.3 m/s, with minimum-jerk timing. The closing axis points from the pick toward the cloth's centroid, so the jaw volume covers cloth rather than table. A 0.5 s settle precedes the first step and follows the last. An episode is about 11.5 s of simulated time.

How the script got here (scratch probes on training seed 1 without a tuck, base cloth settings; footprint IoU with the target):
- a straight line with a 10 cm sine lift: 0.50–0.57 (the shirt was dragged about 7 cm toward the collar in the hem fold);
- the fold arc without gathering: 0.58–0.63;
- arc 0.6 with gathering: 0.68; arc 0.8, gathering and sleeve tips to their plain mirror image: 0.80.
`script_*` candidates in the screen re-measure the arc height, the sleeve place and gathering.

### 2.4 Measurements (`training/eval/fold_metric.py`, `training/cloth/layering.py`)

- **Success (spec 1).** Footprint = union of the cloth's triangles projected on the table, rasterized at 1 mm (cv2, one convex fill per triangle, so stacked layers count once); IoU with decision 005's target rectangle [−W/4, W/4] × [0, L/2] of the episode's own shirt parameters, in the starting frame; footprint ≤ 40% of the flat footprint (the rest shape rasterized the same way); no vertex outside the table top's rectangle or more than 1 cm below it; at most 12 steps (the script uses 3). An episode whose physics stops early (non-finite state or explosion) fails. `tests/test_fold_metric.py` checks these on synthetic footprints. The Phase A task package was not on `main`; when it defines the metric's parameters they replace these defaults.
- **Layering (Gate B).** A vertex is inside another layer if (1) it lies closer than one fabric thickness (decision 026's 0.919 mm) to the mid-surface of a triangle it is not a corner of, or (2) it ends an edge that passes through a triangle neither of its ends is a corner of. Test (2) catches a region that crossed a layer and came to rest on the far side: its edges still pierce the layer where it joins the rest of the cloth. Measured after each fold's settle, and after the start settle. `tests/test_cloth_layering.py`.
- **Stability.** Non-finite qpos or qvel (checked every step), an explosion (any vertex faster than 20 m/s or farther than 3 m, checked every 4 steps), MuJoCo warning counts (`data.warning`; auto-reset is off). Worst edge stretch = max over edges of length / rest length: at rest after the start settle, and its peak over the episode (every 4 steps).
- **Speed.** Real-time factor per process = simulated time / wall time of the episode's physics, measured inside the 14-process runs (so under contention). Episodes per hour across 14 processes = episodes / run wall time × 3600, measured on the single-configuration `final` run; the multi-configuration runs report 14 × 3600 / mean episode wall time as an estimate.

### 2.5 Sweeps (`training/cloth/sweep.py`)

The M5 Pro has 15 cores (5 performance, 10 efficiency; `sysctl`); every run uses 14 worker processes under the machine-wide heavy lock. Seeds are training-range seeds (decision 001), and every episode draws its garment (decision 027's randomization, tucks included), its Tier-1 start (decision 020) and its grasp noise from its seed.

1. **Screen** (`screen`, seeds 100–103): every candidate below on 4 seeds with the full scripted fold. Base = section 2.1 with the script of section 2.3. One-at-a-time variations: integrator `implicit`; timestep 2.5 and 10 ms; 50 and 200 iterations; bending rigidity at the prior's low and high ends (young 13.5 kPa and 379 kPa); Poisson 0.315 and 0.49; thickness 0.435 and 1.23 mm at the nominal young (bending scales with young · t³, so these scale the compiled bending by 0.106 and 2.37: two more bending-stiffness points, not a no-op as an earlier version said); vertex damping 4e-4 N·s/m on each vertex's slide joints (a linear air-drag stand-in: a vertex's weight over a face-on terminal speed of 1.5 m/s from decision 026's flat-plate drag prior, UNVERIFIED for cloth); Rayleigh damping 0.01 s; no bending; stretch elasticity without edge equalities (1 ms step); seams kept and seam band; no stencil fix; elliptic cones with cloth–cloth friction; spheres plus MuJoCo's flex self-collision; MuJoCo's flex collision alone (decision 027's mode); contact margin 0.5 mm; sphere radius 1.0 and 1.9 mm; MuJoCo's default contact softness (0.02 s); table friction at the prior's ends (0.237, 0.884); the kinematic grasp; and the script's arc height 0.6 and 1.0, sleeve tips folded back into the band, and no gathering. Flexvert edge equalities are not in the grid: they do not compile on the two-layer garment ("makeFlexSparse: flex vertices are not in the same plane", `tests/test_cloth_scene.py`).

   **Not screened**, although the brief's grid named them: the contact `gap` (every candidate runs gap 0; MuJoCo's gap only acts inside a margin, and the start-clearance check allows margins below 0.5 mm, since the 1.5 mm sphere plus the margin must stay under the back layer's 2 mm start height); the flex self-collision midphase modes `narrow`, `bvh` and `sap` (the two candidates with flex self-collision use `auto`; the modes choose how candidate element pairs are found, and the 50-contact cap per pair applies after any of them); and the Newton solver, which cannot step this scene usefully (64 MB arena overflow; seconds per step with 600 MB) and is measured only by the probe run (item 5).
   Poisson enters this mode only through young, which is derived from the bending rigidity with the same ν, so `poisson_lo` and `poisson_hi` compile to `base`'s model except for `flex_bending`, which differs by at most 2e-7 and 1e-6 of its largest entry (single-process check on the ×1.0 garment). They are therefore a control: their difference from `base` is the scatter that a 1e-6 change in one model array produces over a three-fold episode.
2. **Full** (`full`, seeds 1000–1049): the candidates that survive the screen, 50 seeds each.
3. **Final** (`final`, seeds 5000–5111): the recommended configuration alone, 112 episodes (8 per process) with miss and slip rates drawn per episode from U(0, 0.3). Its wall time gives the measured episodes per hour across 14 processes.
4. **Grid** (`grid`, seeds 1000–1049, the full run's seeds, 23 tucked; added in review round 2): every candidate that compiles on the same 50 starts, so every candidate pairs with `base` seed by seed. Two runs (the machine lock was released between them): solver, integration, material, damping, elasticity and bending repairs in the first; contact, friction, grasp, the fold script, `elliptic_margin` again (a reproduction check, and its stretch at rest after the folds, which the earlier runs did not record) and `elliptic_margin` at the table-friction prior's ends (`elliptic_margin_mu_lo`, `_mu_hi`, new) in the second. `base` and `elliptic_margin_flexself` come from the full run.
5. **Probes** (`training/cloth/probes.py`, one process, added in review round 2): the contact-softness, friction-cone, Newton and rest-force numbers that sections 2.1 and 3 first took from scratch probes, repeated as one registered run on the nominal flat garment.

## 3. Results

Runs (all on the M5 Pro, 14 processes under the heavy lock, MuJoCo 3.7.0, robot-sim checkout `6b328d6` recorded but no robot-sim code used):

| Run | Code | What | Episodes | Wall |
| --- | --- | --- | --- | --- |
| `20261202-120804-B-flex-screen` | `0c9a1aa` | 33 candidates × seeds 100–103 (none of the four has a tuck) | 132 | 533.8 s |
| `20261202-121825-B-flex-screen` | `d87b548` | 7 candidates × seeds 100–103 after the gathering fix (section 3.2) and two repaired candidates | 28 | 98.9 s |
| `20261202-122158-B-flex-full` | `002a187` | 3 candidates × seeds 1000–1049 (23 tucked); recorded dirty (an untracked `MUJOCO_LOG.TXT`) | 150 | 592.5 s |
| `20261202-123958-B-flex-full` | `e8d137b` | the same, clean; supersedes the run above and reproduces every episode exactly | 150 | 599.0 s |
| `20261202-123243-B-flex-final` | `c9fc00e` | `elliptic_margin` × seeds 5000–5111 (65 tucked), miss and slip U(0, 0.3) | 112 | 400.6 s |
| `20261202-125231-B-flex-render` | `6ac2d8a` | first simulated fold: `elliptic_margin`, seed 1019 (`elliptic_margin`'s best footprint IoU in the full run, 0.85; the run's best overall is `base` on seed 1014, 0.897); supersedes `20261202-125024-B-flex-render`, whose clips played at twice real time | 1 | 50.0 s |

Figures: [`screen.png`](flex-feasibility/screen.png) (both screens) and [`full.png`](flex-feasibility/full.png) (the clean full run and the final run), from `figures/flex_feasibility.py` on the runs' `episodes.jsonl` (in `../bimanual-fold-raw/runs/<run_id>/`).

Clips (spec 10, "first simulated fold"): `media/clips/first-fold-top.mp4` and `media/clips/first-fold-persp.mp4` (640 × 480, 33.3 fps, real time, 11.8 s), stills `media/clips/first-fold-top-final.png` and `media/clips/first-fold-persp-final.png`; raw 1280 × 960 MP4s and PNG frames in `../bimanual-fold-raw/runs/20261202-125231-B-flex-render/`. The defective render's registry line (`20261202-125024-B-flex-render`) lists the same four `media/clips/first-fold-*` paths in its `media` field: those files were overwritten by run `20261202-125231`'s clips before anything was committed, so the paths now hold 125231's clips, and the manifest has no clip rows for 125024 (only its raw files in `../bimanual-fold-raw/runs/20261202-125024-B-flex-render/`, labelled defective).

### 3.1 Screen (4 seeds per candidate)

![Screen](flex-feasibility/screen.png)

Every candidate that compiled ran without NaN and without a MuJoCo warning; the only explosions are `stretch_elastic`'s. Two candidates were refused before stepping and are failures of the grid, not of flex: `stretch_elastic` (MuJoCo's spec compiler refuses a flex with no edge equality and no damping), `margin0.5mm` (the start-clearance check: 1.5 + 0.5 mm reaches the back layer's 2 mm). Both were repaired and re-screened in the second run. In the first screen the base held all caught vertices (no independent set, now `script_no_independent`).

| Candidate | Screen | Folds | IoU median | Inside another layer after folds 1 / 2 / 3 (mean) | Rest / peak stretch (max) | Real-time factor | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 1 | 4/4 | 0.77 | 7.4% / 15.3% / 35.2% | 1.004 / 2.50 | 0.25 | first screen: gathering every caught vertex (now `script_no_independent`) |
| `implicit` | 1 | 4/4 | 0.75 | 6.7% / 15.3% / 36.0% | 1.003 / 4.29 | 0.19 |  |
| `dt2.5ms` | 1 | 1/4 | 0.63 | 4.0% / 10.3% / 31.5% | 1.003 / 2.07 | 0.14 |  |
| `dt10ms` | 1 | 4/4 | 0.77 | 66.5% / 73.6% / 82.5% | 1.008 / 1.69 | 0.42 | layers cross |
| `iter50` | 1 | 2/4 | 0.68 | 92.1% / 94.7% / 98.3% | 1.203 / 4.26 | 0.31 | cloth breaks |
| `iter200` | 1 | 3/4 | 0.76 | 5.6% / 13.7% / 33.7% | 1.003 / 2.93 | 0.23 | still at its iteration cap |
| `young_lo` | 1 | 2/4 | 0.76 | 7.7% / 15.6% / 36.6% | 1.003 / 2.98 | 0.26 |  |
| `young_hi` | 1 | 3/4 | 0.74 | 7.4% / 12.4% / 24.8% | 1.005 / 2.50 | 0.25 |  |
| `poisson_lo` | 1 | 4/4 | 0.77 | 6.4% / 12.3% / 32.1% | 1.003 / 2.65 | 0.24 |  |
| `poisson_hi` | 1 | 4/4 | 0.76 | 7.4% / 14.4% / 34.3% | 1.004 / 3.10 | 0.24 |  |
| `thick_lo_fixed_young` | 1 | 2/4 | 0.74 | 6.9% / 16.2% / 37.1% | 1.004 / 3.53 | 0.24 |  |
| `thick_hi_fixed_young` | 1 | 4/4 | 0.75 | 6.9% / 12.7% / 32.0% | 1.004 / 2.33 | 0.23 |  |
| `vertex_damping` | 1 | 4/4 | 0.74 | 4.5% / 11.2% / 32.6% | 1.004 / 3.05 | 0.24 |  |
| `rayleigh_damping` | 1 | 3/4 | 0.78 | 6.2% / 12.4% / 33.6% | 1.003 / 2.13 | 0.25 |  |
| `no_bending` | 1 | 4/4 | 0.74 | 7.0% / 14.9% / 38.8% | 1.004 / 2.57 | 0.25 | bending barely matters at 2 cm edges |
| `stretch_elastic` | 1 | 0/4 | — | — | — / — | — | 4 of 4 refused before stepping (no edge equality and no damping) |
| `seams_keep` | 1 | 1/4 | 0.69 | 5.9% / 14.5% / 38.5% | 1.007 / 2.92 | 0.24 |  |
| `seams_band` | 1 | 4/4 | 0.81 | 8.1% / 16.1% / 35.2% | 1.004 / 3.14 | 0.24 |  |
| `no_stencil_fix` | 1 | 2/4 | 0.75 | 6.5% / 13.8% / 34.5% | 1.008 / 3.48 | 0.24 |  |
| `elliptic_friction` | 1 | 3/4 | 0.76 | 5.4% / 10.5% / 33.7% | 1.003 / 2.63 | 0.13 | cloth–cloth friction 0.404 |
| `spheres_plus_flexself` | 1 | 3/4 | 0.77 | 0.8% / 5.3% / 26.8% | 1.030 / 2.50 | 0.17 |  |
| `flex_self_only` | 1 | 0/4 | 0.32 | 54.0% / 64.2% / 64.9% | 1.935 / 4.23 | 0.23 | decision 027's mode |
| `margin0.5mm` | 1 | 0/4 | — | — | — / — | — | 4 of 4 refused before stepping; refused: starts in contact |
| `sphere_r1.0mm` | 1 | 4/4 | 0.77 | 13.9% / 22.8% / 47.6% | 1.003 / 3.33 | 0.23 |  |
| `sphere_r1.9mm` | 1 | 3/4 | 0.79 | 7.1% / 13.1% / 30.8% | 1.007 / 3.01 | 0.23 |  |
| `soft_contact` | 1 | 3/4 | 0.78 | 72.2% / 75.7% / 88.6% | 1.007 / 2.33 | 0.19 | MuJoCo's default 0.02 s |
| `table_mu_lo` | 1 | 0/4 | 0.51 | 94.6% / 95.8% / 97.4% | 1.283 / 4.52 | 0.20 | pyramidal cones fail at μ = 0.237 |
| `table_mu_hi` | 1 | 3/4 | 0.75 | 7.0% / 15.9% / 35.7% | 1.004 / 3.42 | 0.25 |  |
| `kinematic_grasp` | 1 | 4/4 | 0.78 | 7.0% / 15.3% / 37.9% | 1.004 / 4.62 | 0.24 | highest peak stretch |
| `script_arc0.6` | 1 | 3/4 | 0.78 | 6.0% / 13.4% / 37.9% | 1.004 / 3.19 | 0.24 |  |
| `script_arc1.0` | 1 | 3/4 | 0.81 | 7.0% / 16.5% / 39.7% | 1.004 / 2.83 | 0.24 |  |
| `script_sleeve_in_target` | 1 | 1/4 | 0.72 | 7.0% / 12.8% / 31.9% | 1.004 / 2.75 | 0.26 |  |
| `script_no_gather` | 1 | 0/4 | 0.57 | 5.4% / 11.3% / 36.1% | 1.004 / 2.53 | 0.31 | patch carried unflipped |
| `base` | 2 | 4/4 | 0.87 | 6.6% / 11.3% / 29.6% | 1.004 / 1.66 | 0.29 | gathering onto an independent set (the default since) |
| `script_no_independent` | 2 | 4/4 | 0.77 | 7.4% / 15.3% / 35.2% | 1.004 / 2.50 | 0.29 |  |
| `spheres_plus_flexself` | 2 | 4/4 | 0.78 | 0.7% / 4.5% / 23.0% | 1.030 / 1.71 | 0.21 |  |
| `stretch_elastic` | 2 | 0/4 | 0.19 | — | — / — | — | 4 explosions within four 1 ms steps (with 1 ms Rayleigh damping) |
| `margin0.3mm` | 2 | 4/4 | 0.79 | 4.0% / 6.4% / 17.6% | 1.008 / 1.59 | 0.29 |  |
| `table_mu_lo_elliptic` | 2 | 4/4 | 0.79 | 5.4% / 10.9% / 27.9% | 1.004 / 1.74 | 0.29 | elliptic cones fix it |
| `young_hi` | 2 | 3/4 | 0.73 | 5.2% / 9.2% / 24.8% | 1.005 / 1.75 | 0.30 |  |

Screen 1 ran at `0c9a1aa`, screen 2 at `d87b548`. Real-time factors are per process with 14 processes running; `—` where an episode stopped early.

### 3.2 What the screens showed

- **Layering is the failure, and it is in the cloth's own flaps.** A scratch probe on training seed 100 (first-screen base) after the left side fold: 117 vertices flagged, 92 of them in the folded flap (72 in the sleeve) and 25 in the base; of 227 piercing edge–triangle pairs, 191 are the flap's own front and back layers crossing each other, 20 flap against base, 16 base against base. After the hem fold, 168 of 504 flagged vertices lie within 1.5 edge lengths of a fold line and 336 elsewhere. Vertex spheres stop vertices, not edges: two layers whose edges cross between vertices pass through each other, and a 2 cm mesh with 2 mm between layers gives them room to. MuJoCo's capped element–element self-collision on top of the spheres (`spheres_plus_flexself`) is the only change that cut the crossings by a large factor.
- **The solver works at its iteration cap during folds.** CG averages 77–95 of its 100 iterations over an episode in every candidate that folds (screens, full and final runs); 50 iterations break the cloth (rest stretch 1.20×, 92–98% inside another layer) and 200 do not help (mean 103). Newton is out of reach (section 2.1).
- **Contact stiffness and step size are tied.** Contacts must be stiff (time constant at its 2 × step limit) to hold 2 mm between layers, and a 10 ms step makes the limit 20 ms, which lets layers cross (66–83%). 5 ms is the largest step that holds; 2.5 ms halves the speed without fixing the layering.
- **Friction needs elliptic cones.** With pyramidal cones CG fails at low friction: cloth–cloth at 0.404 (scratch probes) and the table at the prior's low end, 0.237 (`table_mu_lo`, 0/4). Elliptic cones on the table cost nothing measurable here because cloth–cloth contacts stay frictionless (condim 1).
- **Material within decision 026's priors does not decide anything.** Young at the prior's ends, Poisson and thickness moved fold success by one or two of four seeds and layering within the scatter; bending hardly matters at 2 cm edges (`no_bending` 4/4).
- **The grasp and the script matter.** Without gathering 0/4 folds; with gathering of every caught vertex, peak stretch 2.0–2.5×; with the independent set, 1.66× and the best IoU (0.87). The kinematic grasp folds as well but stretches the cloth most (4.62×).

### 3.3 Full runs (50 seeds per candidate; `20261202-123958-B-flex-full`)

![Full and final runs](flex-feasibility/full.png)

| Candidate | Folds (95% Wilson) | Untucked / tucked | IoU median | Inside another layer after folds 1 / 2 / 3: mean (max) | Folds with < 1% | Rest stretch max | Peak stretch median (max) | RTF | Est. episodes/h at 14 processes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` | 39/50 = 78% (65–87%) | 26/27, 13/23 | 0.764 | 7.2% (19.7%) / 15.5% (34.0%) / 33.5% (58.5%) | 0% | 1.044 | 1.58 (2.73) | 0.258 | 1,015 |
| `elliptic_margin` | 39/50 = 78% (65–87%) | 26/27, 13/23 | 0.776 | 4.0% (9.8%) / 9.0% (18.3%) / 22.8% (38.5%) | 2% | 1.054 | 1.41 (2.89) | 0.267 | 1,036 |
| `elliptic_margin_flexself` | 28/50 = 56% (42–69%) | 17/27, 11/23 | 0.708 | 0.4% (2.8%) / 1.6% (10.1%) / 11.7% (23.4%) | 49% | 1.052 | 1.33 (2.82) | 0.199 | 791 |

All 150 episodes: no NaN, no explosion, no MuJoCo warning; the largest vertex speed 6.6 m/s. One `base` episode (seed 1028, a tucked hem corner) ended with 5 vertices more than 1 cm below the table top or off it, and failed for that. After the start settle, `elliptic_margin` has no vertex inside another layer on any untucked start (`base`: 0.8% on average, up to 3.7%), and 1.2% on average (up to 3.3%) on tucked starts: decision 027's tucked starts begin interpenetrating. Tucked sleeves are the hardest starts for the open-loop script (`elliptic_margin`: 2 of 9 tucked sleeves fold, 11 of 14 tucked hem corners).

The first full run recorded `dirty: true`: MuJoCo wrote `MUJOCO_LOG.TXT` (the second screen's exploding `stretch_elastic` warnings, kept in the run's raw folder) into the run worktree as an untracked file; no tracked file differed from `002a187`. The clean repeat, `20261202-123958-B-flex-full` (code `e8d137b`), reproduced every one of the 150 episodes' metrics, per-fold layering fractions and peak stretch exactly. Its timing differs: wall time 599.0 s against 592.5 s, with another agent's single-process probe running at the same time. The table's real-time factors and estimated episodes per hour are the clean run's (0.258 / 0.267 / 0.199 and 1,015 / 1,036 / 791); the dirty run measured 0.261 / 0.259 / 0.207 and 1,026 / 1,006 / 822, and an earlier version of this table and of decision 028 quoted those by mistake (corrected in review round 2).

### 3.4 Final run: throughput and grasp noise

`elliptic_margin` on 112 new seeds (65 tucked), each episode with its own miss and slip probabilities from U(0, 0.3) (drawn values 0.004–0.299 and 0.001–0.299): **112 episodes in 400.6 s on 14 processes = 1,006 episodes per hour** (Gate B's bar is 500), 48.6 s of wall per episode at a real-time factor of 0.27 per process, 11.7 s of simulated time per episode. No NaN, explosion or warning; rest stretch at most 1.053×; inside another layer after folds 1 / 2 / 3: 4.0% / 7.6% / 18.3% on average. The open-loop script, which never retries a missed or slipped grasp, folds 27 of 112 (24%, Wilson 17–33%): 9 of 16 when p_miss + p_slip < 0.15, 12 of 56 when it is at least 0.3. This is the grasp noise working as intended, not a cloth result; Phase C's check-and-retry and Phase D's re-planning expert are what recover from it.

**`steps[].slipped` in this run's `episodes.jsonl` is cumulative** (and in every run before `20261202-131929-B-flex-grid`): it was computed from the episode's whole grasp log, so a slip is listed again in every later step of the episode (71 of the 125 step records that list a slip repeat an earlier step's; seed 5006's step 3 lists `right` although `right` held nothing in that step). No number in this study or decision 028 uses the field. Fixed in `c07973f` (test first, `4d35125`). In the old records the first step that lists a gripper did slip; a later step that lists it again may or may not have (the sweep drops the grasp log, so they cannot be told apart).

### 3.5 Gate B pre-checks (not Gate B)

| Gate B check | Bar | This study (`elliptic_margin`) | Reading |
| --- | --- | --- | --- |
| Stability | 2,000 randomized episodes with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest | 162 episodes (50 + 112): no NaN, explosion or warning; rest stretch ≤ 1.054×. CG reaches its 100-iteration cap during folds (77–82 iterations on average over an episode) and carries on. Drops and pick-and-place moves other than the three folds were not run | on track; 2,000 episodes and drop starts not run |
| Layering | < 1% of vertices inside another layer after each fold; depth render shows the layer count | 4.0% / 9.0% / 22.8% after folds 1 / 2 / 3 (means, 50 episodes); best configuration 0.4% / 1.6% / 11.7%; no depth render | **fails** |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores | 1,006 per hour measured on 14 processes | passes |
| Browser | ≥ 0.5× real time in Chrome | not measured | — |
| Parity | ≥ 90% agreement on 50 episodes | not measured | — |
| Real fit | hardware phase | — | — |

## 4. Recommendation

**For the bake-off record: `elliptic_margin`** — section 2.1's scene with elliptic friction cones and a 0.3 mm contact margin: CG, `implicitfast`, 5 ms, 100 iterations; `elastic2d="bend"` with edge equalities; decision 026's nominal material (young 75.1 kPa from B, ν 0.45, t 0.919 mm, 0.18 kg/m²); stencil-order fix and seam hinges; a 1.5 mm sphere on every vertex, 0.5 mm flex radius, contact time constant 2 × step, solimp (0.95, 0.99, 0.5 mm); frictionless cloth–cloth contacts, table friction 0.456 with priority; no damping; connect-equality grasp with gathering onto an independent set; the script of section 2.3. It is `training.cloth.sweep.candidate("elliptic_margin")`. It matches `base` on fold success and throughput, holds the whole table-friction prior range (pyramidal cones do not), and halves the layering. If the bake-off owner wants the fewest crossings at some cost in fold success and speed, `elliptic_margin_flexself` is the alternative (0.4% / 1.6% / 11.7%, 56% folds, 822 episodes per hour estimated).

**Neither passes Gate B's layering bar, so flex as configured would fail Gate B.** Spec 6: "take the first that passes Gate B"; the next candidate is XPBD in WGSL, with particle self-collision on a hash grid, which addresses exactly the edge–edge crossings this study found. This study does not run Gate B and does not decide the bake-off.

Things that might still get flex under 1% and were not tried: splitting the garment into many flexes so that MuJoCo's capped element–element contacts multiply (each pair gets 50) at the price of bending across patch borders; spec 6's full 2,000 vertices (edges about 1.7 cm instead of 2.0 cm); slower or higher hem-fold carries; a MuJoCo plugin with its own cloth self-collision.

## 5. Not verified

- **Not Gate B.** 2,000 episodes, drop and pick-and-place starts, the browser (≥ 0.5× in Chrome), parity with Simulo and the depth render of the layer count were not run.
- **Simulo / WASM.** Nothing was loaded in Simulo. The bending patches act on `flex_bending` after compiling and would have to be applied in the WASM engine (npm `@mujoco/mujoco` 3.6.1, engine 3.7.0; equivalence UNVERIFIED, decision 020). The vertex spheres add about 1,470 geoms that Simulo's state and observation pipeline would carry (the cloth map flags `getBodyStates` iterating every body).
- **Material randomization.** Each candidate used one material; decision 026's ranges were screened only at their ends on 4 seeds. Per-episode material randomization was not run.
- **Cloth–cloth friction is off** in the recommended configuration; how much frictionless layers change real folds is UNVERIFIED.
- **Priors without a measurement:** the jaw volume's 10 mm depth, the miss and slip ranges U(0, 0.3), the vertex-damping stand-in (screened, not used), the table size (PLACEHOLDER) and the metric's parameters (pending the Phase A task package). The stock jaws are a prior for Phase C's gripper.
- **Speed.** The real-time factors were measured with 14 processes running, not on an idle core; the 14 processes ran under the machine-wide heavy lock, but other agents' light work may have shared the machine. The machine has 15 cores (5 performance, 10 efficiency); the per-episode wall time does not say which kind ran it.
- **Layering definition.** It is this study's (one fabric thickness, or a piercing edge). Part of the hem fold's count lies at the fold creases, which a 2 cm mesh cannot bend around without crossing; how much of the count a real 0.9 mm fabric would avoid there is not separated.
- **The scripted fold is open loop**, plans in the starting frame, never re-plans or un-tucks, and reads simulator keypoints. Its success rate bounds nothing about Phase D's expert.
- **Determinism** is tested per seed in one process (`tests/test_cloth_episode.py`). Across processes and runs it held too: the repeated full run reproduced all 150 episodes exactly, and the render re-ran seed 1019 to the same footprint IoU (0.8501). Determinism across machines or MuJoCo builds was not checked.

## 6. Reproduce

```sh
python -m pytest -q tests/test_cloth_scene.py tests/test_cloth_grasp.py tests/test_cloth_layering.py tests/test_cloth_episode.py tests/test_fold_metric.py
python -m training.cloth.sweep screen
python -m training.cloth.sweep full --configs base,elliptic_margin,elliptic_margin_flexself
python -m training.cloth.sweep final --configs elliptic_margin
MUJOCO_GL=cgl python -m training.cloth.render --seed 1019 --config elliptic_margin
python figures/flex_feasibility.py --screen 20261202-120804-B-flex-screen,20261202-121825-B-flex-screen --full 20261202-123958-B-flex-full --final 20261202-123243-B-flex-final
```
