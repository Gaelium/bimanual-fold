# 028 — MuJoCo flex scene for the training cloth: vertex-sphere contacts, bending repairs, attachment grasp, scripted fold and the configuration for the bake-off

- **Date:** 2026-12-02
- **Phase:** B (spec 6: bake-off candidate 1, grasping by attachment, floating grippers, Gate B pre-checks; spec 1's success metric; spec 10's "first simulated fold")
- **Status:** Accepted as the configuration of the MuJoCo flex candidate for the bake-off record. Its feasibility result: stability and throughput pre-checks on track, **layering pre-check fails** (section 13). Not a Gate B result.
- **Made in Connor's place:** yes. Every choice below is the agent's: the collision model, the contact and solver settings, the bending repairs, the jaw volume and grasp mechanism, the miss and slip ranges, the fold script, the metric's raster and table definitions, the layering definition, the placeholder table and the recommended configuration. The bake-off decision itself (which backend Phase B trains on) is not made here.
- **Commits / runs:** PR `training/flex-feasibility`. Code in `training/cloth/` (`scene.py`, `bending.py`, `priors.py`, `grasp.py`, `scripted_fold.py`, `layering.py`, `sweep.py`, `render.py`) and `training/eval/fold_metric.py`; tests `tests/test_cloth_scene.py`, `tests/test_cloth_grasp.py`, `tests/test_cloth_layering.py`, `tests/test_cloth_episode.py`, `tests/test_fold_metric.py`; figures from `figures/flex_feasibility.py`; study [`docs/studies/flex-feasibility.md`](../studies/flex-feasibility.md). Runs `20261202-120804-B-flex-screen`, `20261202-121825-B-flex-screen`, `20261202-122158-B-flex-full`, `20261202-123958-B-flex-full` (supersedes the first full run, which was recorded dirty), `20261202-123243-B-flex-final` and `20261202-125231-B-flex-render` (supersedes `20261202-125024-B-flex-render`), each with a tag `run/<run_id>` on its code commit.

## Context

Spec 6 runs a bake-off for the training cloth, "in this order; take the first that passes Gate B": 1. MuJoCo flex, a 2-D `flexcomp` shell; 2. XPBD in WGSL. Gate B (M5 Pro) asks for stability over 2,000 randomized episodes with no NaN, explosion or solver halt and a worst edge stretch below 1.3× at rest; fewer than 1% of vertices inside another layer after each fold; at least 500 floating-gripper Tier-1 episodes per hour across all cores; at least 0.5× real time in Chrome; and Simulo–headless parity. Grasping is by attachment: "On close, vertices inside the real jaw volume (from Phase C) attach to the jaw; geometry decides which layers are caught; release detaches. Randomize miss and slip rates widely". Floating grippers are "kinematic jaws following the executor's Cartesian paths, no arms".

This item is the native feasibility study of candidate 1: a scene, an attachment grasp, a scripted three-step fold, spec 1's success metric, and a parameter exploration on a few hundred episodes. It is **not** Gate B: Gate B needs 2,000 episodes, the browser and parity checks, and full arms for every gate (spec 6, "Two modes").

Inputs: decision 027's garment mesh (1,449–1,501 vertices, two stacked panels sewn at eight seams) with its randomization (size, proportions, wrinkles, a tuck with probability 0.5); decision 026's material priors, which were still in review (PR #9, branch `studies/cloth-material-priors` at `bcb88c9`) and are used as a snapshot (`training/cloth/priors.py`, checked against the file by a test once it lands); decision 020's Tier-1 zone (±2 cm, ±7.5°), applied explicitly (`scripted_fold.tier1_config()`) because `training/garment/tier1.py` on `main` still carried spec 1's ±8 cm / ±20° when the first runs were made; since PR #11 it carries decision 020's ranges, the same draws, and a test keeps the two equal; decision 005's fold geometry. The Phase A task package (`models/task`) and rig (`models/rig`) were not on `main`, so the work surface size and the metric's parameters are set here (sections 10 and 12).

Decision 027 left three MuJoCo 3.7.0 problems for this item: at most 50 contacts per body–flex, flex–flex or flex–self pair (`mjMAXCONPAIR`); front and back layers crossing during a settle; and bending forces at the seams of the rest shape. Decision 026 added a fourth: MuJoCo 3.7.0 applies each bending stencil in an order that differs from the one it was built in on irregular meshes.

## Options and decisions

### 1. Collisions: a sphere on every flex vertex

1. **MuJoCo's flex collisions** (flex against the table, flex self-collision), as decision 027 ran them. MuJoCo 3.7.0 keeps at most 50 contacts per body–flex, flex–flex or flex–self pair (`filterFlexContacts`, `engine_collision_driver.c`, which keeps the deepest contact and then the farthest-spread ones). A 1,500-vertex shirt on one table body gets 50 table contacts and falls through it; 50 self-contacts cannot hold one layer off another. Screen candidate `flex_self_only` (box table): 0/4 folds, rest stretch 1.94×, 54–65% of vertices inside another layer after each fold.
2. **Tiles and many small flexes.** Decision 027's 4 cm table tiles (separate bodies) hold the shirt up but leave the self-contact cap; splitting the shirt into many flexes multiplies the pairs but cuts bending at every patch border and turns every contact into a triangle–triangle test. Not built.
3. **A sphere geom on every flex vertex body (chosen).** Every flex vertex is a body, so a sphere on it makes sphere–table contacts ordinary geom pairs (one contact each) and sphere–triangle contacts one body–flex pair per vertex, which never reaches the cap. MuJoCo skips the triangles a sphere's own vertex belongs to. The flex's triangles collide only with the spheres. This catches vertex–triangle contacts, not edge–edge crossings.
4. **Spheres plus MuJoCo's flex self-collision on top** (`spheres_plus_flexself`): the spheres carry the load and the 50 capped element–element contacts pick the deepest remaining crossings. Measured; see section 13.

Radii: sphere 1.5 mm, flex 0.5 mm, so 1.5 mm to the table and 2.0 mm between layers, inside decision 027's stacked start (back 2 mm up, front 5 mm above it). The start-clearance check refuses a sphere or margin that would start the back layer in contact (the screen's `margin0.5mm` candidate did, and was refused on every seed; `margin0.3mm` replaced it).

### 2. Contact stiffness: solref time constant 2 × timestep

MuJoCo's default contact (solref 0.02 s) deflects about g·τ² ≈ 4 mm under gravity, more than the 2 mm between layers, and the front layer falls through the back during the first settle (scratch probe: 73% of front vertices below their back twin at a 2 ms step). With the time constant at MuJoCo's lower limit (2 × timestep) and solimp (0.95, 0.99, 0.5 mm) no front vertex ends below its twin at 1, 2 or 5 ms steps (scratch probe). Screen candidate `soft_contact` (0.02 s): 72–89% of vertices inside another layer after each fold.

### 3. Cloth–cloth friction off; table friction on, with elliptic cones

With decision 026's cloth–cloth friction (0.404) and MuJoCo's default pyramidal cones, CG hits its 100-iteration cap on almost every step of a flat settle, runs 56–59 ms per 5 ms step and lets 15–21% of the front vertices drop below the back (scratch probe). With friction 1.0 it converges in about 15 iterations; with elliptic cones in about 15 iterations at 26 ms per step; with frictionless cloth–cloth contacts (condim 1) in about 25 iterations at 12 ms per step. **Chosen:** frictionless cloth–cloth contacts (condim 1 on the spheres and the flex); the table at condim 3 and contact priority 1 so its friction applies; elliptic friction cones (section 13: they keep the solver working over the whole table-friction prior, at no measurable cost because the cloth–cloth contacts carry no friction). The cost: layers slide on each other without friction, which a folded stack of real jersey does not (UNVERIFIED how much it matters for the fold). Screen: `elliptic_friction` (elliptic cones, cloth–cloth friction 0.404) folded 3/4 at half the speed (real-time factor 0.13 against 0.25). The same pyramidal-cone problem appears at the low end of decision 026's table friction: `table_mu_lo` (μ = 0.237) breaks the solver (100 iterations, rest stretch 1.28×, 0/4 folds, 95–97% of vertices inside another layer); `table_mu_lo_elliptic` re-tests it with elliptic cones (section 13).

### 4. Elasticity: bending plus inextensible edges

1. **`elastic2d="bend"` with edge equalities (`<edge equality="true">`, chosen).** One constraint row per edge; the constraint solver keeps edges near their rest length, so the step is not limited by membrane stiffness. Decision 026's bending mapping applies (only young · t³ matters).
2. **Stretch elasticity (`elastic2d="both"`) without edge equalities.** MuJoCo integrates the 2-D shell's elastic forces explicitly here (section 6). The `stretch_elastic` candidate exploded within four 1 ms steps on every seed (vertex speeds of about 4e4 m/s). With Poisson 0.45 the 3-D Lamé λ = Eν / ((1 + ν)(1 − 2ν)) that decision 026 refers to is 3.1 times young (λ + 2μ = 3.8 times young), which puts the explicit limit below 1 ms; the step it needs would cost 5–20 times the chosen configuration. (An earlier version said 4.5 times: that is ν / (1 − 2ν), without the 1 / (1 + ν) factor; corrected in review round 2.) MuJoCo's spec compiler also refuses such a flex without damping ("not rigid and has no equality constraints or passive forces"), so the candidate carries 1 ms of Rayleigh damping.
3. **flexvert equalities (`equality="vert"`).** They do not compile on the two-layer garment: "makeFlexSparse: flex vertices are not in the same plane" (`tests/test_cloth_scene.py`).

Young comes from decision 026's bending rigidity: young = 2 (1 + ν) B / (k t³) with k = 1/8, 75.1 kPa at the nominal B = 2.51e-6 N·m, t = 0.919 mm, ν = 0.45. The screen moved B to the prior's ends (young 13.5 and 379 kPa), ν to 0.315 and 0.49, and t to 0.435 and 1.23 mm at fixed young; none changed stability, and the fold and layering moved within the scatter of 4 seeds.

### 5. Bending repairs

- **Stencil order (decision 026's finding).** 2,087 of the garment's 4,233 interior edges are reversed. Fix: permute K back and negate the curved-reference coefficient (`training/cloth/bending.py`). The coefficient multiplies the gradient of a triple product that is odd in the edge's two vertices, so the sign change follows from the code; on this garment it moves the rest force by less than 0.001% (scratch probe: 1.73181e-3 N with or without it), because the term vanishes on flat flaps and is small at the seams. Decision 026's fix permutes K only.
- **Seam hinges.** The 78 seam edges (one front and one back triangle, a hairpin rest flap) get zero bending: MuJoCo's curved-reference term does not cancel their rest force. Rest force, nominal prior, ×1.0 shirt: 2.15e-3 N as compiled, 1.73e-3 N after the order fix, 1.64e-4 N with seam hinges (vertex weight 5.7e-4 N); zeroing all 574 stencils that touch a seam vertex (`seams_band`) leaves none. Screen: `no_stencil_fix` 2/4 folds, `seams_keep` 1/4, `seams_band` 4/4, base 4/4; stability was not affected.
- Both patches act on `flex_bending` after compiling. Any other MuJoCo build that loads the same MJCF (Simulo's WASM) must apply them too.

### 6. Solver, integrator, timestep, iterations

CG, `implicitfast`, 5 ms, 100 iterations, tolerance 1e-8. Newton's Hessian over the 4,419 dofs overflows a 64 MB arena (`mj_stackAlloc: out of memory ... at MakeHessian`) and with 600 MB took 3.6 s per step (scratch probe): not usable. MuJoCo 3.5's implicit flex integration covers trilinear and quadratic flex dofs only; this shell's elastic and bending forces are explicit, and `implicitfast` treats only edge damping implicitly. Screen (4 seeds each): `implicit` folded 4/4 but ran at 0.19× real time against base's 0.25×; a 2.5 ms step folded 1/4 at 0.14×; a 10 ms step folded 4/4 at 0.42× but left 67–83% of vertices inside another layer after each fold; 50 iterations broke the cloth (rest stretch 1.20×, 92–98% inside another layer); 200 iterations changed nothing measurable (solver still at its cap on most fold steps).

### 7. Damping

Decision 026 found no physical damping prior. Two knobs were screened: vertex damping 4e-4 N·s/m on every vertex's slide joints (linear air drag matched to a face-on terminal speed of 1.5 m/s from decision 026's flat-plate drag prior; UNVERIFIED for cloth), and Rayleigh bending damping 0.01 s. Neither changed stability; vertex damping lowered the layering after the first fold (4.5% against 7.4%) within 4-seed scatter. **Chosen:** none (0), so that nothing in the training cloth rests on an unmeasured damping value; the hardware phase's filmed drop (decision 026's request) would set one.

### 8. Grasping by attachment

- **Jaw volume (prior until Phase C):** the box between the stock jaws at a 0.5 rad opening, 51.7 × 24 mm, from the fingertips 10 mm up (`training/cloth/grasp.py`). Fingertips on the table catch every layer under it; held between layers, only the upper ones (`tests/test_cloth_grasp.py`).
- **Mechanism: `connect` equalities re-targeted at run time (chosen).** 16 slots per gripper, `eq_obj2id` / `eq_data` / `eq_active` written on close and cleared on release. MuJoCo builds the connect Jacobian at run time, so re-targeting needs no recompile. The `kinematic` alternative (qpos and qvel of held vertices written before every step) folded equally (4/4) but its peak edge stretch was the screen's highest (4.62×): the solver does not see the written vertices.
- **Gathering.** While the jaws close, held vertices' offsets along the closing axis shrink to zero (the jaws sweep the cloth into the gap). Without it the non-turning gripper carries the caught patch unflipped and drags the flap past its fold line: `script_no_gather` 0/4 folds, footprint IoU 0.51–0.57.
- **Independent set.** Gathering two vertices joined by an inextensible edge onto one line asks for an impossible edge length; the first screen's base did, and reached 2.0–2.5× peak edge stretch. A gathering grasp now holds a greedy independent set of the caught vertices, nearest the approach axis first (3–5 vertices per grasp instead of 6–11).
- **Miss and slip:** per-grasp probabilities, each drawn per episode from U(0, 0.3) (PRIOR, UNVERIFIED; spec 6 asks for wide ranges); a slip lets go at a time uniform over the carry. The miss test sits before attachment, so a missed grasp carries nothing.

### 9. Scripted fold

Side folds take the sleeve tip and the hem corner of one side; the hem fold takes both strip corners with both grippers at once (decision 020's hem2). Carry: a half-ellipse about the pick–place midpoint, peak 0.8 × half the distance, average 0.3 m/s for the longer arc, minimum-jerk timing; fingertips on the table to grasp, 1 cm up to release; 0.5 s settles. Sleeve tips go to their mirror image across the fold line (`script_sleeve_in_target`, folded back into the band, folded 1/4). Arc heights 0.6 and 1.0 folded 3/4 each. These are the script's own choices; Phase D's expert replaces them.

### 10. Success metric definitions

Spec 1's thresholds, unchanged (IoU ≥ 0.70, ≤ 40% of the flat footprint, no vertex off the table, ≤ 12 steps). Defined here because the Phase A task package is not on `main`: footprint = union of the projected triangles rasterized at 1 mm; flat footprint = the rest shape's, rasterized the same way; the starting frame = the Tier-1 placement; off the table = outside the table top's rectangle or more than 1 cm below it. When the task package lands, its parameters replace these and a test compares them.

### 11. Layering definition

A vertex is inside another layer if it lies closer than one fabric thickness (0.919 mm, decision 026) to the mid-surface of a triangle it is not a corner of, or it ends an edge that pierces a triangle neither end belongs to. The second test catches layers that crossed and came to rest on the far side. Measured after each fold's settle.

### 12. Table

A 1.0 × 0.8 m box centred on the zone origin: a PLACEHOLDER until the rig and task packages fix the work surface.

### 13. The configuration for the bake-off

**Chosen for the bake-off record: `elliptic_margin`** (`training.cloth.sweep.candidate("elliptic_margin")`): sections 1–9 with elliptic friction cones and a 0.3 mm contact margin. It folds as often as `base` (39/50, 78%, Wilson 65–87%), runs as fast (1,006 episodes per hour measured on 14 processes), holds the whole table-friction prior range, and halves `base`'s layering. `elliptic_margin_flexself` (MuJoCo's capped flex self-collision added) halves the layering again but folds 28/50 at 822 episodes per hour estimated; it is the alternative if crossings matter more than fold success.

**The flex candidate fails Gate B's layering pre-check as configured:** 4.0%, 9.0% and 22.8% of vertices inside another layer after the three folds (means over 50 episodes; best configuration 0.4%, 1.6% and 11.7%) against < 1%. The crossings are mostly the folded flap's own front and back layers passing through each other between vertices, which vertex spheres do not stop. Stability and throughput pre-checks are on track (no NaN, explosion or warning in 162 episodes of the recommended configuration; rest stretch ≤ 1.054×; 1,006 episodes per hour). Under spec 6 ("take the first that passes Gate B") the next step is candidate 2, XPBD with particle self-collision. Gate B was not run and the bake-off is not decided here.

## Evidence

Registered runs (MuJoCo 3.7.0, 14 processes, robot-sim checkout `6b328d6` recorded, no robot-sim code used; details and every number in [the study](../studies/flex-feasibility.md)):

| Run | Code | Content |
| --- | --- | --- |
| `20261202-120804-B-flex-screen` | `0c9a1aa` | 33 candidates × 4 seeds |
| `20261202-121825-B-flex-screen` | `d87b548` | 7 candidates × 4 seeds after the independent-set fix and two repaired candidates |
| `20261202-122158-B-flex-full` | `002a187` | `base`, `elliptic_margin`, `elliptic_margin_flexself` × 50 seeds (recorded dirty: an untracked `MUJOCO_LOG.TXT`) |
| `20261202-123958-B-flex-full` | `e8d137b` | the same, clean (supersedes the run above); every episode reproduced exactly |
| `20261202-123243-B-flex-final` | `c9fc00e` | `elliptic_margin` × 112 seeds, miss and slip U(0, 0.3): 1,006 episodes per hour |
| `20261202-125231-B-flex-render` | `6ac2d8a` | first simulated fold, seed 1019, `elliptic_margin`: footprint IoU 0.85 (supersedes `20261202-125024-B-flex-render`, clips at twice real time) |

| Candidate (50 seeds, no grasp noise) | Folds | Inside another layer after folds 1 / 2 / 3 (mean) | Rest stretch max | Episodes/h (est.) |
| --- | --- | --- | --- | --- |
| `base` | 39/50 | 7.2% / 15.5% / 33.5% | 1.044 | 1,015 |
| `elliptic_margin` | 39/50 | 4.0% / 9.0% / 22.8% | 1.054 | 1,036 (1,006 measured in the final run) |
| `elliptic_margin_flexself` | 28/50 | 0.4% / 1.6% / 11.7% | 1.052 | 791 |

Scratch probes (not registry runs; ×1.0 or training seeds 1 and 100, recorded here because they shaped the choices): the contact-softness, friction-cone, Newton and rest-force numbers in sections 2, 3, 5 and 6; the fold-script history in the study's section 2.3; and the layering anatomy in the study's section 3.2 (most crossings are a flap's own layers). MuJoCo 3.7.0 source read for the contact cap (`engine_collision_driver.c`), the stencil construction (`user_mesh.cc`), the passive forces (`engine_passive.c`), the implicit flex path (`engine_forward.c`, `engine_derivative.c`) and the compile check (`user_model.cc`), all at tag 3.7.0 on GitHub.

Material values are decision 026's priors (snapshot of PR #9); the jaw volume comes from the stock AM-ARM200 URDF boxes; the miss and slip ranges, the jaw depth and the table size are priors or placeholders, UNVERIFIED.

## What would reverse it

- **XPBD or a later MuJoCo gets layering under 1%.** If the bake-off's XPBD candidate passes Gate B, flex is not used for training and this configuration stays a record. If a MuJoCo release adds edge–edge self-contacts without the 50-contact cap, or implicit 2-D shells, the collision model (section 1) and the step (section 6) should be re-screened.
- **A cheaper fix for the crossings is found in MuJoCo 3.7.0:** for example many small flexes, the full 2,000 vertices, or slower hem-fold carries bringing the hem fold under 1%. Then flex is re-run through the full Gate B.
- **Measurements.** The hardware phase's friction angle, drop video and grasp test replace the frictionless cloth–cloth contact (if layered folds slip in ways the sim misses), the absent damping, and the miss and slip ranges. Phase C's gripper replaces the stock jaw volume.
- **The task and rig packages** fix the work surface and the metric's parameters; this record's placeholder table and definitions give way to theirs.
- **Simulo.** If the WASM engine cannot apply the bending patches or carry 1,470 extra sphere geoms at 0.5× real time, the browser half of Gate B needs another collision model there.
