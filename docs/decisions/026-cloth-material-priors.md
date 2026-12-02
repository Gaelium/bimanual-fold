# 026 — Cloth material priors: cited cotton-jersey values, a ±30%-widened published spread, and their simulator mapping

- **Date:** 2026-12-02
- **Phase:** B (precursor of the training-cloth bake-off and the garment generator)
- **Status:** Accepted (priors until the hardware-phase refit)
- **Made in Connor's place:** yes. Spec 6 requires "cited published values for cotton-jersey T-shirts with wide randomization" until the hardware phase. It does not say which sources count, how wide "wide" is, or how the values reach the simulator. Those are the choices recorded here.
- **Commits / runs:** PR `studies/cloth-material-priors` (#9). Run `20261202-092240-B-cloth-mujoco-bending-check` (bimanual-fold `0d52607`, robot-sim not used, clean tree), which supersedes `20261202-083234-B-cloth-mujoco-bending-check` (`4f29fb8`). The superseded run's JSON is not in `4f29fb8`: that commit, and the tag `run/20261202-083234-B-cloth-mujoco-bending-check` pointing at it, hold the code the run ran from. The JSON was committed in `71af500`, and the tree of tag `run/20261202-092240-B-cloth-mujoco-bending-check` (`0d52607`) still holds it: `git show run/20261202-092240-B-cloth-mujoco-bending-check:models/cloth/mujoco-bending-check.json`. The superseded run's registry `logs` path now holds run `092240`'s output. Run `20261202-104222-B-cloth-mujoco-bending-fine` (bimanual-fold `e5f30f8`, robot-sim not used, clean tree) adds a strip at 20 cells per bending length. The interior bending factors are a derivation from the compiled model, not a run: `training/studies/cloth_priors/mujoco_flex_operator.py`, recorded in the JSON's `derivations.mujoco_flex_interior_bending` and checked by `tests/test_cloth_mujoco_flex_operator.py`. Files: [`models/cloth/material_priors.json`](../../models/cloth/material_priors.json), [`models/cloth/mujoco-bending-check.json`](../../models/cloth/mujoco-bending-check.json), [study](../studies/cloth-material-priors.md).

## Context

The Phase B training cloth needs a mass, a thickness, stretch, shear and bending stiffness, friction against the work surface and against itself, damping and air drag. Phase D randomizes the material too: "material (fit ±30%)" (spec 8). Until Connor's measurements exist, spec 6 asks for cited priors with wide randomization. RULES freezes randomization ranges once set, and the hardware-phase refit is the one planned change. The target shirt is the Gildan 5000B youth XS (decisions 005 and 020), a 100% cotton single jersey.

[Decision 020](020-connor-answers-gate-a.md), section 3: the target shirt stays the Gildan 5000B youth XS ("Let's keep a youth xs for now").

## Options

### Which sources count

1. **Lab measurements of cotton single jersey only** (KES): 2 fabrics. This is narrow (B spans 2.5×), comes from lighter fabrics than the target, and uses one method (pure bending). It would very likely exclude the target's bending rigidity.
2. **Every fetched physical measurement of cotton jersey or T-shirt knits, plus robotics measurements of garments on a table (chosen).**
   - Datasheets: the Gildan and PenCarrie sheets.
   - KES: Ramaiah et al., two single jerseys.
   - Thickness: Sitotaw 2020, both single jerseys (100% cotton and 95/5 cotton/elastane).
   - Bending: Wang et al. 2011's T-shirt interlock, through ARCSim, with its hinge coefficients converted to a continuum rigidity (below).
   - Stretch: Li et al. 2015's hung garments.
   - Friction: Li et al. 2015 and Dadgostar et al. 2026 inclined planes, and Mercier 1930's fabric-on-fabric test.
   - Knit Poisson ratio: de Groen 2024.

   Each gap is marked UNVERIFIED rather than filled.

   **Blended jerseys count (chosen).** Every single-jersey row of a source is used, the 95/5 blends included: Ramaiah's fabric B (95% cotton / 5% polyurethane) for thickness, bending and shear, and Sitotaw's cotton/elastane row (0.750 mm) for thickness. Wang et al.'s interlock (60% cotton / 40% polyester), the T-shirt fabric of their database, is a blend too and stays. The alternative, dropping the 95/5 jerseys, would drop Ramaiah's fabric B and Sitotaw's 95/5 row. Shear would then rest on one fabric (26.4 N/m per rad, range 18.5–34.3) and the thickness maximum would fall from 1.226 to 1.195 mm; bending would not change (its ends are Ramaiah's fabric A and the interlock). It was not chosen: a 95% cotton single jersey is a cotton jersey under spec 6's wording, and before the fit the safe direction is the wider range. The first versions of this PR used Sitotaw's 100% cotton row only (0.621 mm) and missed the 95/5 row of the same table, against this rule; review round 4 found it. With the row the nominal thickness (median) is 0.8345 mm rather than 0.919 mm; the range is unchanged.
3. **Copy the randomization of published cloth simulators** (FoldNet ±25%, FlingBot, SoftGym). Their values are in FleX's dimensionless units, not physical ones, so they say nothing about a real shirt. They are recorded as practice only.
4. **Use real-to-sim fits from a benchmark** (Blanco-Mulero et al. 2024, MuJoCo). Those fits are rags, not jersey, and come with fitted masses of 2.29–11.68 kg, about 23–234× the 0.05–0.10 kg in their own search-space note. They are recorded as practice only.

### How wide

1. **The published spread as is.** Spec 6's post-fit range is the fit ±30%. A fit near either end of the spread would then fall partly outside the prior.
2. **The published spread widened to [0.7 × min, 1.3 × max] (chosen).** Any fit inside the spread then has its ±30% range inside the prior. Ranges whose ends differ by more than 3× are sampled log-uniformly (B spans 28×).
3. **A fixed factor such as ×0.5 to ×2 around one value.** This is arbitrary and loses the information in the spread.

### How the interlock's hinge coefficients become a bending rigidity

Wang et al. fit the stiffness k of Bridson's hinge force (their eq. 4), and ARCSim stores it unchanged. Its energy per edge is k l² / (2(A₁ + A₂)) · θ² / 4 (ARCSim `physics.cpp`, lines 123–143).
1. **Use k as B.** The first version of this decision did this, assuming a factor "of order one". That overstated the interlock's B by 4×.
2. **B = k/4 (chosen).** ARCSim's energy on a cylinder gives exactly 1/4 for a right-triangle grid bent along an axis, and 0.250 for an equilateral mesh in every direction (`arcsim_hinge.py`). ARCSim's meshes are near-equilateral. The extreme coefficients are the 0° and 90° rows, which a warp/weft-aligned grid bends along an axis.
3. **Also convert the 45° row at 3/4.** A right-triangle grid bent across its diagonals gives 0.75 k. That would apply only if Wang et al. meshed their 45° strips that way, which the paper does not say. Not used.

### How stretch is constrained

1. **A tensile modulus.** None was found for cotton jersey at low strain. The KES tensile values cannot be converted without the unstated maximum load: 500 gf/cm is the KES standard and 50 gf/cm is common for knits (Kuijpers et al. 2020). The two readings differ by 10×.
2. **The garment-level hang elongation (chosen):** 2.9% for two T-shirts and 1.1–3.1% over seven garments (Li et al. 2015), widened to 0.77–4.03%. Phase B calibrates whatever stretch model it picks to this observable.

### How the priors reach MuJoCo

MuJoCo 3.7.0's flex bending gives B = k μ t³ with μ = young / (2(1+ν)). Two kinds of k were measured (study section 5.1):
- **Interior factor**, the operator's response to a smooth bend inside a sheet, computed exactly from the compiled `flex_bending`. It does not depend on the mesh spacing, the thickness or ν. On an equilateral mesh it is 1/8 in every direction, 3/4 of plate theory's 1/6 (ν = 0). On flexcomp's grid it is 1/8 along a grid axis, 3/8 with the fold line across the grid's diagonals and 3/32 at its softest direction (105°/165°): 4× anisotropic, with bend–twist coupling.
- **Cantilever-equivalent factor**: what a simulated ASTM D1388 test of a 4-cell-wide flexcomp strip reads, 0.030–0.084 (0.046–0.089 with the tip column at half mass) for 1–10 cells per bending length. The discretized test (a few cells per bending length, the tip lumping) makes it rise with resolution. It rises toward the grid's free-strip value 1/10 rather than toward 1/8, because a narrow strip relaxes by twisting toward the grid's soft direction.

The options:
1. **Plate theory, young = 12(1−ν²) B / t³.** The bending rigidity it produces is 6k(1−ν) times the target. Inside a near-equilateral garment (k = 1/8) that is 0.75(1−ν): 1.33× too soft at ν = 0 and 2.4× at ν = 0.45. Against the cantilever-equivalent factors it is 2–5.5× too soft at ν = 0 and 3.6–10× at ν = 0.45.
2. **young = 2(1+ν) B / (k t³) with a cantilever-equivalent k from the table.** Neither cantilever row measures smooth bending inside a garment. At 1–1.5 cells per bending length the half-tip k (0.046–0.058) would make an equilateral garment 2.1–2.7× stiffer than B, and flexcomp's grid 6.4–8.1× stiffer across its diagonals.
3. **young = 2(1+ν) B / (k t³) with the interior factor of the garment mesh as the starting value, then calibrated on that mesh with the fit-target tests (chosen).** The tests are a simulated cantilever bending length and the two-point hang, the same measurements the hardware phase makes (spec 11). The mesh should be near-equilateral, or its bending checked in several directions.

## Evidence

The full tables, row quotes and conversions are in the [study](../studies/cloth-material-priors.md).

| Parameter | Nominal | Range (sampling) |
| --- | --- | --- |
| areal density | 0.180 kg/m² (Gildan 5.3 oz/yd² = 179.7 g/m²; PenCarrie 180, white 175) | 0.1225–0.234 (uniform) |
| thickness | 0.8345 mm (median of 0.621, 0.750, 0.919 and 0.943) | 0.435–1.226 mm (uniform) |
| bending rigidity | 2.51e-6 N·m | 4.53e-7–1.27e-5 N·m (log-uniform); bending length at 0.180 kg/m²: 0.64–1.93 cm, nominal 1.12 cm |
| shear stiffness G·t | 26.7 N/m per rad | 18.5–35.1 (uniform) |
| tensile stiffness E·t | UNVERIFIED | — |
| hang elongation | 2.9% | 0.77–4.03% (log-uniform) |
| Poisson ratio (simulator) | 0.45 | 0.315–0.49 (uniform; clipped to MuJoCo's ν < 0.5) |
| μ cloth on surface | 0.456 | 0.237–0.884 (log-uniform) |
| μ cloth on cloth | 0.404 | 0.269–0.525 (uniform; weak, one 1930 figure) |
| air drag C_d | 1.28 (flat plate) | 0.896–1.664 (uniform) |
| damping | UNVERIFIED | set by Phase B |

The Gildan sheet's "5.3 oz./yd²" (the Canadian distributor copy) settles the unit that decision 027 section 7 left UNVERIFIED: decision 005's sheet prints only "5.3-ounce", and both decisions read it as per square yard, 0.1797 kg/m².

MuJoCo 3.7.0 interior bending factor k = B / (μ t³), from the compiled `flex_bending` (`derivations.mujoco_flex_interior_bending`; φ is the direction of curvature, perpendicular to the fold line, from the mesh's x axis):

| Mesh | φ = 0° | 45° | 90° | 135° | Min (at) | Max / min | Free strip |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Equilateral | 1/8 | 1/8 | 1/8 | 1/8 | 1/8 (any) | 1 | 1/9 |
| flexcomp grid (diagonals at +45°) | 1/8 | 3/8 | 1/8 | 1/8 | 3/32 (105°, 165°) | 4 | 1/10 |
| Alternating diagonals, stencil order fixed | 1/8 | 3/16 | 1/8 | 3/16 | 1/8 (0°, 90°) | 1.5 | 1/8 |

On flexcomp's grid the plate tensor is D = [[1/8, 0, 1/16], [0, 1/8, 1/16], [1/16, 1/16, 3/16]] μ t³ for (κxx, κyy, 2κxy). The off-diagonal 1/16 terms are the bend–twist coupling.

Cantilever-equivalent factor of a 4-cell-wide flexcomp strip, from run `20261202-092240-B-cloth-mujoco-bending-check` (1–10 cells) and run `20261202-104222-B-cloth-mujoco-bending-fine` (20 cells, half tip only):

| Bending length in cells | 1 | 1.5 | 2.5 | 5 | 10 | 20 |
| --- | --- | --- | --- | --- | --- | --- |
| k, equal vertex masses | 0.0301 | 0.0425 | 0.0577 | 0.0740 | 0.0842 | not run |
| k, tip column at half mass | 0.0463 | 0.0583 | 0.0712 | 0.0831 | 0.0894 | 0.0929 |

The check also showed:
- k is the same for ν = 0 and ν = 0.3, so only μ matters;
- strips along x and along y agree, as they must: on flexcomp's grid they are mirror images, so that check cannot detect anisotropy (the interior table does);
- strips 2, 4 and 8 cells wide give 0.073–0.076;
- flexcomp's equal vertex masses make the strip's tip column half a cell too heavy, which lowers the cantilever reading by up to 1.54× at one cell (second row).

Run `20261202-104222-B-cloth-mujoco-bending-fine` (`python -m training.studies.cloth_priors.mujoco_bending --fine`; 40 free cells, half tip, timestep 2.5e-5 s because CONFIG's 1e-4 s diverges there) registers the 20-cell strip. It bisects k = 0.0929, still rising toward the free-strip value 1/10. At fixed factors the chord is 41.77° at k = 3/32, 43.40° at 1/10 and 48.94° at 1/8, against the test's 41.5°, so the reading is far from 1/8. Across the 4 cm strip the tip twisted by 6.62, 6.80 and 7.33 mm at the three factors. This reproduces exactly round 2's scratch run of the same setup (41.77°, 43.40°, 48.94°; 6.6–7.3 mm), which had no registry line. The reviewer's own run gave 41.41° and 48.4°.

At the nominal priors (B 2.51e-6 N·m, t 0.8345 mm, ν 0.45), young is 1.0e5 Pa with the interior factor 1/8, and 1.8e4–5.1e5 Pa over the B range. With cantilever-equivalent factors it would be 1.5e5–4.2e5 Pa. The thickness only rescales young: young × t³ = 2(1+ν) B / k does not depend on it. MuJoCo's own poncho example (young 3e5, ν 0, thickness 8 mm) is therefore not a comparison for young. Its μ t³ is about 3,800× the nominal jersey's, so at the same k it bends 3,800× as stiffly (`examples_at_nominal_B_t_nu.mujoco_poncho_xml_for_comparison` in the JSON).

Three things the checks found for Phase B:
1. **MuJoCo 3.7.0 refuses pinned vertices on a bending flex** ("pins are not supported for bending"). Grasp attachment must use equality constraints.
2. **MuJoCo combines the friction of two geoms as the element-wise maximum** unless one has a higher priority. The work surface therefore needs a higher contact priority than the cloth, so that μ_cs and μ_cc can be set separately.
3. **On irregular meshes, MuJoCo 3.7.0 applies part of the bending operator with two vertices swapped.** It builds each edge's 4 × 4 bending matrix in the vertex order of the first triangle that lists the edge (`CreateFlapStencil`), but stores the edge sorted and applies the matrix in that order (`engine_passive.c`). Where the edge's two endpoints have different cotangent sums, a flat sheet is then not force-free and no bending factor is defined. This never happens on flexcomp's grid or an equilateral lattice, whose stencils are symmetric. Decision 027's youth XS front panel, laid flat as one flex (young 1e5 Pa, ν 0, t 1 mm), is affected:
   - 1,003 of its 2,054 interior edges are reversed;
   - the largest rest force is 2.49e-3 N, against the panel's mean vertex weight of 5.4e-4 N at 0.180 kg/m² (flexcomp spreads the mass equally; with area-lumped masses an interior vertex carries about 5.9e-4 N);
   - swapping rows and columns 0 and 1 of the misordered edges' matrices after compiling (`fix_stencil_order`) brings it to 2e-17 N, and the panel's interior k is then 0.123–0.127. The fix reads each matrix's current order from the model, so a second call, or a call on a copy of a fixed model, changes nothing. It needs a model with exactly one 2-D flex.

## Decision

Use the priors and ranges in `models/cloth/material_priors.json`. They come from every fetched physical measurement of cotton jersey or T-shirt knits and of garments on surfaces. Each range is the published spread widened to [0.7 × min, 1.3 × max], log-uniform above a 3× spread. Stretch is constrained by the hang elongation of a whole garment, because no cotton-jersey modulus was found. Wang et al.'s hinge coefficients enter as B = k/4.

In MuJoCo, bending is set by young = 2(1+ν) B / (k t³). The starting k is the interior factor of the garment mesh: 1/8 for an equilateral or near-equilateral mesh such as decision 027's (0.123–0.127 measured on its front panel, after the stencil-order fix). The cantilever table is the cantilever-equivalent factor of a flexcomp strip at that resolution. It ties the simulated test to the bending-length fit target, but it does not describe smooth bending inside a garment.

**Decision 027's mesh is too coarse for a simulated cantilever.** Its rest edges are 1.45 / 1.97 / 2.84 cm (min / mean / max at ×1.0, run `20261202-084952-B-garment-mesh`), and the prior bending length is 0.64–1.93 cm. With the mean edge as the cell, that is 0.32–0.98 cells per bending length (`garment_mesh_decision_027` in the JSON, computed from the run's registry line), at or below the cantilever table's lowest row (1 cell). Below about 0.5 cells the 41.5° overhang is shorter than one edge, so the test cannot be set up at all. The reversal condition "bending lengths below one cell" (below) therefore already applies to that mesh. Calibrating young to a simulated cantilever at the garment's spacing would read k of about 0.030 or less with flexcomp's equal masses (extrapolated: the table falls toward fewer cells, and no row below one cell was run). The garment's interior bending (k = 1/8) would then be about 4.2× or more stiffer than B. Phase B has to choose, and record in its decision, between:
- matching the bending length at the garment's resolution, with smooth bends inside the garment that much too stiff;
- keeping the interior factor (young from k = 1/8), with smooth bends at B but a cantilever at that spacing that does not reproduce the bending length;
- a finer garment mesh, which decision 027's fixed vertex budget (about 1,500) would have to give up.

Phase B must calibrate young on its own garment mesh with the fit-target tests: a simulated cantilever bending length and the two-point hang. It must also do three things:
- use a near-equilateral mesh, or check bending in several directions (flexcomp's grid is 4× anisotropic, an alternating-diagonal grid 1.5×);
- apply the stencil-order fix, or show the rest force is harmless;
- re-check bending in the browser if the training cloth runs there. All the factors here come from Python mujoco 3.7.0, while Simulo's WASM is npm `@mujoco/mujoco` 3.6.1, and decision 020 section 10 leaves their equivalence UNVERIFIED.

Decision 027's loader reads a top-level `"garment_mesh_flex"` object from `models/cloth/material_priors.json`, and this file has none: the mapping above depends on the mesh and on the choice just listed, so it is not a set of values for that mesh. Once this file is on `main`, decision 027's exports keep their placeholder flex values and emit a `UserWarning`, as decision 027 section 7 expects; that warning is not a regression. The follow-up is the Phase B item that makes the choice above for decision 027's mesh and writes `"garment_mesh_flex"` from this mapping at that mesh's spacing (the follow-up decision 027 section 7 names).

XPBD compliances are calibrated with the same cantilever and hang tests. Damping has no prior: Phase B records the range it needs for stability in its own decision before the first gate run.

The ranges freeze with the first registry run that trains or gates on them, the same rule as decision 027's garment randomization. Until then a correction gets a decision record.

The hardware-phase kit should add three things to spec 11's measurements:
1. a non-destructive bending-length method, such as an overhang of the flat shirt, as the first option. Cutting strips destroys a shirt, and both the calibration shirt (R1) and spec 11's unseen second shirt (R2) must stay whole. A cut-strip test therefore needs an extra shirt of the same blank, a purchase only Connor can approve;
2. the shirt-on-shirt friction angle;
3. a filmed release or drop, so damping and drag can be fitted. Spec 11 lists no dynamic measurement.

## What would reverse it

- **The hardware-phase measurements** (spec 11), which replace these priors by design. They are the bending length (course and wale), the two-point hang sag, the friction angle on Connor's surface, the shirt's mass and outline, and (if added) the filmed release. If a measured value lies outside its prior range, the prior was too narrow. Record that in the refit decision; spec 6 sets the new ranges to the fit ±30% regardless.
- **A fetched cotton-jersey measurement outside a range, found before the first registry run that trains or gates on the ranges.** For example, a low-strain modulus in course and wale, a cantilever bending length of a 180 g/m² jersey, or cotton jersey on laminate, wood or melamine. It widens the range with a new decision record. After that run, ranges are frozen until the refit.
- **Phase B finding the MuJoCo or XPBD cloth unstable at a range end** at the garment's spacing and timestep. Narrowing a range would weaken randomization, so that is a stop-and-ask with the numbers, not a silent change.
- **A garment mesh unlike those measured** (very non-uniform triangles, or bending lengths below one cell). Measure that mesh's interior factor and run the fit-target tests on it before using any k here. Decision 027's mesh already meets the second condition: 0.32–0.98 cells per bending length (Decision, above).
- **A MuJoCo release, or the npm 3.6.1 WASM build, that builds and applies the bending matrices in the same order**, or one that does not. Either changes whether the stencil-order fix is needed, so re-check with `mujoco_flex_operator.py`.
- **Evidence on how Wang et al. meshed their bending strips.** If their 45° strips were bent across right-grid diagonals, that row converts at 3/4 rather than 1/4, up to 1.88e-5 N·m, and the B range would widen with a new decision record (before the first registry run that trains or gates on the ranges).
