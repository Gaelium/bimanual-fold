# 026 — Cloth material priors: cited cotton-jersey values, a ±30%-widened published spread, and their simulator mapping

- **Date:** 2026-12-02
- **Phase:** B (precursor of the training-cloth bake-off and the garment generator)
- **Status:** Accepted (priors until the hardware-phase refit)
- **Made in Connor's place:** yes. Spec 6 requires "cited published values for cotton-jersey T-shirts with wide randomization" until the hardware phase. It does not say which sources count, how wide "wide" is, or how the values reach the simulator. Those are the choices recorded here.
- **Commits / runs:** PR `studies/cloth-material-priors`. Run `20261202-092240-B-cloth-mujoco-bending-check` (bimanual-fold `0d52607`, robot-sim not used, clean tree), which supersedes `20261202-083234-B-cloth-mujoco-bending-check` (`4f29fb8`). Files: [`models/cloth/material_priors.json`](../../models/cloth/material_priors.json), [`models/cloth/mujoco-bending-check.json`](../../models/cloth/mujoco-bending-check.json), [study](../studies/cloth-material-priors.md).

## Context

The Phase B training cloth needs a mass, a thickness, stretch, shear and bending stiffness, friction against the work surface and against itself, damping and air drag. Phase D randomizes the material too: "material (fit ±30%)" (spec 8). Until Connor's measurements exist, spec 6 asks for cited priors with wide randomization. RULES freezes randomization ranges once set, and the hardware-phase refit is the one planned change. The target shirt is the Gildan 5000B youth XS (decisions 005 and 020), a 100% cotton single jersey.

[Decision 020](020-connor-answers-gate-a.md), section 3: the target shirt stays the Gildan 5000B youth XS ("Let's keep a youth xs for now").

## Options

### Which sources count

1. **Lab measurements of cotton single jersey only** (KES): 2 fabrics. This is narrow (B spans 2.5×), comes from lighter fabrics than the target, and uses one method (pure bending). It would very likely exclude the target's bending rigidity.
2. **Every fetched physical measurement of cotton jersey or T-shirt knits, plus robotics measurements of garments on a table (chosen).**
   - Datasheets: the Gildan and PenCarrie sheets.
   - KES: Ramaiah et al., two single jerseys.
   - Thickness: Sitotaw 2020.
   - Bending: Wang et al. 2011's T-shirt interlock, through ARCSim, with its hinge coefficients converted to a continuum rigidity (below).
   - Stretch: Li et al. 2015's hung garments.
   - Friction: Li et al. 2015 and Dadgostar et al. 2026 inclined planes, and Mercier 1930's fabric-on-fabric test.
   - Knit Poisson ratio: de Groen 2024.

   Each gap is marked UNVERIFIED rather than filled.
3. **Copy the randomization of published cloth simulators** (FoldNet ±25%, FlingBot, SoftGym). Their values are in FleX's dimensionless units, not physical ones, so they say nothing about a real shirt. They are recorded as practice only.
4. **Use real-to-sim fits from a benchmark** (Blanco-Mulero et al. 2024, MuJoCo). Those fits are rags, not jersey, and come with masses 25–200× the real rags. They are recorded as practice only.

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

1. **Plate theory, young = 12(1−ν²) B / t³.** The bending check shows MuJoCo 3.7.0's flex bending gives B = k μ t³ with k = 0.030–0.084, depending on how many mesh cells span the bending length. Plate theory (ν = 0) assumes 1/6. The plate formula would make the cloth too soft: the bending rigidity it produces is 6k(1−ν) times the target, so 2–5.5× too soft at ν = 0 and 3.6–10× at ν = 0.45.
2. **young = 2(1+ν) B / (k t³) with k measured by a simulated ASTM D1388 cantilever at the mesh's resolution (chosen).** This is the same convention as the hardware-phase bending-length measurement, so the fit target and the simulator parameter are tied by one test. An exact heavy elastica confirms that the convention c = l/2 at 41.5° holds to 0.02%.

## Evidence

The full tables, row quotes and conversions are in the [study](../studies/cloth-material-priors.md).

| Parameter | Nominal | Range (sampling) |
| --- | --- | --- |
| areal density | 0.180 kg/m² (Gildan 5.3 oz/yd² = 179.7 g/m²; PenCarrie 180, white 175) | 0.1225–0.234 (uniform) |
| thickness | 0.919 mm | 0.435–1.226 mm (uniform) |
| bending rigidity | 2.51e-6 N·m | 4.53e-7–1.27e-5 N·m (log-uniform); bending length at 0.180 kg/m²: 0.64–1.93 cm, nominal 1.12 cm |
| shear stiffness G·t | 26.7 N/m per rad | 18.5–35.1 (uniform) |
| tensile stiffness E·t | UNVERIFIED | — |
| hang elongation | 2.9% | 0.77–4.03% (log-uniform) |
| Poisson ratio (simulator) | 0.45 | 0.315–0.49 (uniform; clipped to MuJoCo's ν < 0.5) |
| μ cloth on surface | 0.456 | 0.237–0.884 (log-uniform) |
| μ cloth on cloth | 0.404 | 0.269–0.525 (uniform; weak, one 1930 figure) |
| air drag C_d | 1.28 (flat plate) | 0.896–1.664 (uniform) |
| damping | UNVERIFIED | set by Phase B |

MuJoCo bending factor from run `20261202-092240-B-cloth-mujoco-bending-check`:

| Bending length in cells | 1 | 1.5 | 2.5 | 5 | 10 |
| --- | --- | --- | --- | --- | --- |
| k, equal vertex masses | 0.0301 | 0.0425 | 0.0577 | 0.0740 | 0.0842 |
| k, tip column at half mass | 0.0463 | 0.0583 | 0.0712 | 0.0831 | 0.0894 |

The check also showed:
- k is the same for ν = 0 and ν = 0.3, so only μ matters;
- k is the same for either mesh orientation;
- strips 2, 4 and 8 cells wide give 0.073–0.076;
- flexcomp's equal vertex masses make the tip column half a cell too heavy, which lowers k by up to 1.54× at one cell (second row).

At the nominal priors young is 3.1e5 Pa for a bending length of 1 cell and 1.3e5 Pa for 5 cells with the equal-mass k, or 2.0e5 and 1.1e5 Pa with the half-tip k. MuJoCo's own poncho example uses 3e5.

Two things the check found for Phase B. First, MuJoCo 3.7.0 refuses pinned vertices on a bending flex ("pins are not supported for bending"), so grasp attachment must use equality constraints. Second, MuJoCo combines the friction of two geoms as the element-wise maximum unless one has a higher priority, so the work surface needs a higher contact priority than the cloth for μ_cs and μ_cc to be set separately.

## Decision

Use the priors and ranges in `models/cloth/material_priors.json`. They come from every fetched physical measurement of cotton jersey or T-shirt knits and of garments on surfaces. Each range is the published spread widened to [0.7 × min, 1.3 × max], log-uniform above a 3× spread. Stretch is constrained by the hang elongation of a whole garment, because no cotton-jersey modulus was found. In MuJoCo, bending is set by young = 2(1+ν) B / (k t³). For bending inside the garment, k is read from the half-tip row of the bending-check table at the garment's resolution, or re-measured with `training/studies/cloth_priors/mujoco_bending.py` at its spacing. The equal-mass row matches a simulated cantilever only when that test lumps mass the same way; used inside a garment at 1–2 cm spacing it would overstate young by up to 1.54×. Wang et al.'s hinge coefficients enter as B = k/4. XPBD compliances are calibrated with the same cantilever and hang tests. Damping has no prior: Phase B records the range it needs for stability in its own decision before the first gate run.

The ranges freeze when the first gate-deciding Phase B or D run samples them. Until then a correction gets a decision record.

The hardware-phase kit should add three things to spec 11's measurements:
1. a non-destructive bending-length method, or a second shirt of the same blank to cut, because the calibration shirt must stay whole for R1;
2. the shirt-on-shirt friction angle;
3. a filmed release or drop, so damping and drag can be fitted. Spec 11 lists no dynamic measurement.

## What would reverse it

- **The hardware-phase measurements** (spec 11), which replace these priors by design. They are the bending length (course and wale), the two-point hang sag, the friction angle on Connor's surface, the shirt's mass and outline, and (if added) the filmed release. If a measured value lies outside its prior range, the prior was too narrow. Record that in the refit decision; spec 6 sets the new ranges to the fit ±30% regardless.
- **A fetched cotton-jersey measurement outside a range, found before the first gate-deciding run.** For example, a low-strain modulus in course and wale, a cantilever bending length of a 180 g/m² jersey, or cotton jersey on laminate, wood or melamine. It widens the range with a new decision record. After the first gate-deciding run, ranges are frozen until the refit.
- **Phase B finding the MuJoCo or XPBD cloth unstable at a range end** at the garment's spacing and timestep. Narrowing a range would weaken randomization, so that is a stop-and-ask with the numbers, not a silent change.
- **A mesh unlike the grid tested** (non-uniform triangles, or bending lengths below one cell). Re-run the bending check at that mesh before using the k table.
- **Evidence on how Wang et al. meshed their bending strips.** If their 45° strips were bent across right-grid diagonals, that row converts at 3/4 rather than 1/4, up to 1.88e-5 N·m, and the B range would widen with a new decision record (before the first gate-deciding run).
