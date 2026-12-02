"""MuJoCo 3.7.0's flex bending inside a sheet: the plate bending tensor its operator implies.

MuJoCo's 2D flex bending force is linear in the vertex positions. For each
interior edge with vertices ``v = (edge0, edge1, flap0, flap1)``, the force on
``v[i]`` is ``-sum_j K[i, j] x[v[j]]`` with ``K = flex_bending[e, :16]``
reshaped 4 x 4 (``mj_passive``'s flex loop in engine_passive.c, tag 3.7.0).
The 17th entry multiplies a curved-reference term that is zero for a flat
rest shape. ``ComputeBending`` (user_mesh.cc) builds ``K = S c c^T`` with
``sum(c) = 0``, so ``E = 1/2 x^T K x`` is the exact potential, and, applied
in the order it was built in, ``K`` annihilates the flat rest positions (see
the stencil order below). ``stiffness_matrix`` assembles ``K``;
``force_residual`` checks it against ``qfrc_spring``.

A height field ``z = 1/2 (kxx x^2 + kyy y^2) + kxy x y`` over the flat rest
mesh then stores an energy per unit area ``W = 1/2 kv^T D kv`` with
``kv = (kxx, kyy, 2 kxy)``. That is exact, with no small-angle approximation:
the three coordinates decouple in ``1/2 x^T K x``, and the in-plane ones stay
at rest. This module sums ``E`` over the
edges whose rest midpoints lie in a whole number of the mesh's periodic cells
(exact edge counting), and returns ``D`` in units of ``mu t^3``
(``mu = young / (2 (1 + poisson))``), the units of ``k`` in decision 026.

A cylindrical bend whose curvature runs in direction ``phi`` (perpendicular
to the fold line, from the mesh's x axis) has
``k(phi) = n^T D n`` with ``n = (cos^2 phi, sin^2 phi, 2 cos phi sin phi)``.
An isotropic plate has ``D11 = D22 = 1 / (6 (1 - poisson))`` in these units,
so ``k = 1/6`` at ``poisson = 0`` in every direction. A narrow free strip
along x also relaxes its transverse curvature and its twist:
``k_strip = D11 - d^T D'^-1 d`` with ``d = (D12, D13)`` and ``D'`` the lower
2 x 2 block.

Meshes (all regular, so a periodic cell exists):
- ``flexcomp_grid``: ``<flexcomp type="grid">``, MuJoCo's own grid; every
  square cell is cut by a diagonal along +45 deg;
- ``alternating``: the same squares with the diagonal alternating in a
  checkerboard (period two cells);
- ``equilateral``: a triangular lattice of equilateral triangles, the shape
  decision 027's DistMesh garment mesh approximates.

MuJoCo 3.7.0 stores each edge's 4 x 4 matrix in the vertex order of the
first triangle that lists the edge (``CreateFlapStencil`` in user_mesh.cc:
``v[edge[e][0]], v[edge[e][1]]``), but ``flex_edge`` holds the pair sorted
(``min, max``) and the engine applies the matrix in that order. Where the two
orders differ and the edge's two endpoints have different cotangent sums
(``c[0] != c[1]``), the applied operator swaps them and no longer annihilates
a flat sheet: the flat rest shape is not an equilibrium, the energy has terms
linear in the deformation, and no bending factor is defined. That never
happens on ``flexcomp_grid`` or ``equilateral``, where every interior stencil
is symmetric, but it does on ``alternating`` and on irregular meshes such as
decision 027's. ``reversed_edges`` replays the stencil construction to find
the edges whose order differs. ``misordered_edges`` reads the order a stored
matrix is in from the model itself: with ``K = S c c^T``, the vector
``sum_i c_i x_i`` over the rest positions in the order the stencil was built
has no component along the edge, for a flat or a folded flap alike, while
applied with the edge's two vertices swapped it has ``(c[1] - c[0]) |e|``.
``fix_stencil_order`` swaps rows and columns 0 and 1 of the misordered
matrices only, so a second call (or a call on a copy of a fixed model) finds
none and changes nothing. ``bending_tensor`` refuses an operator that does
not annihilate the flat sheet; ``alternating`` is surveyed as compiled (rest
force only) and fixed. The functions that read ``flex_edge`` or
``flex_bending`` need a model with exactly one 2-D flex.

Usage:
    python -m training.studies.cloth_priors.mujoco_flex_operator
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

MUJOCO_VERSION = "3.7.0"
MESHES = ("flexcomp_grid", "alternating", "equilateral")
SURVEY_DIRECTIONS_DEG = tuple(range(0, 180, 15))
PLATE_K_NU0 = 1.0 / 6.0

# Periodic cell per unit spacing (columns: lattice vectors) for exact edge counting.
_PERIOD = {
    "flexcomp_grid": np.array([[1.0, 0.0], [0.0, 1.0]]),
    "alternating": np.array([[2.0, 0.0], [0.0, 2.0]]),
    "equilateral": np.array([[1.0, 0.5], [0.0, math.sqrt(3.0) / 2.0]]),
}


def _direct_mesh(kind: str, n: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Points and counter-clockwise triangles of an ``n`` x ``n`` patch of the ``alternating`` or ``equilateral`` mesh."""
    a1 = np.array([1.0, 0.0]) * h
    a2 = (np.array([0.0, 1.0]) if kind == "alternating" else np.array([0.5, math.sqrt(3.0) / 2.0])) * h
    pts = np.array([i * a1 + j * a2 for i in range(n + 1) for j in range(n + 1)])
    idx = lambda i, j: i * (n + 1) + j  # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            if kind == "alternating" and (i + j) % 2 == 1:
                tris += [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))]
            else:
                tris += [(idx(i, j), idx(i + 1, j), idx(i, j + 1)), (idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))]
    return pts, np.array(tris)


def compile_mesh(
    kind: str, n: int = 12, h: float = 0.01, young: float = 1.0e5, poisson: float = 0.0, thickness: float = 1.0e-3
) -> mujoco.MjModel:
    """A flat 2D flex of ``n`` x ``n`` cells of spacing ``h`` with bending only (``elastic2d="bend"``)."""
    tail = (
        f'<elasticity young="{young:.9e}" poisson="{poisson}" thickness="{thickness}" elastic2d="bend"/>'
        '<contact selfcollide="none" internal="false" contype="0" conaffinity="0"/></flexcomp>'
    )
    if kind == "flexcomp_grid":
        head = f'<flexcomp name="s" type="grid" count="{n + 1} {n + 1} 1" spacing="{h} {h} {h}" dim="2" mass="1" radius="0.0005">'
    elif kind in ("alternating", "equilateral"):
        pts, tris = _direct_mesh(kind, n, h)
        point = " ".join(f"{x:.12g} {y:.12g} 0" for x, y in pts)
        element = " ".join(str(int(i)) for i in tris.ravel())
        head = f'<flexcomp name="s" type="direct" dim="2" dof="full" point="{point}" element="{element}" mass="1" radius="0.0005">'
    else:
        raise ValueError(f"unknown mesh {kind!r}; expected one of {MESHES}")
    return mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{head}{tail}</worldbody></mujoco>")


def rest_positions(model: mujoco.MjModel) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data.flexvert_xpos.reshape(-1, 3).copy()


def _require_one_2d_flex(model: mujoco.MjModel) -> None:
    """flex_edge, flex_elem and flex_bending are read as one flex's arrays, with vertex ids indexing flexvert_xpos."""
    if model.nflex != 1 or int(model.flex_dim[0]) != 2:
        raise ValueError(f"expected one 2-D flex, got nflex={model.nflex}, dims={list(model.flex_dim)}")


def interior_edges(model: mujoco.MjModel) -> list[tuple[list[int], np.ndarray, float]]:
    """(vertices edge0, edge1, flap0, flap1; 4 x 4 K; curved-reference coefficient) for every non-boundary edge."""
    _require_one_2d_flex(model)
    edge = model.flex_edge.reshape(-1, 2)
    flap = model.flex_edgeflap.reshape(-1, 2)
    bend = model.flex_bending.reshape(-1, 17)
    out = []
    for e in range(model.nflexedge):
        v = [int(edge[e, 0]), int(edge[e, 1]), int(flap[e, 0]), int(flap[e, 1])]
        if v[3] == -1:
            continue
        out.append((v, bend[e, :16].reshape(4, 4).copy(), float(bend[e, 16])))
    return out


def reversed_edges(model: mujoco.MjModel) -> np.ndarray:
    """Edge ids whose stored bending matrix was built with the edge's vertices in the opposite order to ``flex_edge``.

    Replays ``CreateFlapStencil`` (user_mesh.cc, 3.7.0): the first triangle that
    lists an edge fixes the stencil's first two vertices as ``v[a], v[b]`` for
    the local edges ``(1, 2), (2, 0), (0, 1)``. One 2-D flex only.
    """
    _require_one_2d_flex(model)
    local = ((1, 2), (2, 0), (0, 1))
    first: dict[tuple[int, int], int] = {}
    for tri in model.flex_elem.reshape(-1, 3):
        for a, b in local:
            u, w = int(tri[a]), int(tri[b])
            first.setdefault((min(u, w), max(u, w)), u)
    edge = model.flex_edge.reshape(-1, 2)
    return np.array([e for e in range(model.nflexedge) if first[(int(edge[e, 0]), int(edge[e, 1]))] != int(edge[e, 0])], dtype=int)


def reversed_interior_count(model: mujoco.MjModel) -> int:
    """How many reversed edges (``reversed_edges``) have two triangles, so carry a bending matrix."""
    flap = model.flex_edgeflap.reshape(-1, 2)
    return int(sum(1 for e in reversed_edges(model) if flap[e, 1] != -1))


def misordered_edges(model: mujoco.MjModel, rtol: float = 1e-9) -> np.ndarray:
    """Interior edge ids whose stored matrix is applied with the edge's two vertices swapped (module docstring).

    ``c`` is read from the rank-one ``K`` up to scale. In the order the stencil
    was built, ``sum_i c_i x_i`` over the rest positions has no component along
    the edge (flat or folded flap); swapped, the component is ``(c[1] - c[0]) |e|``.
    An edge counts when that component exceeds ``rtol * max|c| * |e|``; below it
    the two vertices' coefficients are equal and a swap changes nothing.
    """
    _require_one_2d_flex(model)
    rest = rest_positions(model)
    edge = model.flex_edge.reshape(-1, 2)
    flap = model.flex_edgeflap.reshape(-1, 2)
    bend = model.flex_bending.reshape(-1, 17)
    out = []
    for e in range(model.nflexedge):
        if flap[e, 1] == -1:
            continue
        k = bend[e, :16].reshape(4, 4)
        i = int(np.argmax(np.abs(np.diag(k))))
        scale = float(np.abs(k[i]).max())
        if scale == 0.0:
            continue
        c = k[i] / scale
        v = [int(edge[e, 0]), int(edge[e, 1]), int(flap[e, 0]), int(flap[e, 1])]
        along = rest[v[1]] - rest[v[0]]
        length = float(np.linalg.norm(along))
        if abs(float((c @ rest[v]) @ along)) / length > rtol * float(np.abs(c).max()) * length:
            out.append(e)
    return np.array(out, dtype=int)


def fix_stencil_order(model: mujoco.MjModel) -> int:
    """Swap rows and columns 0 and 1 of every misordered edge's bending matrix, in place. Returns how many.

    Idempotent: it reads the current order from the model (``misordered_edges``),
    so a second call, or a call on a copy of a fixed model, swaps nothing. Every
    misordered edge must also be one ``reversed_edges`` predicts; otherwise the
    model was not built the way MuJoCo 3.7.0 builds it and nothing is changed.
    """
    ids = misordered_edges(model)
    unexpected = sorted(set(ids.tolist()) - set(reversed_edges(model).tolist()))
    if unexpected:
        raise ValueError(f"{len(unexpected)} misordered edges are not reversed in CreateFlapStencil's order (e.g. {unexpected[:5]}): not changing the model")
    bend = np.array(model.flex_bending).reshape(-1, 17)
    perm = [1, 0, 2, 3]
    for e in ids:
        k = bend[e, :16].reshape(4, 4)
        bend[e, :16] = k[np.ix_(perm, perm)].ravel()
    model.flex_bending[:] = bend
    return int(ids.size)


def stiffness_matrix(model: mujoco.MjModel) -> np.ndarray:
    """The global (nvert x nvert) K of the bending force, assembled from ``flex_bending`` (one flex)."""
    num = model.nflexvert
    k = np.zeros((num, num))
    for v, ke, _ in interior_edges(model):
        k[np.ix_(v, v)] += ke
    return k


def force_residual(model: mujoco.MjModel, seed: int = 0, scale: float = 1.0e-3) -> tuple[float, float]:
    """(max |qfrc_spring + K x|, max |qfrc_spring|) after a random displacement of every vertex joint."""
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[:] = model.qpos0 + scale * rng.standard_normal(model.nq)
    mujoco.mj_forward(model, data)
    pred = -stiffness_matrix(model) @ data.flexvert_xpos.reshape(-1, 3)
    want = np.zeros(model.nv)
    for i in range(model.nflexvert):
        b = int(model.flex_vertbodyid[i])
        adr, num = int(model.body_dofadr[b]), int(model.body_dofnum[b])
        want[adr : adr + num] = pred[i, :num]
    return float(np.abs(data.qfrc_spring - want).max()), float(np.abs(data.qfrc_spring).max())


def bending_tensor(
    kind: str, h: float = 0.01, poisson: float = 0.0, thickness: float = 1.0e-3, cells: int = 4, fixed: bool = False
) -> np.ndarray:
    """D (3 x 3, units mu t^3) with W = 1/2 kv^T D kv, kv = (kxx, kyy, 2 kxy), by exact edge counting.

    The energy is summed over the edges whose rest midpoints lie in ``cells`` x ``cells``
    periodic cells of the mesh, at least one period away from its boundary. ``fixed``
    applies ``fix_stencil_order`` first; otherwise D is the operator as MuJoCo applies it.
    """
    young = 1.0e5
    period = _PERIOD[kind] * h
    n = int(round((cells + 3) * max(period[0, 0], period[1, 1]) / h)) + 2
    model = compile_mesh(kind, n=n, h=h, young=young, poisson=poisson, thickness=thickness)
    if fixed:
        fix_stencil_order(model)
    if rest_force(model) > 1e-12 * float(np.abs(model.flex_bending).max()):
        raise ValueError(f"{kind}: the bending operator does not annihilate the flat sheet; apply fix_stencil_order first")
    rest = rest_positions(model)[:, :2]
    edges = interior_edges(model)
    if any(abs(c) > 0.0 for _, _, c in edges):
        raise AssertionError("flat rest shape expected: curved-reference coefficients must be zero")
    mid = np.array([(rest[v[0]] + rest[v[1]]) / 2.0 for v, _, _ in edges])
    lattice = np.linalg.solve(period, (mid - rest.min(axis=0)).T).T
    # Midpoints sit on a quarter-period grid; the offset 0.37 keeps them off the window's edges.
    lo = 1.0 + 0.37
    inside = np.all((lattice >= lo) & (lattice < lo + cells), axis=1)
    picked = [edges[i] for i in np.flatnonzero(inside)]
    area = cells * cells * abs(np.linalg.det(period))
    mu_t3 = young / (2.0 * (1.0 + poisson)) * thickness**3
    centre = rest.mean(axis=0)

    def w(kv: np.ndarray) -> float:
        p = rest - centre
        z = 0.5 * (kv[0] * p[:, 0] ** 2 + kv[1] * p[:, 1] ** 2) + 0.5 * kv[2] * p[:, 0] * p[:, 1]
        return sum(0.5 * z[v] @ ke @ z[v] for v, ke, _ in picked) / area / mu_t3

    eye = np.eye(3)
    d = np.zeros((3, 3))
    for i in range(3):
        d[i, i] = 2.0 * w(eye[i])
    for i in range(3):
        for j in range(i + 1, 3):
            d[i, j] = d[j, i] = w(eye[i] + eye[j]) - 0.5 * d[i, i] - 0.5 * d[j, j]
    return d


def k_direction(d: np.ndarray, phi_deg: float) -> float:
    """k = B / (mu t^3) of a cylindrical bend whose curvature runs at ``phi_deg`` from the x axis."""
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    n = np.array([c * c, s * s, 2.0 * c * s])
    return float(n @ d @ n)


def k_free_strip(d: np.ndarray, axis: str = "x") -> float:
    """k of a narrow free strip along ``axis``: bending along it, with transverse curvature and twist relaxed."""
    i = 0 if axis == "x" else 1
    rest = [1 - i, 2]
    dv = d[i, rest]
    return float(d[i, i] - dv @ np.linalg.solve(d[np.ix_(rest, rest)], dv))


def k_extremes(d: np.ndarray, step_deg: float = 0.05) -> dict:
    phis = np.arange(0.0, 180.0, step_deg)
    ks = np.array([k_direction(d, p) for p in phis])
    return {"min": float(ks.min()), "min_at_deg": float(phis[ks.argmin()]), "max": float(ks.max()), "max_at_deg": float(phis[ks.argmax()])}


def rest_force(model: mujoco.MjModel) -> float:
    """Largest per-vertex |qfrc_spring| of the flex at its rest positions (gravity plays no part in qfrc_spring)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return float(np.linalg.norm(data.qfrc_spring.reshape(-1, 3), axis=1).max())


def survey(digits: int = 6) -> dict:
    """D, k by curvature direction, its extremes and the free-strip k for each mesh (rounded to ``digits``)."""
    if mujoco.__version__ != MUJOCO_VERSION:
        raise RuntimeError(f"MuJoCo {mujoco.__version__} is installed but this survey records {MUJOCO_VERSION}: not running")
    out: dict = {
        "mujoco": MUJOCO_VERSION,
        "method": (
            "K per interior edge from the compiled flex_bending (qfrc_spring = -K x); energy of a quadratic height "
            "field summed over the edges whose rest midpoints lie in 4 x 4 periodic cells (exact edge counting); "
            "W = 1/2 kv^T D kv with kv = (kxx, kyy, 2 kxy), D in units of mu t^3. k(phi) = n^T D n, "
            "n = (cos^2, sin^2, 2 cos sin) of the curvature direction phi (perpendicular to the fold line). "
            "10 mm spacing, poisson 0, thickness 1 mm; training/studies/cloth_priors/mujoco_flex_operator.py"
        ),
        "plate_theory_k_nu0": PLATE_K_NU0,
        "meshes": {},
    }
    r = lambda x: round(float(x), digits) + 0.0  # noqa: E731  (+ 0.0 turns -0.0 into 0.0)
    for kind, fixed in [(k, False) for k in MESHES] + [("alternating", True)]:
        probe = compile_mesh(kind, n=8)
        n_rev = reversed_interior_count(probe)
        if fixed:
            fix_stencil_order(probe)
        row: dict = {
            "flat_8x8_patch": {
                "interior_edges": len(interior_edges(probe)),
                "reversed_interior_edges": n_rev,
                # 0.0 when below 1e-12 N, so round-off does not enter the record.
                "rest_force_max_n_at_young_1e5_pa_t_1mm_h_10mm": float(f"{f:.3g}") if (f := rest_force(probe)) > 1e-12 else 0.0,
            }
        }
        try:
            d = bending_tensor(kind, fixed=fixed)
        except ValueError:
            row["D_mu_t3"] = None
            row["note"] = (
                "not defined as compiled: reversed asymmetric stencils leave the flat sheet out of equilibrium, and "
                "the energy of a bend then depends on where it is centred (it grows with the window)"
            )
            out["meshes"][kind] = row
            continue
        ext = k_extremes(d)
        isotropic = ext["max"] - ext["min"] < 1e-9
        row.update(
            {
                "D_mu_t3": [[r(x) for x in line] for line in d],
                "k_by_curvature_direction_deg": {f"{a}": r(k_direction(d, a)) for a in SURVEY_DIRECTIONS_DEG},
                "k_min": r(ext["min"]),
                "k_min_at_deg": None if isotropic else round(ext["min_at_deg"], 2),
                "k_max": r(ext["max"]),
                "k_max_at_deg": None if isotropic else round(ext["max_at_deg"], 2),
                "anisotropy_max_over_min": r(ext["max"] / ext["min"]),
                "k_free_strip_x": r(k_free_strip(d, "x")),
                "k_free_strip_y": r(k_free_strip(d, "y")),
            }
        )
        out["meshes"][kind + ("_stencil_order_fixed" if fixed else "")] = row
    return out


def garment_front_panel(young: float = 1.0e5, poisson: float = 0.0, thickness: float = 1.0e-3, margin_h: float = 3.0) -> dict:
    """Decision 027's nominal youth XS front panel, laid flat as a single flex: MuJoCo 3.7.0 as compiled and fixed.

    Returns the interior and reversed edge counts, the largest rest force with and
    without ``fix_stencil_order``, and k(phi) inside the panel for both. Inside
    means edges whose rest midpoint is at least ``margin_h`` target edge lengths
    from every outline vertex; each edge carries a third of the area of its two
    triangles, so the counted area is exact for a lattice and a local average here.
    k is reported for the fixed operator only (see the module docstring).
    """
    from training.garment import mesh as gm
    from training.garment import randomize as rz

    mesh = gm.build_mesh(rz.target_params())
    tris = mesh.triangles[mesh.triangle_panel == gm.FRONT]
    used = np.unique(tris)
    remap = -np.ones(mesh.n_vertices, dtype=int)
    remap[used] = np.arange(used.size)
    pts = mesh.rest[used][:, :2]
    tri = remap[tris]
    point = " ".join(f"{x:.12g} {y:.12g} 0" for x, y in pts)
    element = " ".join(str(int(i)) for i in tri.ravel())
    xml = (
        f'<mujoco><worldbody><flexcomp name="s" type="direct" dim="2" dof="full" point="{point}" element="{element}" '
        f'mass="1" radius="0.0005"><elasticity young="{young:.9e}" poisson="{poisson}" thickness="{thickness}" '
        'elastic2d="bend"/><contact selfcollide="none" internal="false" contype="0" conaffinity="0"/></flexcomp>'
        "</worldbody></mujoco>"
    )
    out: dict = {"edge_length_m": mesh.edge_length, "vertices": int(used.size), "triangles": int(len(tri))}
    mu_t3 = young / (2.0 * (1.0 + poisson)) * thickness**3
    for label in ("as_compiled", "stencil_order_fixed"):
        model = mujoco.MjModel.from_xml_string(xml)
        rest = rest_positions(model)[:, :2]
        edges = interior_edges(model)
        if label == "as_compiled":
            out["interior_edges"] = len(edges)
            out["reversed_interior_edges"] = reversed_interior_count(model)
        else:
            fix_stencil_order(model)
            edges = interior_edges(model)
        elem = model.flex_elem.reshape(-1, 3)
        a, b, c = rest[elem[:, 0]], rest[elem[:, 1]], rest[elem[:, 2]]
        tri_area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        faces: dict[tuple[int, int], list[int]] = {}
        for f, t in enumerate(elem):
            for u, w in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                faces.setdefault((min(u, w), max(u, w)), []).append(f)
        outline = sorted({v for key, fs in faces.items() if len(fs) == 1 for v in key})
        far = []
        for v, ke, _ in edges:
            mid = 0.5 * (rest[v[0]] + rest[v[1]])
            if np.min(np.linalg.norm(rest[outline] - mid, axis=1)) >= margin_h * mesh.edge_length:
                far.append((v, ke, tri_area[faces[(min(v[0], v[1]), max(v[0], v[1]))]].sum() / 3.0))
        out[label] = {"rest_force_max_n": rest_force(model)}
        if label == "as_compiled":
            continue  # no bending factor: the flat panel is not an equilibrium (module docstring)
        area = sum(x[2] for x in far)
        centre = rest.mean(axis=0)
        ks = {}
        for phi in SURVEY_DIRECTIONS_DEG:
            n = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
            z = 0.5 * ((rest - centre) @ n) ** 2
            ks[f"{phi}"] = float(sum(z[v] @ ke @ z[v] for v, ke, _ in far) / area / mu_t3)
        out[label].update({"interior_edges_used": len(far), "k_by_curvature_direction_deg": ks})
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(garment_front_panel() if "--garment" in sys.argv else survey(), indent=2))
