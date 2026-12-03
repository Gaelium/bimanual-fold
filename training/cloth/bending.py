"""Two repairs to MuJoCo 3.7.0's 2-D flex bending on the garment mesh, and a rest-force check (decision 028).

1. Stencil order (found by decision 026, PR #9). MuJoCo 3.7.0 builds each
   interior edge's bending data (a 4 x 4 matrix K and a curved-reference
   coefficient b) in the vertex order of the first triangle that lists the
   edge (`CreateFlapStencil`, user_mesh.cc), but `mj_passive` applies them in
   `flex_edge`'s sorted order (engine_passive.c). Where the orders differ,
   rows/columns 0 and 1 of K are swapped relative to the vertices they act
   on, and the curved-reference term changes sign (it is b times the
   gradient of the triple product (x1-x0).((x2-x0)x(x3-x0)), which is odd
   under swapping x0 and x1). `fix_stencil_order` permutes K back and
   negates b on exactly those edges. It reads the current order from the
   model (decision 026's test: with K = S c c^T, sum_i c_i x_i over the rest
   flap has no component along the edge in the order the stencil was built)
   and cross-checks it against a replay of `CreateFlapStencil`, so a second
   call changes nothing.

2. Seam hinges. Decision 027's garment is two stacked panels sewn along
   eight seams. An edge on a seam has one front and one back triangle: its
   rest flap is a hairpin fold (front layer 5 mm above the back, seam vertex
   halfway). MuJoCo's curved-reference term does not cancel the rest force
   of such a flap (decision 028, evidence: up to 1.7e-3 N, about three times
   a vertex's weight, after the order fix). `hinge_seams` zeroes the bending
   data of those seam edges, so each seam bends freely, like a pressed fold
   with no stiffness. `seam_band` zeroes every stencil that touches a seam
   vertex instead (no rest force at all, but no bending in a one-edge band
   along every seam).

The same patches must be applied to `flex_bending` after compiling in any
other MuJoCo build that loads the same MJCF (for example Simulo's WASM); the
MJCF cannot express them.
"""

from __future__ import annotations

import mujoco
import numpy as np

_PERM = [1, 0, 2, 3]
_LOCAL_EDGES = ((1, 2), (2, 0), (0, 1))  # user_mesh.cc, 2-D element edges


def _flex_slices(model: mujoco.MjModel, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(global edge ids, local (edge0, edge1, flap0, flap1) per edge, local triangles) of flex f."""
    eadr, enum = int(model.flex_edgeadr[f]), int(model.flex_edgenum[f])
    edge = model.flex_edge.reshape(-1, 2)[eadr:eadr + enum]
    flap = model.flex_edgeflap.reshape(-1, 2)[eadr:eadr + enum]
    tadr, tnum = int(model.flex_elemdataadr[f]), int(model.flex_elemnum[f])
    tri = model.flex_elem[tadr:tadr + 3 * tnum].reshape(-1, 3)
    return np.arange(eadr, eadr + enum), np.column_stack([edge, flap]), tri


def rest_positions(model: mujoco.MjModel, f: int = 0) -> np.ndarray:
    """Flex f's vertex positions at qpos0 (its reference shape for a flexcomp with dof='full')."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_flex(model, data)
    adr, num = int(model.flex_vertadr[f]), int(model.flex_vertnum[f])
    return data.flexvert_xpos[adr:adr + num].copy()


def replayed_reversed_edges(model: mujoco.MjModel, f: int = 0) -> np.ndarray:
    """Global ids of interior edges whose stencil was built with the edge's vertices in the opposite order to flex_edge."""
    ids, v, tri = _flex_slices(model, f)
    first: dict[tuple[int, int], int] = {}
    for t in tri:
        for a, b in _LOCAL_EDGES:
            u, w = int(t[a]), int(t[b])
            first.setdefault((min(u, w), max(u, w)), u)
    out = [ids[i] for i in range(len(ids)) if v[i, 3] >= 0 and first[(int(v[i, 0]), int(v[i, 1]))] != int(v[i, 0])]
    return np.array(out, dtype=int)


def misordered_edges(model: mujoco.MjModel, f: int = 0, rtol: float = 1e-9) -> np.ndarray:
    """Global ids of interior edges whose stored K is applied with its edge vertices swapped (read from the model)."""
    ids, v, _ = _flex_slices(model, f)
    x = rest_positions(model, f)
    bend = model.flex_bending.reshape(-1, 17)
    out = []
    for i, e in enumerate(ids):
        if v[i, 3] < 0:
            continue
        k = bend[e, :16].reshape(4, 4)
        j = int(np.argmax(np.abs(np.diag(k))))
        scale = float(np.abs(k[j]).max())
        if scale == 0.0:
            continue
        c = k[j] / scale
        along = x[v[i, 1]] - x[v[i, 0]]
        length = float(np.linalg.norm(along))
        if abs(float((c @ x[v[i]]) @ along)) / length > rtol * float(np.abs(c).max()) * length:
            out.append(int(e))
    return np.array(out, dtype=int)


def fix_stencil_order(model: mujoco.MjModel, f: int = 0) -> int:
    """Permute K and negate b on every misordered interior edge, in place; returns how many. Idempotent."""
    if int(model.flex_dim[f]) != 2:
        raise ValueError(f"flex {f} is not 2-D")
    ids = misordered_edges(model, f)
    unexpected = sorted(set(ids.tolist()) - set(replayed_reversed_edges(model, f).tolist()))
    if unexpected:
        raise ValueError(f"{len(unexpected)} misordered edges are not reversed in CreateFlapStencil's order: not changing the model")
    bend = np.array(model.flex_bending).reshape(-1, 17)
    for e in ids:
        bend[e, :16] = bend[e, :16].reshape(4, 4)[np.ix_(_PERM, _PERM)].ravel()
        bend[e, 16] = -bend[e, 16]
    model.flex_bending[:] = bend.reshape(model.flex_bending.shape)
    return int(ids.size)


def seam_edges(model: mujoco.MjModel, triangle_panel: np.ndarray, f: int = 0) -> np.ndarray:
    """Global ids of interior edges whose two triangles lie on different panels (the seams)."""
    ids, v, tri = _flex_slices(model, f)
    owner: dict[tuple[int, int], list[int]] = {}
    for t, (a, b, c) in enumerate(tri):
        for u, w in ((a, b), (b, c), (c, a)):
            owner.setdefault((min(int(u), int(w)), max(int(u), int(w))), []).append(t)
    out = []
    for i, e in enumerate(ids):
        if v[i, 3] < 0:
            continue
        tris = owner[(int(v[i, 0]), int(v[i, 1]))]
        if len({int(triangle_panel[t]) for t in tris}) > 1:
            out.append(int(e))
    return np.array(out, dtype=int)


def seam_band_edges(model: mujoco.MjModel, seam_vertices: np.ndarray, f: int = 0) -> np.ndarray:
    """Global ids of interior edges whose 4-vertex stencil touches a seam vertex."""
    ids, v, _ = _flex_slices(model, f)
    sv = np.zeros(int(model.flex_vertnum[f]), dtype=bool)
    sv[np.asarray(seam_vertices, dtype=int)] = True
    inner = v[:, 3] >= 0
    touch = inner & sv[np.where(v < 0, 0, v)].any(axis=1)
    return ids[touch]


def zero_bending(model: mujoco.MjModel, edge_ids: np.ndarray) -> int:
    bend = np.array(model.flex_bending).reshape(-1, 17)
    bend[np.asarray(edge_ids, dtype=int)] = 0.0
    model.flex_bending[:] = bend.reshape(model.flex_bending.shape)
    return int(len(edge_ids))


def max_rest_force(model: mujoco.MjModel, f: int = 0) -> float:
    """Largest |qfrc_spring| on one of flex f's vertices at qpos0 (N): the bending force on the rest shape."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    adr, num = int(model.flex_vertadr[f]), int(model.flex_vertnum[f])
    bodies = model.flex_vertbodyid[adr:adr + num]
    dof = model.body_dofadr[bodies][:, None] + np.arange(3)
    return float(np.linalg.norm(data.qfrc_spring[dof], axis=1).max())
