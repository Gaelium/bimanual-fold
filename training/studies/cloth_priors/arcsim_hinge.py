"""Continuum bending rigidity B per unit of Wang et al.'s hinge coefficient k.

Wang, O'Brien and Ramamoorthi (2011, eq. 4) fit their cloths with Bridson's
hinge force ``F_i = k sin(theta/2) |E| / (h1 + h2) u_i``. ARCSim, which ships
their material files, implements it as the energy per interior edge

    E_e = k * l**2 / (2 * (A1 + A2)) * theta**2 / 4

(``bending_energy`` in ARCSim's physics.cpp; l = rest edge length, A1 + A2 =
rest areas of the two faces, theta = dihedral angle). Its gradient,
``k * l / (h1 + h2) * theta / 2 * dtheta/dx``, is eq. 4 for small angles,
because ``A1 + A2 = l (h1 + h2) / 2`` and ``u_i = dtheta/dx_i``.

A continuum plate bent to curvature kappa stores ``(B / 2) kappa**2`` per unit
area. On a regular right-triangle grid of spacing h bent across its rows, the
edges parallel to the bend axis turn by ``theta = kappa h`` (each triangle's
normal points at the middle of its chord), l = h and A1 + A2 = h**2, while the
diagonals do not turn. One such edge per cell gives ``k kappa**2 / 8`` per unit
area, so ``B = k / 4``. This module checks that numerically, and how much it
moves with the mesh shape and the bend direction, by wrapping a flat mesh on a
cylinder and summing ARCSim's energy over a window inside it.

Usage:
    python -m training.studies.cloth_priors.arcsim_hinge
"""

from __future__ import annotations

import math

import numpy as np

# Lattice vectors per unit spacing: the right-triangle grid and the equilateral grid.
LATTICES = {
    "right": ((1.0, 0.0), (0.0, 1.0)),
    "equilateral": ((1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)),
}
ANALYTIC_RIGHT_GRID = 0.25


def flat_mesh(kind: str, n: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """``n`` x ``n`` cells of the lattice, two counter-clockwise triangles per cell, centred on the origin."""
    a1, a2 = (np.array(v) * h for v in LATTICES[kind])
    ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1)], dtype=float)
    pts = ij[:, :1] * a1 + ij[:, 1:] * a2
    pts -= pts.mean(axis=0)
    idx = lambda i, j: i * (n + 1) + j  # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            tris.append((idx(i, j), idx(i + 1, j), idx(i, j + 1)))
            tris.append((idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)))
    return pts, np.array(tris)


def b_over_k(kind: str, bend_angle_deg: float, n: int = 60, h: float = 0.005, kappa: float = 5.0, window: float = 0.3) -> float:
    """B / k from ARCSim's hinge energy on a mesh wrapped on a cylinder of curvature ``kappa``.

    ``bend_angle_deg`` turns the mesh in its plane before wrapping (0: the first
    lattice vector runs across the bend). Edges are counted by their rest
    midpoint inside a disc of radius ``window * n * h`` about the centre, which
    keeps the mesh boundary out of the estimate.
    """
    pts, tris = flat_mesh(kind, n, h)
    c, s = math.cos(math.radians(bend_angle_deg)), math.sin(math.radians(bend_angle_deg))
    rest = pts @ np.array([[c, s], [-s, c]])
    x, y = rest[:, 0], rest[:, 1]
    bent = np.c_[np.sin(kappa * x) / kappa, y, (1.0 - np.cos(kappa * x)) / kappa]

    e1 = rest[tris[:, 1]] - rest[tris[:, 0]]
    e2 = rest[tris[:, 2]] - rest[tris[:, 0]]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    nrm = np.cross(bent[tris[:, 1]] - bent[tris[:, 0]], bent[tris[:, 2]] - bent[tris[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    faces_of: dict[tuple[int, int], list[int]] = {}
    for f, t in enumerate(tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            faces_of.setdefault((min(a, b), max(a, b)), []).append(f)

    radius = window * n * h
    energy = 0.0
    for (a, b), fs in faces_of.items():
        if len(fs) != 2:
            continue
        mid = 0.5 * (rest[a] + rest[b])
        if mid @ mid > radius**2:
            continue
        theta = math.acos(max(-1.0, min(1.0, float(nrm[fs[0]] @ nrm[fs[1]]))))
        l2 = float((rest[a] - rest[b]) @ (rest[a] - rest[b]))
        energy += l2 / (2.0 * (area[fs[0]] + area[fs[1]])) * theta**2 / 4.0  # k = 1
    return 2.0 * energy / (kappa**2 * math.pi * radius**2)


SURVEY_ANGLES_DEG = tuple(range(0, 180, 15))


def survey(digits: int = 4) -> dict:
    """B / k for both lattices over bend directions 0-165 deg, rounded to ``digits``.

    For the right-triangle grid, 0 and 90 deg bend along a grid axis; the
    diagonals run from (1, 0) to (0, 1) in lattice units, so at 45 deg they lie
    across the bend and at 135 deg along its axis.
    """
    out: dict = {
        "analytic_right_grid_along_an_axis": ANALYTIC_RIGHT_GRID,
        "method": (
            "mesh wrapped on a cylinder (kappa 5 /m, 5 mm spacing, 60 x 60 cells); ARCSim's bending_energy summed "
            "over edges whose rest midpoint lies within 9 cm of the centre; B / k = 2 E / (kappa^2 area). "
            "training/studies/cloth_priors/arcsim_hinge.py"
        ),
    }
    for kind in LATTICES:
        vals = {f"{a}": round(b_over_k(kind, float(a)), digits) for a in SURVEY_ANGLES_DEG}
        out[kind] = {"by_bend_direction_deg": vals, "min": min(vals.values()), "max": max(vals.values())}
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(survey(), indent=2))
