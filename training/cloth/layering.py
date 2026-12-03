"""Layering test for Gate B: the fraction of cloth vertices inside another layer (spec 6; decision 028).

Spec 6, Gate B: "After each fold, < 1% of vertices inside another layer".

Definition used here. A vertex is **inside another layer** if either
1. **shell overlap:** its distance to the mid-surface of a triangle it is not
   a corner of is below `tau` (default: decision 026's nominal fabric
   thickness, `priors.nominal("thickness")`: 0.8345 mm since PR #9 merged;
   every run of decision 028 before its review round 2 used 0.919 mm, the
   nominal of the snapshot it then had); two layers of real jersey cannot be
   closer than one thickness, and the sim keeps resting layers about one
   contact distance (2 mm with the default radii) apart; or
2. **piercing:** it is an end of an edge that passes through a triangle
   neither of its ends is a corner of. A region that has crossed through
   another layer and come to rest on the far side leaves such edges where it
   joins the rest of the cloth, so (2) catches crossings that (1) misses.

`front_below_back` (decision 027's flat-state check) is reported as well:
the fraction of front-panel vertices below their back-panel twin in a
state where nothing has been folded.

Memory. Candidate (vertex, triangle) and (edge, triangle) pairs come from a
k-d tree query with the largest triangle's radius, so one huge triangle (an
exploding cloth) makes every pair a candidate: vertices x triangles, about
4 GB on the garment. The pairs are therefore tested in chunks of at most
`PAIR_BUDGET` (or one query's candidates, at most the triangle count), which
bounds memory by a constant whatever the cloth does (2 Dec 2026: arrays sized
by an exploded cloth swapped the machine to a halt). The answer does not
depend on the chunking.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from training.cloth import priors

PAIR_BUDGET = 1 << 16  # candidate pairs tested at once (about 30 MB of temporaries)


def _point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized distance from points p to triangles (a, b, c) (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    q = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def put(mask: np.ndarray, val: np.ndarray) -> None:
        m = mask & ~done
        q[m] = val[m]
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        put((d6 >= 0) & (d5 <= d6), c)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b))
        denom = 1.0 / (va + vb + vc)
        vv, ww = vb * denom, vc * denom
        put(np.ones(len(p), dtype=bool), a + ab * vv[:, None] + ac * ww[:, None])
    return np.linalg.norm(p - q, axis=1)


def _segment_hits_triangle(p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray,
                           eps: float = 1e-12) -> np.ndarray:
    """Vectorized Moller-Trumbore: does segment p0-p1 cross triangle (a, b, c) (strictly inside both)?"""
    d = p1 - p0
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > eps
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, qv)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    return ok & (u > 0) & (v > 0) & (u + v < 1) & (t > 0) & (t < 1)


def _candidate_pairs(tree: cKDTree, queries: np.ndarray, r: float):
    """Yield (query ids, triangle ids) of the tree's points within r of each query, at most PAIR_BUDGET pairs at a time.

    Counts come first (no lists), so a chunk holds as many queries as fit the budget, and at least one.
    """
    counts = np.asarray(tree.query_ball_point(queries, r=r, return_length=True), dtype=np.int64)
    start, n = 0, len(queries)
    while start < n:
        fit = int(np.searchsorted(np.cumsum(counts[start:]), PAIR_BUDGET, side="right"))
        stop = start + max(1, fit)
        cand = tree.query_ball_point(queries[start:stop], r=r)
        qi = np.repeat(np.arange(start, stop), [len(cc) for cc in cand])
        ti = np.fromiter((t for cc in cand for t in cc), dtype=int, count=len(qi))
        yield qi, ti
        start = stop


def inside_other_layer(positions: np.ndarray, triangles: np.ndarray, tau: float | None = None) -> dict:
    """Per-vertex 'inside another layer' flags and their fraction (module docstring)."""
    x = np.asarray(positions, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    tau = priors.nominal("thickness") if tau is None else float(tau)
    n = len(x)
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    cen = (a + b + c) / 3.0
    rad = np.max(np.linalg.norm(np.stack([a, b, c], 1) - cen[:, None], axis=2), axis=1)
    tree = cKDTree(cen)
    rmax = float(rad.max()) if len(rad) else 0.0
    # (1) shell overlap: vertex vs triangles within tau that do not have it as a corner
    shell = np.zeros(n, dtype=bool)
    dmin = float("inf")
    for vi, ti in _candidate_pairs(tree, x, rmax + tau):
        keep = ~(tri[ti] == vi[:, None]).any(axis=1)
        vi, ti = vi[keep], ti[keep]
        if len(vi):
            dist = _point_triangle_distance(x[vi], a[ti], b[ti], c[ti])
            shell[vi[dist < tau]] = True
            dmin = min(dmin, float(dist.min()))
    # (2) piercing edges
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e.sort(axis=1)
    e = np.unique(e, axis=0)
    mid = 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    half = 0.5 * np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    edge_hit = np.zeros(len(e), dtype=bool)
    for ei, tj in _candidate_pairs(tree, mid, rmax + float(half.max() if len(half) else 0.0)):
        share = (tri[tj] == e[ei, 0][:, None]).any(axis=1) | (tri[tj] == e[ei, 1][:, None]).any(axis=1)
        ei, tj = ei[~share], tj[~share]
        if len(ei):
            edge_hit[ei[_segment_hits_triangle(x[e[ei, 0]], x[e[ei, 1]], a[tj], b[tj], c[tj])]] = True
    pierce = np.zeros(n, dtype=bool)
    pierce[e[edge_hit].ravel()] = True
    inside = shell | pierce
    return {
        "fraction": float(inside.mean()) if n else 0.0,
        "shell_fraction": float(shell.mean()) if n else 0.0,
        "pierce_fraction": float(pierce.mean()) if n else 0.0,
        "piercing_edges": int(edge_hit.sum()),
        "min_distance_m": dmin,
        "tau_m": tau,
        "flags": inside,
    }
