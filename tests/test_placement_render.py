"""Placement renders (decision 007): the shirt prism triangulation and a small offscreen render."""

from __future__ import annotations

import os

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.studies.placement import geometry as geo
from training.studies.placement import render as rd


def _tri_area(poly, tris):
    a = 0.0
    for i, j, k in tris:
        p, q, r = poly[i], poly[j], poly[k]
        a += 0.5 * ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return a


@pytest.mark.parametrize("name", ["gildan_5000B_youth_XS", "gildan_5000_adult_S"])
def test_ear_clip_tiles_the_shirt_outline(name):
    poly = fs.outline(fs.size_candidates()[name].params)
    tris = rd.ear_clip(poly)
    assert len(tris) == len(poly) - 2
    assert _tri_area(poly, tris) == pytest.approx(geo.polygon_signed_area(poly), rel=1e-12)
    assert all(_tri_area(poly, [t]) > 0 for t in tris)  # every triangle CCW, none flipped


def test_prism_is_closed():
    poly = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    v, f = rd.prism(poly, 0.0, 0.1)
    edges = {}
    for a, b, c in f:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    assert all(edges.get((b, a), 0) == 1 for (a, b) in edges)  # every edge shared once, opposite direction


@pytest.mark.skipif(os.environ.get("BF_SKIP_RENDER") == "1", reason="rendering disabled")
def test_offscreen_render_of_the_committed_placement():
    import json

    pl = json.loads(rd.PLACEMENT_PATH.read_text())
    qs = {s: np.array(a["park_q_rad"]) for s, a in pl["arms"].items()}
    try:
        img = rd.render(pl, qs, "top", width=320, height=240)
    except Exception as e:  # no GL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {e}")
    assert img.shape == (240, 320, 3)
    assert img.std() > 5  # not a blank frame
