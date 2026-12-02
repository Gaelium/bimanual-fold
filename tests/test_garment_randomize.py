"""Seeded garment randomization and the initial-state perturbations (decision 027)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment import mesh as gm
from training.garment import perturb as pt
from training.garment import randomize as rz
from training.garment import tier1
from training.seeds import HELDOUT_PATH, ReservedSeedError

RND = rz.load_randomization()
BASE = rz.target_params()
SEEDS = (0, 1, 2, 3, 6, 7, 1_999_999_999)


@lru_cache(maxsize=None)
def garment(seed: int, perturbation: bool = True) -> gm.GarmentMesh:
    return rz.sample_garment(seed, perturbation=perturbation)


def test_target_is_youth_xs() -> None:
    assert RND["target_size"]["candidate"] == "gildan_5000B_youth_XS"
    assert BASE == fs.size_candidates()["gildan_5000B_youth_XS"].params


@pytest.mark.parametrize("seed", SEEDS)
def test_deterministic_per_seed(seed: int) -> None:
    a = garment(seed)
    b = rz.sample_garment(seed)
    np.testing.assert_array_equal(a.rest, b.rest)
    np.testing.assert_array_equal(a.initial, b.initial)
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert json.dumps(a.meta, sort_keys=True) == json.dumps(b.meta, sort_keys=True)
    assert a.meta["seed"] == seed and isinstance(a.meta["seed"], int)


def test_seeds_differ() -> None:
    a, b = garment(0), garment(1)
    assert a.meta["size_scale"] != b.meta["size_scale"]
    assert a.meta["proportion_factors"] != b.meta["proportion_factors"]


def _heldout_sample() -> list[int]:
    data = json.loads(HELDOUT_PATH.read_text())
    return [v["seeds"][0] for v in data["sets"].values()]


@pytest.mark.parametrize(
    "seed", [2_000_000_000, 2_147_483_646, 2**31, -1, *_heldout_sample(), 1.0, True, "7", np.float64(3.0)]
)
def test_reserved_and_invalid_seeds_rejected(seed: object) -> None:
    with pytest.raises(ReservedSeedError):
        rz.sample_garment(seed)


@pytest.mark.parametrize("seed", SEEDS)
def test_size_matches_tier1_start(seed: int) -> None:
    """The size scale is training_rng(seed)'s first draw, as in tier1.sample_tier1_start."""
    g = garment(seed)
    assert g.meta["size_scale"] == tier1.sample_tier1_start(seed, BASE).size_scale
    lo, hi = fs.size_scale_range()
    assert lo <= g.meta["size_scale"] <= hi


def test_proportions_in_range_and_valid_over_many_seeds() -> None:
    f = RND["proportions"]["factors"]
    angles = []
    for seed in range(2000):
        rng = rz._streams(seed)[0]
        factors = rz.sample_proportions(rng, RND)
        assert set(factors) == set(rz.PROPORTION_FIELDS)
        for k, v in factors.items():
            assert f[k][0] <= v <= f[k][1]
        for s in (0.9, 1.1):
            p = rz.apply_proportions(BASE.scaled(s), factors)  # validates
            angles.append(fs.sleeve_angle(p))
    assert 0 < min(angles) and max(angles) < math.pi / 2


def test_extreme_shirts_mesh_in_range() -> None:
    """Corners of the randomization box (smallest and largest) still give 1,000-2,000 vertices."""
    f = RND["proportions"]["factors"]
    for s, pick in ((0.9, 0), (1.1, 1)):
        p = rz.apply_proportions(BASE.scaled(s), {k: v[pick] for k, v in f.items()})
        m = gm.build_mesh(p)
        st = gm.mesh_stats(m)
        assert 1000 <= st["n_vertices"] <= 2000
        assert st["euler_characteristic"] == -2 and st["n_boundary_loops"] == 4


@pytest.mark.parametrize("seed", SEEDS)
def test_vertex_count_and_topology_for_random_shirts(seed: int) -> None:
    m = garment(seed)
    st = gm.mesh_stats(m)
    assert 1000 <= st["n_vertices"] <= 2000
    assert st["euler_characteristic"] == -2 and st["n_boundary_loops"] == 4
    for name, ids in m.keypoints.items():
        k = fs.keypoints(m.params)[name]
        for side in ("front", "back"):
            if ids[side] is not None:
                assert np.linalg.norm(m.rest[ids[side], :2] - k) < 1e-9


def test_perturbation_flag_keeps_the_shirt() -> None:
    for seed in SEEDS:
        a, b = garment(seed, True), garment(seed, False)
        assert a.meta["proportion_factors"] == b.meta["proportion_factors"]
        np.testing.assert_array_equal(a.rest, b.rest)
        np.testing.assert_array_equal(b.initial, b.rest)
        assert b.meta["wrinkles"] == [] and b.meta["tuck"] is None


def test_wrinkle_and_tuck_draws() -> None:
    m = garment(0, False)
    counts, tucks = [], []
    for seed in range(400):
        _, wr, tr = rz._streams(seed)
        ridges = rz.sample_ridges(wr, m, RND)
        counts.append(len(ridges))
        for r in ridges:
            r.validate()
            assert RND["wrinkles"]["width_m"][0] <= r.width <= RND["wrinkles"]["width_m"][1]
            assert r.amplitude <= RND["wrinkles"]["amplitude_m"][1]
            assert r.amplitude * math.pi / r.width <= RND["wrinkles"]["max_slope"] + 1e-12
        t = rz.sample_tuck(tr, m, RND)
        tucks.append(None if t is None else t.target)
    assert set(counts) == {1, 2, 3}
    n_tuck = sum(t is not None for t in tucks)
    assert 0.4 < n_tuck / len(tucks) < 0.6  # probability 0.5
    assert {t for t in tucks if t} == set(pt.TUCK_TARGETS)


def test_straight_ridge_is_an_isometry() -> None:
    m = garment(0, False)
    r = pt.Ridge((0.02, -0.03), 0.4, 0.08, 1e3, 0.008)
    pos = pt.ridge_map(r, m.rest)
    e = m.edges()
    front = (m.vertex_panel[e] == gm.FRONT).all(axis=1)
    l0 = np.linalg.norm(m.rest[e[front, 0]] - m.rest[e[front, 1]], axis=1)
    l1 = np.linalg.norm(pos[e[front, 0]] - pos[e[front, 1]], axis=1)
    assert np.abs(l1 / l0 - 1).max() < 0.02  # chords of a curved crest; the crest itself keeps length
    assert pos[:, 2].max() > m.rest[:, 2].max() + 0.007
    assert (pos[:, 2] >= m.rest[:, 2] - 1e-12).all()


@pytest.mark.parametrize("seed", range(12))
def test_wrinkles_small_strain_layers_kept(seed: int) -> None:
    m0 = garment(seed, False)
    _, wr, _ = rz._streams(seed)
    m = replace(m0, initial=pt.perturb(m0, rz.sample_ridges(wr, m0, RND), None))
    s = gm.strain(m)
    # These bounds hold for seeds 0-11; they are not a property of the generator
    # (run 20261202-084952-B-garment-mesh saw up to +-7.2% over its 101 untucked seeds).
    assert s["max"] < 0.05 and s["min"] > -0.08, s
    assert m.initial[:, 2].min() >= m.config.back_height - 1e-12
    # Every front vertex stays over the back vertex below it, by the full gap.
    fi = np.where(m.vertex_panel == gm.FRONT)[0]
    bi = np.where(m.vertex_panel == gm.BACK)[0]
    twin = {tuple(np.round(m.rest[i, :2], 12)): i for i in bi}
    pairs = [(i, twin[tuple(np.round(m.rest[i, :2], 12))]) for i in fi if tuple(np.round(m.rest[i, :2], 12)) in twin]
    assert len(pairs) > 0.9 * len(fi)
    f, b = np.array(pairs).T
    np.testing.assert_allclose(m.initial[f, 2] - m.initial[b, 2], m.config.layer_gap, atol=1e-12)


@pytest.mark.parametrize("target", pt.TUCK_TARGETS)
def test_tuck_folds_the_flap_under(target: str) -> None:
    m = garment(0, False)
    k = {n: m.rest[v["front"], :2] for n, v in m.keypoints.items() if v["front"] is not None}
    side = target.split("_")[1]
    if target.startswith("sleeve"):
        p1, p2 = k[f"shoulder_{side}"], k[f"armpit_{side}"]
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        n = np.array([-d[1], d[0]])
        if (k[f"sleeve_tip_{side}"] - p1) @ n < 0:
            n = -n
        t = pt.Tuck(target, tuple(0.5 * (p1 + p2)), tuple(n))
        tip = m.keypoints[f"sleeve_tip_{side}"]["front"]
    else:
        inward = np.array([-1.0 if side == "right" else 1.0, 1.0]) / math.sqrt(2)
        t = pt.Tuck(target, tuple(k[f"hem_{side}"] + 0.07 * inward), tuple(-inward))
        tip = m.keypoints[f"hem_{side}"]["front"]
    flap = pt.flap_vertices(m, t)
    assert flap[tip] and 0 < flap.sum() < m.n_vertices / 4
    pos = pt.apply_tuck(m, t)
    g, zb = m.config.layer_gap, m.config.back_height
    assert pos[:, 2].min() >= zb - 1e-12
    # Under the shirt the flap's front layer is at the bottom, its seams half a gap and its back a gap above.
    expect = {gm.FRONT: zb, gm.SEAM: zb + 0.5 * g, gm.BACK: zb + g}[int(m.vertex_panel[tip])]
    assert math.isclose(pos[tip, 2], expect, abs_tol=1e-9)
    beyond = flap & (((m.rest[:, :2] - np.asarray(t.point)) @ np.asarray(t.normal)) > math.pi * 1.5 * g)
    for panel, z in ((gm.FRONT, zb), (gm.SEAM, zb + 0.5 * g), (gm.BACK, zb + g)):
        sel = beyond & (m.vertex_panel == panel)
        np.testing.assert_allclose(pos[sel, 2], z, atol=1e-9)
    # It lies on the shirt's side of the fold line now.
    assert (pos[tip, :2] - np.asarray(t.point)) @ np.asarray(t.normal) < 0
    # Away from the fold the shirt is untouched.
    far = np.linalg.norm(m.rest[:, :2] - np.asarray(t.point), axis=1) > 0.30
    np.testing.assert_array_equal(pos[far], m.rest[far])
    mm = replace(m, initial=pos)
    s = gm.strain(mm)
    assert s["max"] < 0.6, s


def test_tuck_rejects_a_line_that_cuts_no_flap() -> None:
    m = garment(0, False)
    with pytest.raises(ValueError):
        pt.flap_vertices(m, pt.Tuck("hem_right", (-0.05, 0.0), (1.0, 0.0)))  # more than half the shirt
    with pytest.raises(ValueError):
        pt.flap_vertices(m, pt.Tuck("hem_right", (0.0, 0.0), (-1.0, 0.0)))  # keypoint on the wrong side
    with pytest.raises(ValueError):
        pt.Tuck("collar", (0.0, 0.0), (1.0, 0.0)).validate()


def test_randomization_file_is_well_formed(tmp_path) -> None:
    data = json.loads(rz.RANDOMIZATION_PATH.read_text())
    assert "UNVERIFIED" in data["status"] and data["tuck"]["probability"] == 0.5
    bad = dict(data)
    bad["proportions"] = {"factors": {**data["proportions"]["factors"], "body_length": [1.01, 1.05]}}
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        rz.load_randomization(p)
