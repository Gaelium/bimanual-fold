"""The full-arm executor's attachment grasp: the cloth jaw's grasp volume from the CAD export, and which vertices it
catches (training/executor/jaw.py; decision 045). Synthetic vertex sets only: one layer, two layers, a fold edge,
empty, and a tilted pinch; no cloth simulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hardware.gripper.cad import params as P
from training.executor import jaw as J
from training.kinematics import grasp as kgrasp

LAYER_Z = (0.0015, 0.0040)  # vertex heights of two flat layers on the table (sphere radius; decision 027's stack)


@pytest.fixture(scope="module")
def jaw():
    return J.cloth_jaw()


def jaw_frame_at(jaw, xy, tilt_deg=90.0, yaw=0.0, tip_z=0.0):
    """Origin and rotation of the jaw frame F with the lower fingertip's outer edge at (xy, tip_z)."""
    r = kgrasp.grasp_rotation(yaw, math.radians(tilt_deg))
    tip_f = np.asarray(J.LOWER_TIP_F)
    origin = np.array([xy[0], xy[1], tip_z]) - r @ tip_f
    return origin, r


def grid_layer(z, half=0.05, step=0.002):
    xs = np.arange(-half, half + 1e-9, step)
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)])


def test_volume_is_the_closed_jaw_region_measured_on_the_cad_export(jaw):
    """Between the lower finger's grip plane and the upper finger's facing surfaces (pad, and the bare front face
    0.5 mm behind it), over their common height and width, measured on hardware/gripper/stl."""
    assert jaw.grip_x == pytest.approx(P.GRIP_X / 1000.0)
    assert jaw.aperture == pytest.approx(P.APERTURE / 1000.0)
    assert jaw.z_hi == pytest.approx(P.TIP_Z / 1000.0)  # the tips: both faces end at z = 104 mm
    assert jaw.z_lo == pytest.approx(0.0845, abs=1e-6)  # the upper finger's front face starts at z = 84.5 mm
    assert jaw.half_y == pytest.approx(P.FINGER_HALF_Y / 1000.0)
    lo, hi = jaw.volume(jaw.aperture)
    assert hi[0] - lo[0] == pytest.approx(0.048)  # the open gap
    assert hi[2] - lo[2] == pytest.approx(0.0195)
    lo2, hi2 = jaw.volume(0.010)  # a narrower opening narrows only the closing-axis extent
    assert hi2[0] - lo2[0] == pytest.approx(0.010) and lo2[0] == lo[0] and (hi2[1:] == hi[1:]).all()


def test_empty_nothing_inside(jaw):
    o, r = jaw_frame_at(jaw, (0.0, 0.0))
    far = grid_layer(LAYER_Z[0]) + np.array([0.3, 0.0, 0.0])  # cloth 30 cm away
    ids, _ = J.caught(far, o, r, jaw, jaw.aperture)
    assert ids.size == 0
    ids, _ = J.caught(np.zeros((0, 3)), o, r, jaw, jaw.aperture)
    assert ids.size == 0


def test_one_layer_top_down_catches_exactly_the_footprint(jaw):
    o, r = jaw_frame_at(jaw, (0.0, 0.0))
    x = grid_layer(LAYER_Z[0])
    ids, local = J.caught(x, o, r, jaw, jaw.aperture)
    lo, hi = jaw.volume(jaw.aperture)
    loc_all = (x - o) @ r
    expect = np.flatnonzero(np.all((loc_all >= lo) & (loc_all <= hi), axis=1))
    assert ids.size > 0 and np.array_equal(np.sort(ids), expect)
    assert np.allclose(local, loc_all[ids])
    # the footprint on the table: from the grip plane across the 48 mm opening, 24 mm wide
    w = x[ids]
    assert w[:, 0].max() - w[:, 0].min() <= 0.048 + 1e-9 and w[:, 1].max() - w[:, 1].min() <= 0.024 + 1e-9


def test_two_layers_both_caught_with_the_tip_on_the_table(jaw):
    o, r = jaw_frame_at(jaw, (0.0, 0.0))
    a, b = grid_layer(LAYER_Z[0]), grid_layer(LAYER_Z[1])
    x = np.vstack([a, b])
    ids, _ = J.caught(x, o, r, jaw, jaw.aperture)
    lower = ids[ids < len(a)]
    upper = ids[ids >= len(a)]
    assert lower.size > 0 and upper.size == lower.size  # the same footprint in each layer


def test_layers_above_the_volume_are_not_caught_and_the_tip_height_decides(jaw):
    """Geometry decides the layers: tips held 3 mm up catch the upper layer only."""
    a, b = grid_layer(LAYER_Z[0]), grid_layer(LAYER_Z[1])
    x = np.vstack([a, b])
    o, r = jaw_frame_at(jaw, (0.0, 0.0), tip_z=0.003)
    ids, _ = J.caught(x, o, r, jaw, jaw.aperture)
    assert ids.size > 0 and ids.min() >= len(a)
    high = grid_layer(0.025)  # a layer 25 mm up lies above the 19.5 mm deep volume
    o, r = jaw_frame_at(jaw, (0.0, 0.0))
    assert J.caught(high, o, r, jaw, jaw.aperture)[0].size == 0


def test_fold_edge_caught_only_where_it_lies_inside(jaw):
    """A layer folded over at x = 0.01 (a U in the x-z plane, 6 mm tall): the jaw over the edge catches the vertices of
    both legs and the bend that lie inside the volume, and none outside it."""
    t = np.linspace(0, math.pi, 25)
    edge_x, rad = 0.01, 0.003
    bend = np.column_stack([edge_x + rad * np.sin(t), np.zeros_like(t), LAYER_Z[0] + rad - rad * np.cos(t)])
    legs = []
    for z in (LAYER_Z[0], LAYER_Z[0] + 2 * rad):
        xs = np.arange(-0.06, edge_x, 0.002)
        legs.append(np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, z)]))
    x = np.vstack([*legs, bend])
    x = np.vstack([x + np.array([0, dy, 0]) for dy in np.arange(-0.03, 0.0301, 0.003)])
    o, r = jaw_frame_at(jaw, (0.0, 0.0))  # the grip plane at x = 0 - (tip outer edge offset), the opening toward +x
    ids, local = J.caught(x, o, r, jaw, jaw.aperture)
    lo, hi = jaw.volume(jaw.aperture)
    inside = np.all((((x - o) @ r) >= lo) & (((x - o) @ r) <= hi), axis=1)
    assert np.array_equal(np.sort(ids), np.flatnonzero(inside))
    caught = x[ids]
    assert (np.abs(caught[:, 1]) <= jaw.half_y + 1e-12).all()  # only within the fingers' width
    assert np.isclose(caught[:, 2], LAYER_Z[0]).any() and np.isclose(caught[:, 2], LAYER_Z[0] + 2 * rad).any()
    assert (caught[:, 0] <= edge_x + rad + 1e-12).all()


def test_tilted_pinch_with_the_tip_on_the_table_reaches_the_bottom_layer(jaw):
    """Connor's 4 Dec amendment: at every pick pitch down to 50 deg, with the fingertip on the table, the volume reaches a
    single layer lying on the table (here: vertices at the bottom layer's height)."""
    for tilt in range(90, 49, -5):
        o, r = jaw_frame_at(jaw, (0.0, 0.0), tilt_deg=tilt, yaw=0.3)
        ids, _ = J.caught(grid_layer(LAYER_Z[0]), o, r, jaw, jaw.aperture)
        assert ids.size > 0, tilt


def test_gather_moves_offsets_onto_the_grip_plane(jaw):
    local = np.array([[jaw.grip_x + 0.03, 0.005, 0.09], [jaw.grip_x, -0.004, 0.1]])
    g0 = J.gather(local, jaw, 0.0)
    g1 = J.gather(local, jaw, 1.0)
    gh = J.gather(local, jaw, 0.5)
    assert np.allclose(g0, local)
    assert np.allclose(g1[:, 0], jaw.grip_x) and np.allclose(g1[:, 1:], local[:, 1:])
    assert gh[0, 0] == pytest.approx(jaw.grip_x + 0.015)
