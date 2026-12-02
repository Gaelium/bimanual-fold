"""Reach maps of the placement study (decision 007): grid indexing, erosion, margins, and cells solved for real."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from training.kinematics import grasp
from training.kinematics.ik import rotvec_from_matrix
from training.studies.placement import reach_map as rm


def test_polar_index_hits_grid_centres():
    for i in (0, 7, 30, len(rm.R_GRID_M) - 1):
        for j in (0, 17, 40, len(rm.PHI_GRID_DEG) - 1):
            r, phi = rm.R_GRID_M[i], math.radians(rm.PHI_GRID_DEG[j])
            ii, jj, inside = rm.polar_index(np.array([[r * math.cos(phi), r * math.sin(phi)]]))
            assert (ii[0], jj[0], inside[0]) == (i, j, True)
    _, _, inside = rm.polar_index(np.array([[0.0, 0.0], [0.7, 0.0]]))
    assert not inside.any()


def test_lookup_is_false_outside_the_radial_grid():
    t = np.ones((len(rm.R_GRID_M), len(rm.PHI_GRID_DEG)), bool)
    assert rm.lookup(t, np.array([[0.2, 0.1]]))[0]
    assert not rm.lookup(t, np.array([[0.01, 0.0], [0.62, 0.0]])).any()


def test_erode_removes_one_ring_and_wraps_in_azimuth():
    nr, nphi = len(rm.R_GRID_M), len(rm.PHI_GRID_DEG)
    t = np.zeros((nr, nphi), bool)
    t[10:20, :] = True  # a full annulus: azimuth wraps, so only the radial edges erode
    e = rm.erode(t)
    assert e[11:19, :].all() and not e[10].any() and not e[19].any()
    t2 = np.zeros((nr, nphi), bool)
    t2[10:15, 70:72] = True
    t2[10:15, 0:3] = True  # block across the -180/+175 seam
    e2 = rm.erode(t2)
    assert e2[11:14, 71].all() and e2[11:14, 0:2].all() and not e2[11:14, 2].any()
    single = np.zeros((nr, nphi), bool)
    single[5, 5] = True
    assert not rm.erode(single).any()


def test_reach_margin_of_an_annulus():
    rr = np.array(rm.R_GRID_M)
    t = np.repeat(((rr >= 0.15) & (rr <= 0.35))[:, None], len(rm.PHI_GRID_DEG), axis=1)
    m = rm.reach_margin(t, np.array([[0.0, -0.25], [0.30, 0.0], [0.0, 0.40]]))
    # edges lie half a step outside the last good cells: 0.145 and 0.355 m
    assert m[0] == pytest.approx(0.105, abs=1e-9)
    assert m[1] == pytest.approx(0.055, abs=1e-9)
    assert m[2] == 0.0


@pytest.fixture(scope="module")
def worker():
    rm._init_worker()
    return rm._W


def _check_pose(w, cell, target, rot):
    ik = w["ik"]
    p, r = ik.fk(cell["q"])
    assert np.linalg.norm(p - target) <= ik.config.pos_tol + 1e-12
    assert np.linalg.norm(rotvec_from_matrix(rot @ r.T)) <= ik.config.rot_tol + 1e-12
    assert np.all(cell["q"] >= ik.lo - 1e-12) and np.all(cell["q"] <= ik.hi + 1e-12)


def test_top_down_cell_inside_reach(worker):
    fam = rm.FAMILIES["td_pick"]
    psi = math.radians(30)
    cell = rm.solve_cell(fam, 0.25, math.radians(-90), psi)
    assert cell is not None
    _check_pose(worker, cell, np.array([0.0, -0.25, rm.TOP_DOWN_PICK_Z_M]), grasp.top_down(psi))
    assert cell["table_min"] >= 0.005  # fin clear of the table by the margin
    assert worker["self"].free(cell["q"])
    assert cell["sigma_min"] > 0 and cell["joint_margin"] >= 0


def test_top_down_cell_beyond_reach_is_refused(worker):
    # decision 006: no top-down solution past 0.34 m under the planning limits
    assert rm.solve_cell(rm.FAMILIES["td_pick"], 0.42, math.radians(-90), 0.0) is None


def test_scoop_cell_touches_the_table_within_the_allowance(worker):
    fam = rm.FAMILIES["scoop30"]
    phi = math.radians(-90)
    cell = rm.solve_cell(fam, 0.45, phi, phi)  # heading radially outward
    assert cell is not None
    z = rm.family_tcp_z(fam, worker["rig"].model, phi)
    _check_pose(worker, cell, np.array([0.0, -0.45, z]), rm.family_rotation(fam, phi))
    assert -0.003 <= cell["table_min"] <= 0.0  # the fin is the lowest geom: at most 3 mm in


def test_tilted_pinch_keeps_the_fin_above_the_margin(worker):
    fam = rm.FAMILIES["tilt60"]
    m = worker["rig"].model
    rot = rm.family_rotation(fam, 0.0)
    z = rm.family_tcp_z(fam, m)
    assert z + grasp.fin_lowest_offset(m, "left_", rot) == pytest.approx(rm.TILT_FIN_Z_M, abs=1e-12)
    cell = rm.solve_cell(fam, 0.30, math.radians(-90), math.radians(-90))
    assert cell is not None and cell["table_min"] >= 0.005


def test_weighted_sigma_min_matches_numpy(worker):
    ik = worker["ik"]
    q = (ik.lo + ik.hi) / 2
    s = rm.weighted_sigma_min(ik, q)
    p, _ = ik.fk(q)
    jp, jr = np.zeros((3, ik.model.nv)), np.zeros((3, ik.model.nv))
    mujoco.mj_jac(ik.model, ik.data, jp, jr, p, ik.body)
    a = np.vstack([jp[:, ik.dadr], 0.1 * jr[:, ik.dadr]])
    assert s == pytest.approx(np.linalg.svd(a, compute_uv=False).min(), rel=1e-12)
