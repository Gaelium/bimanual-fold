"""Flex probes: front/back twins and the layer-order count (training/cloth/probes.py, decision 028)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from training.cloth import probes
from training.garment.mesh import BACK, FRONT


@pytest.fixture(scope="module")
def mesh():
    return probes.probe_mesh()


def test_every_front_only_vertex_has_a_back_twin_straight_below(mesh):
    front, back = probes.twin_pairs(mesh)
    assert len(front) == int(np.sum(mesh.vertex_panel == FRONT)) and len(front) == len(back)
    assert np.all(mesh.vertex_panel[back] == BACK) and len(set(back.tolist())) == len(back)
    assert np.allclose(mesh.rest[front, :2], mesh.rest[back, :2], atol=1e-12)
    assert np.all(mesh.rest[front, 2] > mesh.rest[back, 2])


def test_front_below_back_counts_crossed_twins(mesh):
    front, back = probes.twin_pairs(mesh)
    x = mesh.rest.copy()
    assert probes.front_below_back(x, front, back) == 0.0
    k = len(front) // 4
    x[front[:k], 2] = x[back[:k], 2] - 1e-4  # a quarter of the front layer fallen through the back
    assert probes.front_below_back(x, front, back) == pytest.approx(k / len(front))


def test_newton_probe_starts_from_settled_layers(mesh):
    """Newton's cost depends on the contacts: the probe must step it from layers resting on each other and the table.

    The first probe run (20261202-145501-B-flex-probes) stepped Newton from the stacked start, where nothing touches
    yet (front 5 mm above the back, back 2 mm above the table), and measured 0.08-0.09 s per step with no arena overflow.
    """
    from training.cloth.scene import SceneConfig, with_overrides

    cfg = with_overrides(SceneConfig(), solver="Newton", memory_mb=64)
    sc = probes.settled(mesh, cfg)
    front, _ = probes.twin_pairs(mesh)
    assert sc.data.ncon >= len(front)  # every front vertex on the back layer, every back vertex on the table
    assert int(sc.model.opt.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON)  # settled under CG, handed back with Newton
