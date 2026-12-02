"""Flex probes: front/back twins and the layer-order count (training/cloth/probes.py, decision 028)."""

from __future__ import annotations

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
