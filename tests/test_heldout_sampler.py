"""The evaluation runner's held-out start sampler (training/eval/heldout_sampler.py; Gate B parity, decision 040)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.eval import heldout_sampler as hs
from training.garment import randomize as rz
from training.garment import tier1
from training.seeds import HELDOUT_PATH, ReservedSeedError, training_rng, training_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT = json.loads(HELDOUT_PATH.read_text())
GATE = "gateB_parity"
GATE_SEEDS = [int(s) for s in HELDOUT["sets"][GATE]["seeds"]]
MESH_2K = sweep.candidate_mesh("emp256_m0.5_2k")


def _same_garment(a, b) -> None:
    for f in ("rest", "initial", "triangles", "vertex_panel", "triangle_panel"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    assert a.params == b.params and a.config == b.config and a.edge_length == b.edge_length
    assert a.keypoints == b.keypoints and a.seams == b.seams and a.openings == b.openings
    assert json.dumps(a.meta, sort_keys=True, default=str) == json.dumps(b.meta, sort_keys=True, default=str)


@pytest.mark.parametrize("seed,mesh_config", [(1000, MESH_2K), (1001, MESH_2K), (0, None), (7, MESH_2K)])
def test_same_start_as_the_training_construction(seed: int, mesh_config) -> None:
    """For training seeds, the evaluation construction is scripted_fold.seeded_garment exactly (garment, pose, meta)."""
    _same_garment(hs._garment_for_seed(seed, mesh_config), sf.seeded_garment(seed, mesh_config=mesh_config))


def test_same_tier1_pose_as_sample_tier1_start() -> None:
    m = hs._garment_for_seed(1000, MESH_2K)
    st = tier1.sample_tier1_start(1000, rz.target_params(), sf.tier1_config())
    assert (m.meta["tier1"]["x"], m.meta["tier1"]["y"], m.meta["tier1"]["yaw"]) == (st.x, st.y, st.yaw)
    assert m.meta["tier1"]["size_scale"] == st.size_scale == m.meta["size_scale"]


def test_accepts_exactly_the_named_sets_frozen_seeds() -> None:
    assert len(GATE_SEEDS) == 50
    assert hs.heldout_seeds(GATE) == GATE_SEEDS
    for s in GATE_SEEDS:
        assert hs.heldout_seed(GATE, s) == s and type(hs.heldout_seed(GATE, s)) is int
    assert hs.heldout_seed(GATE, np.int64(GATE_SEEDS[0])) == GATE_SEEDS[0]


def _reserved_outside(name: str) -> int:
    members = {int(v) for v in HELDOUT["sets"][name]["seeds"]}
    s = HELDOUT["reserved_range"][0]
    while s in members:
        s += 1
    return s


def _other_set_seed(name: str) -> int:
    members = {int(v) for v in HELDOUT["sets"][name]["seeds"]}
    for other, v in HELDOUT["sets"].items():
        for s in v["seeds"]:
            if other != name and int(s) not in members:
                return int(s)
    raise AssertionError("no seed outside the set")


@pytest.mark.parametrize("seed", [0, 1000, 1_999_999_999, _reserved_outside(GATE), 2_147_483_646, _other_set_seed(GATE),
                                  2**31, -1, float(GATE_SEEDS[0]), True, str(GATE_SEEDS[0]), np.float64(GATE_SEEDS[0])])
def test_refuses_everything_else(seed: object) -> None:
    with pytest.raises(hs.HeldOutSeedError):
        hs.heldout_seed(GATE, seed)


@pytest.mark.parametrize("name", ["nope", "gateb_parity", "", None, 7])
def test_refuses_unknown_set_names(name: object) -> None:
    with pytest.raises(hs.HeldOutSeedError):
        hs.heldout_seed(name, GATE_SEEDS[0])  # type: ignore[arg-type]
    with pytest.raises(hs.HeldOutSeedError):
        hs.heldout_seeds(name)  # type: ignore[arg-type]


def test_refuses_before_building_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):
        raise AssertionError("built a garment for a refused seed")

    monkeypatch.setattr(hs, "_garment_for_seed", boom)
    for seed in (1000, _reserved_outside(GATE), _other_set_seed(GATE)):
        with pytest.raises(hs.HeldOutSeedError):
            hs.heldout_garment(GATE, seed, MESH_2K)


@pytest.mark.parametrize("seed", GATE_SEEDS)
def test_training_paths_still_refuse_every_gate_seed(seed: int) -> None:
    for f in (training_seed, training_rng, rz.sample_garment, sf.seeded_garment, sf.episode_rng):
        with pytest.raises(ReservedSeedError):
            f(seed)
    with pytest.raises(ReservedSeedError):
        tier1.sample_tier1_start(seed, rz.target_params())


def test_training_code_cannot_reach_the_evaluation_sampler() -> None:
    """Only training/eval/ imports the sampler; no training sampler, study or runner can call it."""
    pat = re.compile(r"\bheldout_sampler\b")
    offenders = []
    for p in sorted((REPO_ROOT / "training").rglob("*.py")):
        rel = p.relative_to(REPO_ROOT)
        if rel.parts[:2] == ("training", "eval"):
            continue
        if pat.search(p.read_text()):
            offenders.append(str(rel))
    for p in sorted((REPO_ROOT / "training" / "eval").glob("*.py")):
        if p.name not in ("heldout_sampler.py", "flex_parity.py") and pat.search(p.read_text()):
            offenders.append(str(p.relative_to(REPO_ROOT)))
    assert not offenders, f"modules outside the evaluation runner import the held-out sampler: {offenders}"
