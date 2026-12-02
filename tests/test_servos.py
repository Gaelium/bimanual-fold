"""models/servos.json: every number cited, derived values consistent, cap equal to the bridge default."""

from __future__ import annotations

import json
import re

import pytest

from tools import arm_model, build_arm_models, robot_sim

SERVOS = arm_model.MODELS_DIR / "servos.json"


def _load() -> dict:
    return json.loads(SERVOS.read_text())


def _quantities(d: dict):
    for model, block in d["servos"].items():
        for key, q in block.items():
            if key in ("derived",):
                continue
            yield model, key, q


def test_every_quantity_has_status_and_sources() -> None:
    d = _load()
    for model, key, q in _quantities(d):
        assert "status" in q, (model, key)
        srcs = q.get("sources") or [s for c in q.get("candidates", []) for s in c["sources"]]
        assert srcs, (model, key)
        for s in srcs:
            assert re.search(r"https?://|\.md|\.py|\.ts|datasheet|specification|bom|README", s), s


def test_required_priors_present() -> None:
    s = _load()["servos"]
    for key in ("stall_torque_kgf_cm", "rated_torque_kgf_cm", "no_load_speed_s_per_60deg", "mass_g", "gear_ratio"):
        assert key in s["STS3215"], key
    for key in ("stall_torque_kgf_cm", "rated_torque_kgf_cm", "gear_ratio", "mass_g"):
        assert key in s["STS3095"], key
    assert s["STS3215"]["stall_torque_kgf_cm"]["value"] == 30
    assert s["STS3215"]["rated_torque_kgf_cm"]["value"] == 10
    assert s["STS3215"]["gear_ratio"]["value"] == "1/345"
    assert s["STS3095"]["stall_torque_kgf_cm"]["value"] == 95
    # The upstream README and BOM disagree on the STS3095 ratio: both recorded, neither chosen.
    ratio = s["STS3095"]["gear_ratio"]
    assert ratio["value"] is None and "UNVERIFIED" in ratio["status"]
    assert sorted(c["value"] for c in ratio["candidates"]) == ["1/345", "1/399"]
    assert "UNVERIFIED" in s["STS3095"]["stall_torque_kgf_cm"]["status"]
    # Case sizes (datasheet item 6-1) identify the servo shells in the CAD (tools/servo_shells.py).
    assert s["STS3215"]["size_mm"]["value"] == [45.2, 24.7, 35]
    assert s["STS3095"]["size_mm"]["value"] == [30, 65, 48]
    assert "6-1" in s["STS3215"]["size_mm"]["sources"][0] and "6-1" in s["STS3095"]["size_mm"]["sources"][0]


def test_derived_values() -> None:
    d = _load()
    k = d["unit_conversion"]["N_m_per_kgf_cm"]
    assert k == pytest.approx(9.80665 / 100)
    cap = d["bridge_torque_cap"]["torque_limit_frac"]
    for model, block in d["servos"].items():
        stall = block["stall_torque_kgf_cm"]["value"] * k
        assert block["derived"]["stall_torque_N_m"] == round(stall, 3), model
        assert block["derived"]["capped_torque_N_m"] == round(stall * cap, 3), model


def test_cap_matches_bridge_default(robot_sim_dir) -> None:
    d = _load()
    # servos.json cites base.py:95-96 at the model source commit
    base = robot_sim.show_file(
        robot_sim_dir, build_arm_models.SOURCE_COMMIT, "packages/robot-sim-bridge/bridge/drivers/base.py"
    ).decode()
    lines = base.splitlines()
    assert lines[95].strip() == "torque_limit_frac: float = 0.6"  # base.py:96
    assert lines[94].strip() == "max_load_frac: float = 0.9"  # base.py:95
    assert d["bridge_torque_cap"]["torque_limit_frac"] == 0.6
    assert d["bridge_torque_cap"]["max_load_frac"] == 0.9
