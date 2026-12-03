"""Gate B browser bound for flex (training/cloth/gate_b_browser.py, decision 029): states, timing, the WASM bench."""

from __future__ import annotations

import json
import shutil

import mujoco
import numpy as np
import pytest

from training.cloth import gate_b_browser as bb

# a small scene with a mocap body, an equality and contacts: enough to exercise the state rows and both engines
XML = """<mujoco><option timestep="0.005"/>
<worldbody><geom type="plane" size="1 1 0.1"/>
<body name="m" mocap="true" pos="0 0 0.5"><geom type="sphere" size="0.02" contype="0" conaffinity="0"/></body>
<body name="b" pos="0 0 0.2"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
<body name="c" pos="0.2 0 0.2"><freejoint/><geom type="sphere" size="0.05"/></body>
</worldbody>
<equality><connect name="hold" body1="m" body2="b" anchor="0 0 0" active="false"/></equality>
</mujoco>"""


def _frames(model, n=3, every=60):
    data = mujoco.MjData(model)
    rec = bb.StateRecorder(every=1)
    out = []
    for k in range(n * every):
        mujoco.mj_step(model, data)
        if k % every == every - 1:
            data.eq_active[0] = 1  # set: the timed states release every attachment
            rec.frames = []
            rec.capture(type("S", (), {"data": data})(), "phase")
            out += rec.frames
    return out


def test_state_rows_round_trip_and_release_the_attachments():
    m = mujoco.MjModel.from_xml_string(XML)
    fr = _frames(m)
    rows = bb.state_rows(fr)
    assert rows.dtype == np.dtype("<f8") and rows.shape == (3, 1 + m.nq + 2 * m.nv + 7 * m.nmocap)
    d = mujoco.MjData(m)
    bb.set_state(m, d, rows[1])
    assert d.time == fr[1]["time"] and np.array_equal(d.qpos, fr[1]["qpos"]) and np.array_equal(d.qvel, fr[1]["qvel"])
    assert np.array_equal(d.mocap_pos, fr[1]["mocap_pos"]) and not d.eq_active.any()


def test_state_recorder_is_bounded():
    rec = bb.StateRecorder(every=1, limit=2)
    s = type("S", (), {"data": mujoco.MjData(mujoco.MjModel.from_xml_string(XML))})()
    for _ in range(5):
        rec.capture(s, "p")
    assert len(rec.frames) == 2


def test_time_states_steps_from_each_state_and_rtf():
    m = mujoco.MjModel.from_xml_string(XML)
    rows = bb.state_rows(_frames(m))
    out = bb.time_states(m, rows, steps=3, reps=2)
    assert len(out) == 3 and all(o["finite"] and o["ms_per_step"] > 0 for o in out)
    assert all(o["ncon_first"] >= 1 for o in out)  # the box rests on the plane
    assert bb.rtf_of([{"ms_per_step": 10.0}, {"ms_per_step": 30.0}], 0.005) == pytest.approx(0.25)


def _wasm_dir():
    from tools.robot_sim import RobotSimError, find_robot_sim

    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    try:
        return bb.mujoco_wasm_dir(find_robot_sim())
    except (RobotSimError, FileNotFoundError) as e:
        pytest.skip(str(e))


def test_wasm_bench_steps_the_same_model_and_states(tmp_path):
    """The Node bench on the npm @mujoco/mujoco engine that Simulo's worker runs: same XML, same states, same contacts on
    the first step as native MuJoCo; a flex_bending file of the wrong size is refused."""
    wasm_dir = _wasm_dir()
    m = mujoco.MjModel.from_xml_string(XML)
    rows = bb.state_rows(_frames(m))
    (tmp_path / "model.xml").write_text(XML)
    rows.tofile(tmp_path / "states.f64")
    job = {"mujoco_dir": str(wasm_dir), "xml": str(tmp_path / "model.xml"), "flex_bending": None,
           "states": str(tmp_path / "states.f64"), "n_states": 3, "steps": 3, "reps": 2, "disable_autoreset": True}
    w = bb.run_wasm(job, tmp_path, shutil.which("node"))
    assert w["package"] == "@mujoco/mujoco" and w["aborted"] is None and w["timestep"] == 0.005
    assert w["sizes"]["nq"] == m.nq and w["reps"] == 2
    nat = bb.time_states(m, rows, steps=3, reps=2)
    assert [s["ncon_first"] for s in w["states"]] == [s["ncon_first"] for s in nat]
    assert all(s["finite"] and s["ms_per_step"] > 0 for s in w["states"])
    np.zeros(5).astype("<f8").tofile(tmp_path / "bend.f64")
    with pytest.raises(RuntimeError):
        bb.run_wasm({**job, "flex_bending": str(tmp_path / "bend.f64")}, tmp_path, shutil.which("node"))
    with pytest.raises(RuntimeError):
        bb.run_wasm({**job, "n_states": 4}, tmp_path, shutil.which("node"))
    assert json.loads((tmp_path / "wasm_job.json").read_text())["n_states"] == 4


def test_export_model_round_trips_the_gate_scene(tmp_path):
    """The exported XML compiles back to the built scene's sizes, with its repaired flex_bending."""
    m2, info = bb.export_model(20000, tmp_path)
    assert info["sizes"]["nflex"] == m2.nflex > 100 and info["timestep"] == 0.005
    b = np.fromfile(tmp_path / "flex_bending.f64", dtype="<f8").reshape(m2.flex_bending.shape)
    assert np.array_equal(b, m2.flex_bending)
    assert m2.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_AUTORESET
