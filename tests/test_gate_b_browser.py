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


def _stub_main(tmp_path, monkeypatch):
    """`gate_b_browser.main` with the fold episodes and the Node bench stubbed (no 2,000-vertex scene, no Node), in a
    temporary repo on a clean tree. Returns the record fields, the speeds (native wall time per 10 s episode, WASM ms
    per 5 ms step), the Node jobs and a reader of the last registry line."""
    import tools.robot_sim as trs

    model = mujoco.MjModel.from_xml_string(XML)
    wasm_dir = tmp_path / "rs" / "node_modules" / "@mujoco" / "mujoco"
    wasm_dir.mkdir(parents=True)
    (wasm_dir / "mujoco.js").write_text("")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    fields = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False}
    speed = {"native_wall_s": 50.0, "wasm_ms": 20.0}  # 10 s simulated per episode; 5 ms steps
    jobs: list[dict] = []

    def episode(seed, recorder=None, **kw):
        if recorder is not None:
            recorder.frames.extend(_frames(model))
        return {"seed": seed, "kind": "fold", "ok": True, "finite": True, "exploded": False, "warnings": {}, "error": None,
                "rest_stretch": 1.01, "final_rest_stretch": 1.02, "steps": [], "sim_time_s": 10.0,
                "wall_s": speed["native_wall_s"], "build_s": 1.0, "rtf": 10.0 / speed["native_wall_s"], "physics_steps": 2000}

    def wasm(job, out, node):
        jobs.append(job)
        return {"states": [{"ms_per_step": speed["wasm_ms"], "ncon_first": 0, "solver_niter_first": 1, "ncon_end": 0,
                            "finite": True} for _ in range(job["n_states"])],
                "package": "@mujoco/mujoco", "package_version": "3.6.1", "node": "v24.14.1", "compile_ms": 1.0,
                "aborted": False, "sizes": {}}

    monkeypatch.setattr(bb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(trs, "run_record_fields", lambda root: dict(fields))
    monkeypatch.setattr(trs, "find_robot_sim", lambda root: tmp_path / "rs")
    monkeypatch.setattr(bb.gate_b, "run_gate_episode", episode)
    monkeypatch.setattr(bb, "export_model", lambda seed, out: (model, {"sizes": {}, "xml_chars": 0, "timestep": 0.005}))
    monkeypatch.setattr(bb, "run_wasm", wasm)
    monkeypatch.setattr(bb.sweep, "power_state", lambda: "Battery Power; 95%; discharging")
    monkeypatch.setattr(bb.sweep, "_raw_root", lambda: None)

    def last_line():
        return json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])

    return fields, speed, jobs, last_line


def test_main_writes_the_bound_and_its_registry_line(tmp_path, monkeypatch):
    """`gate_b_browser` end to end with the fold episodes and the Node bench stubbed (no 2,000-vertex scene, no Node):
    the bound is the larger of the native episodes' and the WASM step's real-time factors, out of reach only when both
    are under 0.5x; the registry line carries the power state, the load average, the seeds and the gate (none when dirty)."""
    fields, speed, jobs, last_line = _stub_main(tmp_path, monkeypatch)
    assert bb.main(["--episodes", "2", "--steps", "3", "--reps", "2"]) == 0
    line = last_line()
    m = line["metrics"]
    assert line["run_id"].endswith("-B-gate-browser") and line["kind"] == "bench" and line["gate"] == "B-browser"
    assert line["seeds"] == {"range": [bb.FIRST_SEED, bb.FIRST_SEED + 2]} and line["config"]["wasm_package"] == "3.6.1"
    assert line["power"] == {"start": "Battery Power; 95%; discharging", "end": "Battery Power; 95%; discharging"}
    assert set(m["load_average"]) == {"start", "after_native", "end"}
    assert [e["seed"] for e in m["native_one_process"]["episodes"]] == [bb.FIRST_SEED, bb.FIRST_SEED + 1]
    assert m["native_one_process"]["rtf"] == pytest.approx(0.2) and m["same_states"]["wasm_rtf"] == pytest.approx(0.25)
    assert m["bound_rtf"] == pytest.approx(0.25) and m["browser_bar_out_of_reach"] is True
    assert jobs[-1]["n_states"] == 3 and jobs[-1]["steps"] == 3 and jobs[-1]["reps"] == 2 and jobs[-1]["disable_autoreset"]
    assert m["same_states"]["states"] == 3 and m["same_states"]["steps_per_rep"] == 3
    summ = json.loads((tmp_path / "runs" / line["run_id"] / "summary.json").read_text())
    assert summ["power"] == line["power"] and summ["summary"]["bound_rtf"] == pytest.approx(0.25)
    # either factor at the bar puts the bar in reach; a dirty tree decides no gate
    fields["dirty"] = True
    speed["wasm_ms"] = 10.0
    assert bb.main(["--episodes", "1", "--supersedes", "OLD"]) == 0
    line = last_line()
    assert line["metrics"]["bound_rtf"] == pytest.approx(0.5) and line["metrics"]["browser_bar_out_of_reach"] is False
    assert line["gate"] is None and line["supersedes"] == "OLD"
    speed.update(native_wall_s=16.0, wasm_ms=20.0)
    assert bb.main(["--episodes", "1"]) == 0
    assert last_line()["metrics"]["bound_rtf"] == pytest.approx(0.625) and not last_line()["metrics"]["browser_bar_out_of_reach"]


def test_a_bound_decides_the_browser_gate_only_when_it_rules_the_bar_out(tmp_path, monkeypatch):
    """PR #17's fourth review: an upper bound can rule the 0.5x bar out, never pass it. Below the bar (both factors
    under 0.5x) the line decides B-browser, a FAIL; at or above it, even on a clean tree, it decides nothing (gate
    None, "decides": "nothing"): only the check in Chrome could pass the bar."""
    fields, speed, jobs, last_line = _stub_main(tmp_path, monkeypatch)
    assert bb.main(["--episodes", "1"]) == 0  # native 0.2x, WASM 0.25x
    line = last_line()
    assert line["metrics"]["browser_bar_out_of_reach"] is True and line["gate"] == "B-browser"
    assert line["decides"].startswith("B-browser")
    speed["wasm_ms"] = 10.0  # WASM 0.5x: at the bar
    assert bb.main(["--episodes", "1"]) == 0
    line = last_line()
    assert line["metrics"]["browser_bar_out_of_reach"] is False and line["gate"] is None and line["decides"] == "nothing"
    speed.update(native_wall_s=16.0, wasm_ms=20.0)  # native 0.625x
    assert bb.main(["--episodes", "1"]) == 0
    line = last_line()
    assert line["gate"] is None and line["decides"] == "nothing"
    fields["dirty"] = True  # a dirty tree decides nothing, even out of reach
    speed.update(native_wall_s=50.0, wasm_ms=20.0)
    assert bb.main(["--episodes", "1"]) == 0
    line = last_line()
    assert line["metrics"]["browser_bar_out_of_reach"] is True and line["gate"] is None and line["decides"] == "nothing"
