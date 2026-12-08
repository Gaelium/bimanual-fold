"""Phase D's dataset (training/student/dataset.py) and the action codec (actions.py): training-range seeds only, decision
043's exclusion in the writer and the reader, exact round trips, and the LeRobot per-frame mapping."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from real.depth.grid import DEFAULT_GRID
from real.loop.policy import LoopObservation
from training.expert.primitive import Action, ArmAction, done
from training.seeds import HELDOUT_PATH
from training.student import actions as A
from training.student import dataset as D


def obs(step: int) -> LoopObservation:
    g = np.zeros((2, *DEFAULT_GRID.shape), np.float32)
    g[0, 40:80, 50:110] = 1.0
    g[1, 40:80, 50:110] = 0.002 + 0.0001 * step
    return LoopObservation(step, g, DEFAULT_GRID.to_dict(), {"index": step}, {"left": np.arange(7.0), "right": -np.arange(7.0)}, {})


def act(x: float) -> Action:
    return Action({"left": ArmAction(True, (x, -0.1), 0.4, "pinch", (x + 0.12, -0.1), 0.05),
                   "right": ArmAction()}, label="left_side")


def episode(seed: int = 1000, **rec_kw):
    samples = [D.Sample(obs(0), act(-0.2), act(-0.2)), D.Sample(obs(1), act(-0.15), act(-0.15)),
               D.Sample(obs(2), done(), done())]
    rec = {"seed": seed, "ok": True, "finite": True, "exploded": False, "warnings": {}, "error": None,
           "rest_stretch": 1.1, "steps": [{"ok": True, "rest_stretch": 1.12}, {"ok": True, "rest_stretch": 1.15}],
           "final_rest_stretch": 1.14, "metric": {"success": True, "iou": 0.8}}
    rec.update(rec_kw)
    return rec, samples


def heldout_firsts() -> list[int]:
    d = json.loads(HELDOUT_PATH.read_text())
    return sorted({int(v["seeds"][0]) for v in d["sets"].values()} | {int(v["seeds"][-1]) for v in d["sets"].values()}
                  | {d["reserved_range"][0], d["reserved_range"][1] - 1})


# ---------------------------------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", heldout_firsts() + [20000, 21999, -1, 2**31, 1000.0, True, "1000", None])
def test_no_held_out_or_gate_b_seed_can_enter_a_dataset(tmp_path, seed):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    rec, samples = episode()
    rec["seed"] = seed
    with pytest.raises(D.DatasetSeedError):
        w.add_episode(rec, samples)
    assert not list((tmp_path / "ds" / "data").iterdir())


def test_a_hand_edited_held_out_seed_is_refused_on_read(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    w.add_episode(*episode())
    w.close()
    p = tmp_path / "ds" / "meta" / "episodes.jsonl"
    line = json.loads(p.read_text())
    line["seed"] = heldout_firsts()[0]
    p.write_text(json.dumps(line) + "\n")
    with pytest.raises(D.DatasetSeedError):
        D.Dataset(tmp_path / "ds")


# ---------------------------------------------------------------------------------------------------------------------
# Decision 043 in the writer and the reader
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [{"final_rest_stretch": 1.31}, {"rest_stretch": 1.30}, {"exploded": True},
                                {"ok": False}, {"finite": False}, {"error": "boom"}, {"warnings": {"mjWARN_X": 1}},
                                {"final_rest_stretch": float("nan")}, {"rest_stretch": None}])
def test_flagged_unstable_and_non_finite_episodes_never_reach_the_data(tmp_path, kw):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    v = w.add_episode(*episode(**kw))
    assert v.excluded
    w.add_episode(*episode(seed=1001))
    info = w.close()
    assert info["episodes"] == 1 and info["excluded_episodes"] == 1 and info["steps"] == 3
    ds = D.Dataset(tmp_path / "ds")
    assert [e["seed"] for e in ds.episodes] == [1001]
    assert set(ds.training_arrays()["seed"].tolist()) == {1001}
    ex = [json.loads(x) for x in (tmp_path / "ds" / "meta" / "excluded.jsonl").read_text().splitlines()]
    assert ex[0]["seed"] == 1000 and ex[0]["verdict"]["excluded"] and ex[0]["steps_left_out"] == 3
    assert len(list((tmp_path / "ds" / "data").iterdir())) == 1


def test_a_hand_edited_excluded_episode_is_refused_on_read(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    w.add_episode(*episode())
    w.close()
    p = tmp_path / "ds" / "meta" / "episodes.jsonl"
    line = json.loads(p.read_text())
    line["verdict"]["flagged"] = True
    p.write_text(json.dumps(line) + "\n")
    with pytest.raises(D.ExcludedEpisodeError):
        D.Dataset(tmp_path / "ds")


def test_nothing_holds_more_frames_in_memory_than_the_cap(tmp_path, monkeypatch):
    """The reader, DAgger's aggregate and train.fit hold every frame in memory (and fit on the device): each refuses more
    than MAX_IN_MEMORY_FRAMES before loading anything, so a large run fails cleanly instead of being killed by
    memguard (6 GB per process). The cap keeps four copies of the frames under 3 GB (review round 2)."""
    import torch

    from training.student import nets as N
    from training.student import train as T

    assert D.FRAME_BYTES == 2 * DEFAULT_GRID.shape[0] * DEFAULT_GRID.shape[1] * 4
    assert 4 * D.MAX_IN_MEMORY_FRAMES * D.FRAME_BYTES <= 3e9 < 4 * (D.MAX_IN_MEMORY_FRAMES + 1) * D.FRAME_BYTES
    w = D.DatasetWriter(tmp_path / "ds", "test")
    w.add_episode(*episode())
    w.close()
    ds = D.Dataset(tmp_path / "ds")
    assert len(ds.training_arrays()["grid"]) == 3
    monkeypatch.setattr(D, "MAX_IN_MEMORY_FRAMES", 2)
    monkeypatch.setattr(D.Dataset, "episode", lambda self, i: (_ for _ in ()).throw(AssertionError("loaded")))
    with pytest.raises(D.InMemoryLimitError):
        ds.training_arrays()
    with pytest.raises(D.InMemoryLimitError):
        D.aggregate([ds])
    g = np.broadcast_to(np.zeros((1, 2, *DEFAULT_GRID.shape), np.float32), (3, 2, *DEFAULT_GRID.shape))
    with pytest.raises(D.InMemoryLimitError):
        T.fit(N.PickPlaceNet(4), g, np.zeros((3, 1), np.float32), {"done": torch.zeros(3)}, T.TrainConfig(device="cpu"))


def test_the_writer_reports_the_rules_counts(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    w.add_episode(*episode(seed=1000, final_rest_stretch=1.4))
    w.add_episode(*episode(seed=1001, ok=False, final_rest_stretch=float("nan")))
    w.add_episode(*episode(seed=1002))
    c = w.close()["rule"]["counts"]
    assert (c["episodes"], c["flagged"], c["unstable"], c["excluded"]) == (3, 1, 1, 2)


# ---------------------------------------------------------------------------------------------------------------------
# Round trips and the LeRobot mapping
# ---------------------------------------------------------------------------------------------------------------------

def test_the_steps_round_trip_exactly(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    rec, samples = episode()
    w.add_episode(rec, samples)
    w.close()
    ds = D.Dataset(tmp_path / "ds")
    z = ds.episode(0)
    np.testing.assert_array_equal(z["grid"], np.stack([s.obs.grid for s in samples]))
    assert z["grid"].dtype == np.float32 and z["steps_taken"].tolist() == [0, 1, 2]
    np.testing.assert_array_equal(z["joints"][0, 0], np.arange(7.0))
    for a, b in zip(ds.labels(0), [s.label for s in samples]):
        assert a.done == b.done
        for arm in ("left", "right"):
            x, y = a.arms[arm], b.arms[arm]
            assert x.act == y.act and x.mode == y.mode
            if x.act:
                assert np.allclose(x.pick, y.pick, atol=1e-6) and np.allclose(x.place, y.place, atol=1e-6)
                assert math.isclose(x.yaw, y.yaw, abs_tol=1e-6) and math.isclose(x.lift, y.lift, abs_tol=1e-6)
    arr = ds.training_arrays()
    assert arr["grid"].shape == (3, 2, 136, 168) and arr["aux"].shape == (3, A.AUX_DIM)
    np.testing.assert_allclose(arr["aux"][:, 0], [0, 1 / 12, 2 / 12])


def test_lerobot_frames_use_lerobots_names(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    w.add_episode(*episode(seed=1000))
    w.add_episode(*episode(seed=1001))
    info = w.close()
    frames = list(D.Dataset(tmp_path / "ds").lerobot_frames())
    assert len(frames) == 6
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index", "observation.state", "action",
              "next.done", "observation.grid"):
        assert k in frames[0]
    assert [f["index"] for f in frames] == list(range(6))
    assert [f["next.done"] for f in frames] == [False, False, True] * 2
    assert frames[0]["action"].shape == (len(D.ACTION_NAMES),) == (17,)
    assert frames[0]["observation.state"].shape == (15,)
    assert set(info["lerobot"]["features"]) == {"observation.grid", "observation.state", "action", "next.done"}


def with_keypoints(samples, k0: float = 0.0):
    for t, smp in enumerate(samples):
        smp.keypoints = np.full((10, 3), k0 + 0.01 * t) + np.arange(10)[:, None] * [0.02, -0.01, 0.0]
        smp.keypoints_visible = np.arange(10) % (t + 2) == 0
    return samples


def test_policy_1s_keypoint_labels_round_trip_with_every_step(tmp_path):
    """Spec 8's policy 1 learns keypoints and their visibility: every kept step stores the label (the keypoint vertices'
    positions and what the camera sees of them), all of an episode's steps or none."""
    w = D.DatasetWriter(tmp_path / "ds", "test")
    rec, samples = episode()
    with_keypoints(samples)
    w.add_episode(rec, samples)
    info = w.close()
    assert info["keypoints"] == list(D.KEYPOINTS) and len(D.KEYPOINTS) == 10
    ds = D.Dataset(tmp_path / "ds")
    z = ds.episode(0)
    np.testing.assert_allclose(z["kp_xyz"], np.stack([smp.keypoints for smp in samples]), rtol=1e-6)
    assert z["kp_visible"].dtype == bool and z["kp_visible"].tolist() == [smp.keypoints_visible.tolist() for smp in samples]
    arr = ds.training_arrays()
    np.testing.assert_allclose(arr["kp_xy"], z["kp_xyz"][..., :2])
    rec2, part = episode(seed=1001)
    part[1].keypoints = np.zeros((10, 3))
    part[1].keypoints_visible = np.ones(10, bool)
    with pytest.raises(ValueError):
        D.DatasetWriter(tmp_path / "mixed", "t").add_episode(rec2, part)
    w2 = D.DatasetWriter(tmp_path / "none", "t")
    w2.add_episode(*episode(seed=1002))
    w2.close()
    assert "kp_xy" not in D.Dataset(tmp_path / "none").training_arrays()
    agg = D.aggregate([ds, D.Dataset(tmp_path / "none")])  # only what every dataset has
    assert "kp_xy" not in agg and len(agg["grid"]) == 6


def test_each_steps_outcome_round_trips(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    rec, samples = episode()
    samples[1].outcome = "refused"
    samples[2].outcome = "step_limit"
    w.add_episode(rec, samples)
    w.close()
    z = D.Dataset(tmp_path / "ds").episode(0)
    assert z["outcome"].tolist() == [D.OUTCOME[o] for o in ("ran", "refused", "step_limit")]
    arr = D.Dataset(tmp_path / "ds").training_arrays()
    assert arr["outcome"].tolist() == z["outcome"].tolist() and arr["actor"].tolist() == [0, 0, 0]
    assert D.pickplace_rows(arr).tolist() == [True, False, True]
    bad = episode()[1]
    bad[0].outcome = "maybe"
    with pytest.raises(ValueError):
        D.episode_arrays(bad)


def test_an_episode_is_bounded_by_the_step_limit(tmp_path):
    w = D.DatasetWriter(tmp_path / "ds", "test")
    rec, samples = episode()
    with pytest.raises(ValueError):
        w.add_episode(rec, samples * 5)  # 15 observations > 12 steps + done
    with pytest.raises(FileExistsError):
        D.DatasetWriter(tmp_path / "ds", "again")


# ---------------------------------------------------------------------------------------------------------------------
# The codec
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("yaw", [-math.pi, -3.0, -0.01, 0.0, 0.3, 1.5, 3.1, math.pi - 1e-9])
def test_yaw_bins_cover_the_circle(yaw):
    k = A.yaw_to_bin(yaw)
    assert 0 <= k < A.YAW_BINS
    d = (A.bin_to_yaw(k) - yaw + math.pi) % (2 * math.pi) - math.pi
    assert abs(d) <= math.pi / A.YAW_BINS + 1e-9


def test_cells_round_trip_within_half_a_cell_and_report_outside_points():
    for xy in [(-0.41, 0.33), (0.0, 0.0), (0.2, -0.3), (0.419, -0.339)]:
        r, c, out = A.xy_to_rc(xy)
        assert not out
        x, y = A.rc_to_xy(r, c)
        assert abs(x - xy[0]) <= 0.0025 + 1e-12 and abs(y - xy[1]) <= 0.0025 + 1e-12
    r, c, out = A.xy_to_rc((0.5, 0.0))
    assert out and c == DEFAULT_GRID.shape[1] - 1


def test_encode_decode():
    e = A.encode(act(-0.2))
    assert e.act.tolist() == [1.0, 0.0] and e.done == 0.0
    a = A.decode(0.1, [0.9, 0.2], e.pick_rc, e.place_rc, e.yaw_bin, [0.1, 0.1], e.lift)
    assert a.acting == ["left"] and a.arms["left"].mode == "pinch"
    assert np.allclose(a.arms["left"].pick, (-0.2, -0.1), atol=0.0026)
    assert A.decode(0.9, [0.9, 0.9], e.pick_rc, e.place_rc, e.yaw_bin, [0, 0], e.lift).done
    one = A.decode(0.1, [0.2, 0.4], e.pick_rc, e.place_rc, e.yaw_bin, [0, 0.9], [9.0, float("nan")])
    assert one.acting == ["right"] and one.arms["right"].mode == "scoop" and one.arms["right"].lift == 0.0
    big = A.decode(0.1, [0.9, 0.1], e.pick_rc, e.place_rc, e.yaw_bin, [0, 0], [9.0, 0])
    assert big.arms["left"].lift == 0.5  # clipped to the primitive's MAX_LIFT_M
