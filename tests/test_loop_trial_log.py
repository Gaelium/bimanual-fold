"""The trial log's byte bound (real/loop/trial_log.py; decision 046)."""

from __future__ import annotations

import json

import numpy as np

from real.loop.trial_log import TrialLog, folder_bytes


def test_lines_past_the_byte_bound_are_dropped_whole_and_counted(tmp_path):
    log = TrialLog(tmp_path / "t", max_bytes=200)
    n_ok = sum(log.write("events", {"t": i, "event": "x" * 20}) for i in range(20))
    assert 0 < n_ok < 20
    log.event(1.0, "late", name="kept as a field")  # an `event` with a field called name is fine
    text = (tmp_path / "t" / "events.jsonl").read_text()
    assert all(json.loads(line) for line in text.splitlines())  # no partial line
    assert len(text.encode()) <= 200
    p = log.finish({"verdict": {"reason": "done"}})
    rec = json.loads(p.read_text())
    assert rec["log_dropped_lines"]["events"] == 20 - n_ok + 1
    assert rec["log_bytes"] <= rec["log_max_bytes"] == 200


def test_images_and_arrays(tmp_path):
    log = TrialLog(tmp_path / "t")
    log.image("final_photo.png", np.zeros((4, 6, 3), np.uint8))
    log.arrays("twin_joints.npz", q=np.zeros((3, 14), np.float32))
    assert (tmp_path / "t" / "final_photo.png").exists()
    assert np.load(tmp_path / "t" / "twin_joints.npz")["q"].shape == (3, 14)
    assert folder_bytes(tmp_path / "t") > 0
