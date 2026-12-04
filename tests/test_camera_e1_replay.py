"""The replay of decision 034's rendered stereo pairs through the service gives the evaluation run's own grids
(heavy: HD2K; run under .agent/bin/heavylock). Skipped when the raw run folder is absent (a fresh clone)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from real.camera import service as svc
from real.camera.client import CameraClient
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import E1_EVAL_RUN, E1_PHASES, Recording, from_e1_figures
from real.camera.sources import ReplaySource

SEED = 20600  # the evaluation run's figure seed: its five step boundaries are stored with the frozen pipeline's grids
TOKEN = "e1-replay-token"


def _run_dir() -> Path:
    from real.stereo_render.cloth_logs import raw_runs_root

    return raw_runs_root() / E1_EVAL_RUN


@pytest.fixture(scope="module")
def e1_recording(tmp_path_factory):
    run = _run_dir()
    if not (run / f"figure_{SEED}_{E1_PHASES[0]}.npz").exists():
        pytest.skip(f"raw run {E1_EVAL_RUN} not present")
    return from_e1_figures(run, SEED, tmp_path_factory.mktemp("e1") / f"e1-eval-{SEED}")


def test_the_recording_holds_the_runs_pairs_camera_and_masks(e1_recording) -> None:
    rec = Recording(e1_recording)
    assert len(rec) == 5 and rec.mode == "HD2K"
    assert rec.meta["source"] == {"kind": "render", "run": E1_EVAL_RUN, "seed": SEED, "phases": list(E1_PHASES),
                                  "decision": "034"}
    z = np.load(_run_dir() / f"figure_{SEED}_hem_up.npz")
    sbs, mask, _ = rec.frame(3)
    np.testing.assert_array_equal(sbs[:, :2208], z["left"])
    np.testing.assert_array_equal(sbs[:, 2208:], z["right"])
    np.testing.assert_array_equal(mask, z["mask"])
    np.testing.assert_array_equal(rec.pose().R, z["R"])
    calib = rec.calibration()
    assert calib.left.fx == z["K"][0, 0] and calib.baseline_m == pytest.approx(0.063)


def test_replay_through_the_service_reproduces_the_evaluation_runs_grids(e1_recording) -> None:
    rec = Recording(e1_recording)
    proc = Processor(rec.calibration(), rec.pose(), RecordedMask())
    assert proc.rectifier.identity_error_px() < 1e-6  # an ideal pair: rectification is the identity
    service = svc.CameraService(ReplaySource(rec), proc, calibration_text=rec.calibration_text, pairing_token=TOKEN,
                                log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN, timeout_s=60) as cam:
        for k in range(len(rec)):
            g = cam.observe(["grid"]).arrays["grid"]
            ref = rec.grid(k)  # the evaluation run's frozen-pipeline output for this capture
            np.testing.assert_array_equal(g[0], ref["mask"])
            np.testing.assert_array_equal(g[1], ref["height"])
