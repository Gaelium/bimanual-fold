"""Per-frame latency of the camera service at the ZED Mini's HD2K (heavy: run under .agent/bin/heavylock).

A synthetic HD2K recording replayed through the service on loopback; the client asks for the grid at each frame and
times the round trip. Bounds: spec 9 E1's per-frame budget (1 s, the bound a learned matcher must meet; decision 034's
frozen pipeline takes 0.615 s median on the M5 Pro, run 20261204-100311-E-depth-time) for the median round trip, and a
small overhead for everything the service adds around the pipeline (request, encoding, the socket). The registered
measurement is real/camera/bench.py's run; this test only keeps the bounds from regressing.
"""

from __future__ import annotations

import numpy as np
import pytest

from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera.client import CameraClient
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording
from real.camera.sources import ReplaySource

TOKEN = "latency-test-token"
FRAME_BUDGET_S = 1.0
OVERHEAD_BUDGET_S = 0.15


@pytest.fixture(scope="module")
def hd2k_recording(tmp_path_factory):
    boxes = [None, sy.Box(0.0, 0.0, 0.12, 0.09, 0.012), sy.Box(-0.05, 0.03, 0.15, 0.1, 0.03), sy.Box(0.1, -0.05, 0.1, 0.1, 0.05)]
    return sy.write_recording(tmp_path_factory.mktemp("hd2k") / "rec", "HD2K", boxes, texel_m=0.0005)


def test_grid_round_trip_per_frame_is_within_the_budget(hd2k_recording) -> None:
    rec = Recording(hd2k_recording)
    service = svc.CameraService(ReplaySource(rec, loop=True), Processor(rec.calibration(), rec.pose(), RecordedMask()),
                                calibration_text=rec.calibration_text, pairing_token=TOKEN, log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN, timeout_s=30) as cam:
        cam.observe(["grid"])  # warm-up (first allocation of the matcher's buffers)
        rt, overhead, grab = [], [], []
        for _ in range(len(rec)):
            o = cam.observe(["grid"])
            t = o.header["timings_s"]
            rt.append(o.round_trip_s)
            grab.append(t["grab"])
            overhead.append(o.round_trip_s - t["grab"] - t["process"])
            g = o.arrays["grid"]
            assert g.shape == (2, 136, 168)
    print(f"round trip median {np.median(rt):.3f} s max {max(rt):.3f} s; replay decode median {np.median(grab):.3f} s; "
          f"service overhead median {np.median(overhead):.3f} s")
    assert np.median(rt) < FRAME_BUDGET_S
    assert np.median(overhead) < OVERHEAD_BUDGET_S
