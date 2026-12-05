"""A realtime replay follows the recorded times (`t_s`), also where frames.jsonl is not in time order.

A trial log writes an observation only after the pipeline has processed it (about 0.64 s at HD2K), while its `t_s` is
the frame's capture time. With a raw stream (`rawFps`), stream frames captured during that time are written first, so
`t_s` goes backwards in file order (review round 2's reproduction). A realtime replay serves the newest frame due by
`t_s`, like a camera; a step replay keeps the file order. The frame's `index` is its line in frames.jsonl either way.

Light tests: a synthetic WVGA recording; the service runs on an ephemeral loopback port; no hardware.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera.client import CameraClient
from real.camera.errors import ReplayEnded
from real.camera.frames import StereoFrame, sbs_size
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording, RecordingWriter
from real.camera.sources import ReplaySource
from real.depth.calibration import to_conf_text

TOKEN = "test-pairing-token-replay-order-01"

# (kind, t_s) in file order, the shape of a trial log with a 10 fps raw stream and a 0.4 s pipeline: each observation
# is written after the stream frames captured while it was processed.
LOG = [("stream", 0.0), ("stream", 0.2), ("stream", 0.4), ("observation", 0.1), ("stream", 0.6), ("stream", 0.8),
       ("observation", 0.5), ("stream", 1.0), ("observation", 0.9)]
TIME_ORDER = sorted(range(len(LOG)), key=lambda k: LOG[k][1])  # [0, 3, 1, 2, 6, 4, 5, 8, 7]


@pytest.fixture(scope="module")
def out_of_order_log(tmp_path_factory):
    calib = sy.mode_calibration("WVGA")
    w2, h = sbs_size("WVGA")
    path = tmp_path_factory.mktemp("log") / "trial"
    wr = RecordingWriter(path, mode="WVGA", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                         calibration_meta={"serial": None, "synthetic_ideal": True, "lens_model": "auto"}, pose=None,
                         pose_source="", source={"kind": "test"})
    t0 = 1000.0
    for k, (kind, t) in enumerate(LOG):
        sbs = np.full((h, w2, 3), 10 * k, np.uint8)
        deadline = time.monotonic() + 30.0
        while wr._q.qsize() and time.monotonic() < deadline:  # a stream frame is dropped, not queued, if the queue is full
            time.sleep(0.005)
        assert wr.put(StereoFrame(k, t0 + t, 0.0, sbs), kind=kind, block_s=30.0)
    wr.close()
    assert len(Recording(path)) == len(LOG)
    return path


def play(src: ReplaySource, n: int) -> list[StereoFrame]:
    """n fresh grabs, as a client's observes take them."""
    return [src.grab(fresh=True, timeout_s=5.0) for _ in range(n)]


def test_the_log_is_out_of_time_order_in_the_file(out_of_order_log) -> None:
    rec = Recording(out_of_order_log)
    t = [e.t_s for e in rec.entries]
    assert t == pytest.approx([x for _, x in LOG])
    assert any(b < a for a, b in zip(t, t[1:]))


def test_realtime_replay_serves_every_frame_in_recorded_time_order_then_ends(out_of_order_log) -> None:
    src = ReplaySource(out_of_order_log, clock="realtime")
    src.start()
    got = play(src, len(LOG))
    assert [f.index for f in got] == TIME_ORDER
    assert [f.source_t_s for f in got] == pytest.approx(sorted(x for _, x in LOG))
    with pytest.raises(ReplayEnded):
        src.grab(fresh=True, timeout_s=2.0)


def test_a_looping_realtime_replay_repeats_the_time_order(out_of_order_log) -> None:
    src = ReplaySource(out_of_order_log, clock="realtime", loop=True, speed=2.0)  # frames >= 0.05 s apart
    src.start()
    assert [f.index for f in play(src, 2 * len(LOG))] == TIME_ORDER * 2


def test_a_realtime_seek_starts_at_that_frames_time(out_of_order_log) -> None:
    src = ReplaySource(out_of_order_log, clock="realtime")
    src.seek(6)  # the observation at 0.5 s, line 6
    got = play(src, 5)
    assert [f.index for f in got] == [6, 4, 5, 8, 7]


def test_a_step_replay_keeps_the_file_order(out_of_order_log) -> None:
    src = ReplaySource(out_of_order_log)
    assert [src.grab().index for _ in LOG] == list(range(len(LOG)))


def test_a_trial_log_with_a_raw_stream_and_observes_replays_in_time_order(tmp_path) -> None:
    """The reviewer's case end to end: a realtime replay as the camera, rawFps=10, three observes, a 0.4 s pipeline
    stand-in. The log's t_s goes backwards in file order; replayed in realtime it is served in t_s order, and every
    frame due for at least 0.05 s before the next one is served (a camera's newest-frame-due rule may skip only frames
    captured within moments of the next)."""
    src_rec = sy.write_recording(tmp_path / "src", "WVGA", [None, sy.Box(0.0, 0.0, 0.1, 0.08, 0.02),
                                                            sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])
    rec = Recording(src_rec)
    proc = Processor(rec.calibration(), rec.pose(), RecordedMask())
    real_process = proc.process

    def slow_process(*a, **kw):
        time.sleep(0.4)
        return real_process(*a, **kw)

    proc.process = slow_process
    service = svc.CameraService(ReplaySource(rec, clock="realtime", loop=True), proc,
                                calibration_text=rec.calibration_text, calibration_meta=rec.meta["calibration"],
                                pairing_token=TOKEN, record_root=tmp_path / "trials", log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="t", rawFps=10)
        time.sleep(0.3)
        for _ in range(3):
            cam.observe(["grid"])
        time.sleep(0.3)
        cam.request("record_stop")
    log = Recording(tmp_path / "trials" / "t")
    t = [e.t_s for e in log.entries]
    kinds = [e.kind for e in log.entries]
    assert kinds.count("observation") == 3 and kinds.count("stream") >= 4
    assert any(b < a for a, b in zip(t, t[1:])), t  # the case under test: t_s goes backwards in file order

    replay = ReplaySource(log, clock="realtime")
    replay.start()
    served: list[int] = []
    while True:
        try:
            served.append(replay.grab(fresh=True, timeout_s=5.0).index)
        except ReplayEnded:
            break
    served_t = [t[k] for k in served]
    assert served_t == sorted(served_t), list(zip(served, served_t))
    order = sorted(range(len(t)), key=lambda k: t[k])
    must = {order[j] for j in range(len(order) - 1) if t[order[j + 1]] - t[order[j]] >= 0.05} | {order[-1]}
    assert must <= set(served), (sorted(must - set(served)), list(zip(range(len(t)), kinds, t)))
