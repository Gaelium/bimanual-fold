"""What a trial log holds (spec 9 E4: raw stereo frames), and the requests around it.

- A recording's raw stream belongs to that recording: once it stops, no stream task writes into the next trial, and
  one recording never runs two stream tasks.
- Only a client's `observe` is a trial-log observation. Subscription frames (a preview, PROTOCOL.md's "For Simulo"
  step 5) are not recorded, so a preview cannot use up the recorder's bounds or pass for the policy's observations;
  every frames.jsonl line names the request that made it (`op`, `reqId`).
- Small request rules: a trial name ending in a newline, a non-numeric or boolean `maxFps`, a grid asked of a step
  replay frame that carries no recorded mask (refused before the frame is consumed), the client's message limit against
  the largest reply, and a slow replay read that must not stall other clients while a raw stream records.

The server runs on an ephemeral loopback port over a synthetic WVGA recording; no hardware.
"""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed

from real.camera import client as camclient
from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera import wire
from real.camera.client import CameraClient, ServiceError
from real.camera.errors import RecordingError
from real.camera.frames import sbs_size
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording, RecordingWriter, trial_dir
from real.camera.sources import ReplaySource
from real.depth.calibration import RESOLUTIONS
from real.depth.grid import DEFAULT_GRID
from test_camera_sources import wait_for

TOKEN = "test-pairing-token-trial-logs-0123"
BOX = sy.Box(0.0, 0.0, 0.1, 0.08, 0.02)


@pytest.fixture(scope="module")
def rec_dir(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "wvga", "WVGA", [None, BOX, sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])


@pytest.fixture(scope="module")
def rec_nomask(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "nomask", "WVGA", [None, BOX], with_masks=False)


def make_service(rec_path, root=None, *, clock: str = "step", loop: bool = True) -> svc.CameraService:
    rec = Recording(rec_path)
    return svc.CameraService(ReplaySource(rec, clock=clock, loop=loop), Processor(rec.calibration(), rec.pose(), RecordedMask()),
                             calibration_text=rec.calibration_text, calibration_meta=rec.meta["calibration"],
                             pairing_token=TOKEN, record_root=root, log=lambda s: None)


def stream_tasks(st: svc.ServiceThread) -> int:
    """The raw-stream tasks alive on the service's event loop."""

    async def count() -> int:
        return sum(1 for t in asyncio.all_tasks()
                   if not t.done() and getattr(t.get_coro(), "__qualname__", "") == "CameraService._stream_raw")

    return asyncio.run_coroutine_threadsafe(count(), st._loop).result(5)


def kinds(path) -> list[str]:
    return [json.loads(line)["kind"] for line in (path / "frames.jsonl").read_text().splitlines()]


# -- required change 1: the raw stream belongs to its recording ----------------------------------------------------


def test_a_stopped_trials_raw_stream_never_writes_into_the_next_trial(rec_dir, tmp_path) -> None:
    """The reviewer's case: trial A streams at 2 fps and stops 0.2 s in; trial B starts at once without a stream (inside
    A's 0.5 s period). B holds only what it asked for."""
    service = make_service(rec_dir, tmp_path, clock="realtime")
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="A", rawFps=2)
        time.sleep(0.2)
        cam.request("record_stop")
        cam.request("record_start", trial="B", rawFps=0)
        cam.observe(["grid"])
        time.sleep(2.0)
        assert cam.request("record_stop")["recording"]["frames"] == 1
        wait_for(lambda: stream_tasks(st) == 0)
    assert kinds(tmp_path / "B") == ["observation"]
    assert set(kinds(tmp_path / "A")) == {"stream"}


def test_one_recording_runs_one_raw_stream_and_its_stop_ends_it(rec_dir, tmp_path) -> None:
    service = make_service(rec_dir, tmp_path, clock="realtime")
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="A", rawFps=2)
        wait_for(lambda: stream_tasks(st) == 1)
        time.sleep(0.2)
        cam.request("record_stop")
        cam.request("record_start", trial="B", rawFps=2)  # inside A's period
        time.sleep(1.0)
        assert stream_tasks(st) == 1  # B's only
        cam.request("record_stop")
        wait_for(lambda: stream_tasks(st) == 0, timeout=2.0)  # well inside B's own 0.5 s period
        cam.request("record_start", trial="C", rawFps=0)
        time.sleep(1.2)
        assert stream_tasks(st) == 0
        cam.observe(["grid"])
        cam.request("record_stop")
    assert kinds(tmp_path / "C") == ["observation"]


# -- required change 2: subscription frames are not trial-log observations -----------------------------------------


def test_subscription_frames_are_not_recorded_and_each_line_names_its_request(rec_dir, tmp_path) -> None:
    """PROTOCOL.md's preview (left, 1/4 scale, JPEG) and a grid subscription run while recording; only the two
    observes are logged, each with its op and reqId."""
    service = make_service(rec_dir, tmp_path)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="preview")
        for include in (["left"], ["grid"]):
            cam.request("subscribe", include=include, scale=4, imageEncoding="jpeg", maxFps=15)
            for _ in range(3):
                m = cam.next_pushed(timeout_s=10)
                assert not isinstance(m, dict) and m.header["subscription"] is True
            cam.request("unsubscribe")
            time.sleep(0.3)  # a subscription frame already in the pipeline finishes
        o1 = cam.observe(["grid"])
        o2 = cam.observe(["grid", "raw"])
        info = cam.request("info")["recording"]
        assert info["frames"] == 2
        done = cam.request("record_stop")["recording"]
        assert done["frames"] == 2
    rec = Recording(tmp_path / "preview")
    assert [e.kind for e in rec.entries] == ["observation", "observation"]
    assert [e.op for e in rec.entries] == ["observe", "observe"]
    assert [e.req_id for e in rec.entries] == [o1.header["reqId"], o2.header["reqId"]]
    assert all(e.grid for e in rec.entries)
    back = ReplaySource(rec)
    back.grab()
    np.testing.assert_array_equal(back.grab().sbs, o2.arrays["raw"])


def test_a_recording_line_names_its_request_and_older_lines_still_read(rec_dir, tmp_path) -> None:
    src = Recording(rec_dir)
    frame = ReplaySource(src).grab()
    w = RecordingWriter(tmp_path / "r", mode="WVGA", calibration_text=src.calibration_text,
                        calibration_meta=src.meta["calibration"], pose=src.pose(), pose_source="test", source={})
    w.put(frame, kind="observation", op="observe", req_id=7)
    w.put(frame, kind="observation", op="observe", req_id="step-12")
    w.put(frame, kind="observation", op="observe", req_id={"not": "scalar"})
    w.put(frame, kind="stream")
    w.close()
    lines = [json.loads(s) for s in (tmp_path / "r" / "frames.jsonl").read_text().splitlines()]
    assert [(d["op"], d["reqId"]) for d in lines] == [("observe", 7), ("observe", "step-12"), ("observe", None),
                                                       (None, None)]
    rec = Recording(tmp_path / "r")
    assert [(e.op, e.req_id) for e in rec.entries] == [("observe", 7), ("observe", "step-12"), ("observe", None),
                                                       (None, None)]
    # a recording written before these fields existed (decision 034's e1-eval recordings) reads as before
    old = tmp_path / "old"
    old.mkdir()
    for name in ("recording.json", "calibration.conf"):
        (old / name).write_bytes((tmp_path / "r" / name).read_bytes())
    (old / "sbs").mkdir()
    for d in lines:
        (old / d["sbs"]).write_bytes((tmp_path / "r" / d["sbs"]).read_bytes())
    (old / "frames.jsonl").write_text("".join(json.dumps({k: v for k, v in d.items() if k not in ("op", "reqId")}) + "\n"
                                              for d in lines))
    assert [(e.op, e.req_id) for e in Recording(old).entries] == [(None, None)] * 4


# -- suggestions ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["trial\n", "trial\r\n", "\ntrial", "a\nb"])
def test_a_trial_name_with_a_newline_is_refused(tmp_path, name) -> None:
    with pytest.raises(RecordingError):
        trial_dir(tmp_path, name)
    assert trial_dir(tmp_path, "trial").name == "trial"


@pytest.mark.parametrize("fps", ["fast", True, None, [5], {"x": 1}])
def test_a_non_numeric_or_boolean_max_fps_is_a_bad_request(rec_dir, fps) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st, CameraClient(st.url, TOKEN) as cam:
        with pytest.raises(ServiceError) as ei:
            cam.request("subscribe", include=["grid"], maxFps=fps)
        assert ei.value.code == "bad_request"


def test_a_grid_of_a_frame_without_a_recorded_mask_is_refused_before_the_frame_is_consumed(rec_nomask) -> None:
    with svc.ServiceThread(make_service(rec_nomask, loop=False)) as st, CameraClient(st.url, TOKEN) as cam:
        for include in (["grid"], ["mask"], ["grid_aux", "raw"]):
            with pytest.raises(ServiceError) as ei:
                cam.observe(include)
            assert ei.value.code == "mask_unavailable"
        assert cam.observe(["raw"]).header["frame"]["index"] == 0  # no frame was used up
        assert cam.observe(["raw"]).header["frame"]["index"] == 1


def test_the_client_message_limit_covers_the_largest_reply_and_can_be_set(rec_dir) -> None:
    """Every include at the largest mode, with a crop as wide as the image, plus the largest header and padding."""
    grid_cells = DEFAULT_GRID.shape[0] * DEFAULT_GRID.shape[1]
    worst = 0
    for mode in RESOLUTIONS:
        w2, h = sbs_size(mode)
        w = w2 // 2
        images = w2 * h * 3 + 2 * w * h * 3 + w * h  # raw, left, right, mask
        maps = 3 * w * h * 4  # disparity, depth, height_map (float32 over the crop, at most the whole image)
        grids = 2 * grid_cells * 4 + grid_cells * (4 + 4 + 1 + 1)  # grid; coverage, n_valid, filled, seen
        worst = max(worst, 8 + wire.MAX_HEADER_BYTES + images + maps + grids + 8 * 16)
    assert worst < camclient.MAX_MESSAGE_BYTES
    with svc.ServiceThread(make_service(rec_dir)) as st:
        with CameraClient(st.url, TOKEN, max_size=1 << 20) as cam:  # a WVGA side-by-side frame is 1.5 MB
            with pytest.raises(ConnectionClosed):
                cam.observe(["raw"])
        with CameraClient(st.url, TOKEN) as cam:
            assert cam.observe(["raw"]).arrays["raw"].shape == (376, 1344, 3)


def test_a_slow_replay_read_does_not_stall_other_requests_while_a_raw_stream_records(rec_dir, tmp_path) -> None:
    """A realtime replay's peek reads and decodes a PNG (about 76 ms at HD2K); here it takes 0.3 s. Requests from
    another client are answered meanwhile."""
    service = make_service(rec_dir, tmp_path, clock="realtime")
    real_peek = service.source.peek

    def slow_peek():
        time.sleep(0.3)
        return real_peek()

    service.source.peek = slow_peek
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam, CameraClient(st.url, TOKEN) as other:
        cam.request("record_start", trial="slow", rawFps=10)
        time.sleep(0.4)
        waits = []
        for _ in range(8):
            t0 = time.perf_counter()
            other.request("info")
            waits.append(time.perf_counter() - t0)
            time.sleep(0.05)
        cam.request("record_stop")
    assert max(waits) < 0.15, waits
