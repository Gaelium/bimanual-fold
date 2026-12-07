"""The camera service in the real loop (real/loop/camera.py; decision 046): what counts as a lost service. The loop's
lost-camera stop depends on CameraService mapping a dead or silent service to CameraLost, and on a refused request
not being taken for one (review round 1 of PR #36: this had no test)."""

from __future__ import annotations

import pytest
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from real.camera.client import ServiceError
from real.loop.camera import CameraLost, CameraService


class Client:
    def __init__(self, exc):
        self.exc = exc

    def observe(self, include, **kw):
        raise self.exc

    def request(self, op, **fields):
        raise self.exc


def service(exc) -> CameraService:
    cs = object.__new__(CameraService)  # no process: only the request path is under test
    cs.client = Client(exc)
    return cs


@pytest.mark.parametrize("exc", [
    ConnectionRefusedError(61, "Connection refused"),
    ConnectionResetError(54, "Connection reset by peer"),
    BrokenPipeError(32, "Broken pipe"),
    TimeoutError("no reply from the camera service"),
    EOFError("stream ended"),
    ConnectionClosedError(None, None),
    ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
])
def test_a_dead_or_silent_service_is_camera_lost(exc):
    for call in (lambda c: c.observe(("grid",)), lambda c: c.request("record_stop"), lambda c: c.info()):
        with pytest.raises(CameraLost) as e:
            call(service(exc))
        assert type(exc).__name__ in str(e.value) and e.value.__cause__ is exc


@pytest.mark.parametrize("exc", [
    ServiceError("observe: the connection was closed by the operator", "bad_request"),  # 'closed' in a refusal
    ServiceError("replay_seek: index out of range", "bad_request"),
    ValueError("bad frame"),
])
def test_a_refused_request_or_a_bug_is_not_camera_lost(exc):
    with pytest.raises(type(exc)):
        service(exc).observe(("grid",))
