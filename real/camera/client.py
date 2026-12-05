"""A synchronous Python client of the camera service (the trial runner's and the tests' side; PROTOCOL.md).

    with CameraClient("ws://127.0.0.1:5310", token) as cam:
        obs = cam.observe(["grid"])          # obs.arrays["grid"]: (2, ny, nx) float32 [mask, height]

The pairing code is held in memory only. Like Simulo's bridge client, it refuses a service whose protocol version is
older than its own.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import cv2
import numpy as np
from websockets.sync.client import connect

from real.camera import wire
from real.camera.errors import CameraServiceError

CLIENT_PROTOCOL_VERSION = 1
# The largest reply (every include at HD2K, a crop as wide as the image) is about 66 MiB; test_camera_trial_logs checks
# this default covers it. A websockets limit, not a buffer: nothing is allocated up front.
MAX_MESSAGE_BYTES = 96 * 1024 ** 2


class ServiceError(CameraServiceError):
    """An {ok: false} reply; `code` is the service's."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


class OutdatedService(CameraServiceError):
    code = "outdated_service"


@dataclass
class ClientObservation:
    header: dict
    arrays: dict[str, np.ndarray]
    round_trip_s: float


def decode_images(header: dict, blobs: dict) -> dict[str, np.ndarray]:
    out = {}
    for e in header.get("blobs", []):
        b = blobs[e["name"]]
        if e["encoding"] == "raw":
            out[e["name"]] = b
        else:
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
            out[e["name"]] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im
    return out


class CameraClient:
    def __init__(self, url: str, token: str, *, origin: str | None = None, timeout_s: float = 10.0,
                 max_size: int = MAX_MESSAGE_BYTES):
        # legacy=True: a plain connection we close ourselves (websockets 17's documented way to connect directly).
        # A reply larger than max_size closes the connection (1009) and the next call raises ConnectionClosed.
        self.ws = connect(url, origin=origin, open_timeout=timeout_s, max_size=int(max_size), compression=None,
                          proxy=None, legacy=True)
        self.timeout_s = float(timeout_s)
        self._req = 0
        self.events: list[dict] = []
        reply = self.request("auth", token=token)
        svc = reply.get("service") or {}
        ver = svc.get("protocolVersion", 0)
        if not isinstance(ver, int) or ver < CLIENT_PROTOCOL_VERSION:
            self.ws.close()
            raise OutdatedService(f"camera service protocol {ver} < {CLIENT_PROTOCOL_VERSION}: refusing it")
        self.service = svc

    def __enter__(self) -> "CameraClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.ws.close()

    def _recv(self, deadline: float):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("no reply from the camera service")
        return self.ws.recv(timeout=left)

    def request(self, op: str, **fields) -> dict:
        """A JSON request answered by a JSON reply (every op but observe)."""
        self._req += 1
        rid = self._req
        self.ws.send(json.dumps({"reqId": rid, "op": op, **fields}))
        deadline = time.monotonic() + self.timeout_s
        while True:
            msg = self._recv(deadline)
            if isinstance(msg, bytes):
                continue  # a subscription frame
            d = json.loads(msg)
            if "event" in d:
                self.events.append(d)
                continue
            if d.get("reqId") != rid:
                continue
            if not d.get("ok"):
                raise ServiceError(f"{op}: {d.get('error')}", str(d.get("code", "")))
            return d

    def observe(self, include=("grid",), *, scale: int = 1, image_encoding: str = "raw", fresh: bool = True) -> ClientObservation:
        self._req += 1
        rid = self._req
        t0 = time.perf_counter()
        self.ws.send(json.dumps({"reqId": rid, "op": "observe", "include": list(include), "scale": scale,
                                 "imageEncoding": image_encoding, "fresh": fresh}))
        deadline = time.monotonic() + self.timeout_s
        while True:
            msg = self._recv(deadline)
            if isinstance(msg, bytes):
                header, blobs = wire.unpack(msg)
                if header.get("reqId") != rid:
                    continue
                if header.get("protocolVersion", 0) < CLIENT_PROTOCOL_VERSION:
                    raise OutdatedService("observation from an older protocol")
                return ClientObservation(header, decode_images(header, blobs), time.perf_counter() - t0)
            d = json.loads(msg)
            if "event" in d:
                self.events.append(d)
                continue
            if d.get("reqId") == rid and not d.get("ok"):
                raise ServiceError(f"observe: {d.get('error')}", str(d.get("code", "")))

    def next_pushed(self, timeout_s: float | None = None):
        """The next pushed message: a ClientObservation (subscription) or an event dict."""
        deadline = time.monotonic() + (self.timeout_s if timeout_s is None else timeout_s)
        while True:
            msg = self._recv(deadline)
            if isinstance(msg, bytes):
                header, blobs = wire.unpack(msg)
                if header.get("subscription"):
                    return ClientObservation(header, decode_images(header, blobs), 0.0)
                continue
            d = json.loads(msg)
            if "event" in d:
                return d
