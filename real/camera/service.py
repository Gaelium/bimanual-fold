"""The camera service: a WebSocket server on loopback with robot-sim's bridge rules (PROTOCOL.md).

Who may connect, as in robot-sim's bridge (packages/robot-sim-bridge: bridge/server.py, docs/protocol.md, protocol v3):

- **Loopback only.** The bridge defaults to 127.0.0.1 and lets a flag move it; this service refuses any other address
  (`listen` raises before binding), since frames of the room and the pairing code have no business on a network.
- **Origin allowlist at the handshake.** A handshake whose Origin header is not on the list gets HTTP 403. The default
  list is the bridge's (https://simulo.dev); `--allow-origin` adds one, `--allow-dev-origins` adds the app's Vite dev
  server (http://localhost:5173 and http://127.0.0.1:5173; allowing an Origin binds nothing). A client that sends no
  Origin is not a browser and passes this check; it still has to pair.
- **Pairing code as the first frame.** A code of 32 hex characters, new on every start, printed to the console and never
  logged or recorded. The first frame must be {reqId, op: "auth", token}; anything else gets {ok: false, code:
  "pairing_failed"} and the socket is closed with 4401. One attempt per connection; no frame within 5 s closes it too.
  Until a connection pairs nothing reaches the ops below.
- **Protocol version.** PROTOCOL_VERSION travels in the auth reply (`service: {name, version, protocolVersion}`) and in
  every binary header; a client refuses an older service (client.py). Bump it only when an old peer would misread a
  message, as the bridge does.

Processing runs on one worker thread, so one frame is in the pipeline at a time whatever the number of clients; a
subscription sends its next frame only after the previous one has been written, so a slow client never queues frames.

The trial log (spec 9 E4) holds what a client's `observe` processed and, with `rawFps`, a raw stream taken by a task that
belongs to that one recording: it ends when its recording stops, so it never writes into the next trial. Subscription
frames (a preview) are never recorded. It also keeps background subtraction's empty-table reference as it was at
`record_start`, and `set_background` is refused until the recording stops. When the recorder stops by itself (a bound,
a failed write) every paired client gets `recording_stopped`, and the observation that found it is still answered.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import secrets
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import websockets
from websockets.asyncio.server import serve

from real.camera import wire
from real.camera.errors import BadRequest, CameraServiceError, MaskUnavailable, RecordingError, ReplayEnded
from real.camera.masks import MAX_REFERENCE_FRAMES, BackgroundSubtraction
from real.camera.processor import IMAGE_INCLUDES, INCLUDES, SCALES, Observation, Processor
from real.camera.recording import RecordingWriter, trial_dir

PROTOCOL_VERSION = 1
SERVICE_NAME = "bimanual-fold-camera"
SERVICE_VERSION = "1.0.0"
DEFAULT_PORT = 5310
RESERVED_PORTS = (5173, 5174, 5183)  # the app's Vite dev server and the owner's own dev servers: never bound
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = ("https://simulo.dev",)  # the bridge's default
DEV_ORIGINS: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")  # the bridge's --allow-dev-origins
CLOSE_PAIRING_FAILED = 4401
PAIRING_FAILED_CODE = "pairing_failed"
AUTH_TIMEOUT_S = 5.0
MAX_REQUEST_BYTES = 64 * 1024
MAX_SUBSCRIBE_FPS = 15.0  # the ZED Mini's HD2K rate
JPEG_QUALITY = 90

_PAIRING_REQUIRED_ERROR = ("pairing required: this camera service only accepts a paired client. Enter the pairing code "
                           "printed in the camera service's terminal.")
_PAIRING_REJECTED_ERROR = ("pairing code rejected: copy the code from the terminal where the camera service is running "
                           "(it changes every time the service starts).")


def is_loopback_host(host: object) -> bool:
    if not isinstance(host, str) or not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_origin(text: str) -> str:
    """A browser origin `scheme://host[:port]` (http or https), nothing else; the bridge's --allow-origin rule."""
    parts = urlsplit(text.strip())
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.path not in ("", "/") or parts.query
            or parts.fragment or parts.username is not None):
        raise ValueError(f"expected a browser origin like https://example.com or http://localhost:4173, got {text!r}")
    return f"{parts.scheme}://{parts.netloc.lower()}"


def resolve_origins(*, dev: bool, extra: Sequence[str]) -> list[str]:
    origins = list(DEFAULT_ALLOWED_ORIGINS)
    for o in [*(DEV_ORIGINS if dev else ()), *extra]:
        o = parse_origin(o)
        if o not in origins:
            origins.append(o)
    return origins


def _error(req_id: object, err: Exception) -> dict:
    code = err.code if isinstance(err, CameraServiceError) else "internal"
    return {"reqId": req_id, "ok": False, "code": code, "error": str(err)}


class CameraService:
    def __init__(self, source, processor: Processor, *, calibration_text: str, calibration_meta: dict | None = None,
                 pose_source: str = "", allowed_origins: Sequence[str] = DEFAULT_ALLOWED_ORIGINS,
                 pairing_token: str | None = None, auth_timeout_s: float = AUTH_TIMEOUT_S,
                 record_root: str | Path | None = None, record_max_frames: int = 2000,
                 record_max_bytes: int = 4 * 1024 ** 3, observe_timeout_s: float = 2.0,
                 log: Callable[[str], None] = lambda s: print(s, flush=True)):
        self.source = source
        self.processor = processor
        self.calibration_text = calibration_text
        self.calibration_meta = calibration_meta or {}
        self.pose_source = pose_source
        self.allowed_origins = tuple(allowed_origins)
        self._token = pairing_token if pairing_token else secrets.token_hex(16)
        self.auth_timeout_s = float(auth_timeout_s)
        self.record_root = Path(record_root) if record_root is not None else None
        self.record_max_frames = int(record_max_frames)
        self.record_max_bytes = int(record_max_bytes)
        self.observe_timeout_s = float(observe_timeout_s)
        self.log = log
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-pipeline")
        self._clients: set = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recorder: RecordingWriter | None = None
        self._recording: dict | None = None
        self._stream_task: asyncio.Task | None = None
        self.bound: list[tuple] = []

    @property
    def pairing_token(self) -> str:
        return self._token

    # -- lifecycle -------------------------------------------------------------------------------------------------

    def listen(self, host: str, port: int):
        """The websockets server (an async context manager). Loopback addresses only; never the reserved ports."""
        if not is_loopback_host(host):
            raise ValueError(f"the camera service binds a loopback address only (127.0.0.1, ::1 or localhost), not {host!r}")
        if int(port) in RESERVED_PORTS:
            raise ValueError(f"port {port} is reserved ({RESERVED_PORTS}); use one at or above 5300")
        self._loop = asyncio.get_running_loop()
        self.source.on_status = self._on_status
        self.source.start()
        # The Origin is checked twice: by our hook, which names a refused page in one console line (websockets 17 logs a
        # refusal only at debug level), and by websockets' own `origins` check behind it.
        return serve(self._handle, host, int(port), origins=[None, *self.allowed_origins], max_size=MAX_REQUEST_BYTES,
                     compression=None, server_header=None, process_request=self._check_origin)

    def _check_origin(self, connection, request):
        """None lets the handshake go on; a 403 response refuses it (a foreign, empty-string or repeated Origin)."""
        values = request.headers.get_all("Origin")
        if not values or (len(values) == 1 and values[0] in self.allowed_origins):
            return None
        self.log(f"[camera] refused a browser page from origin {', '.join(map(repr, values))}: not on the allowlist "
                 "(--allow-origin adds one)")
        return connection.respond(HTTPStatus.FORBIDDEN, "Failed to open a WebSocket connection: invalid Origin header.\n")

    def check_bound(self, server) -> list[tuple]:
        """The bound addresses; raises unless every one is loopback."""
        self.bound = [s.getsockname() for s in server.sockets]
        for addr in self.bound:
            if not ipaddress.ip_address(addr[0]).is_loopback:
                server.close()
                raise RuntimeError(f"bound a non-loopback address {addr}")
        return self.bound

    async def serve_forever(self, host: str, port: int) -> None:
        async with self.listen(host, port) as server:
            self.check_bound(server)
            st = self.source.status()
            self.log(f"[camera] {SERVICE_NAME} v{SERVICE_VERSION} (protocol {PROTOCOL_VERSION}) listening on "
                     f"ws://{host}:{self.bound[0][1]}  —  source {st['kind']}, {st['mode']}")
            self.log(f"[camera] pairing code: {self._token}")
            self.log("[camera] give it to the client (Simulo's camera panel or a script). It changes on every start.")
            self.log(f"[camera] browser origins allowed: {', '.join(self.allowed_origins) or '(none)'}")
            await asyncio.Future()

    def close(self) -> None:
        r, self._recorder = self._recorder, None
        self._recording = None
        self._cancel_stream()
        if r is not None:
            r.close(raise_on_error=False)
        self.source.close()
        self._executor.shutdown(wait=True)

    # -- status pushes ---------------------------------------------------------------------------------------------

    def _on_status(self, event: dict) -> None:
        """From the capture thread: push to every paired client on the event loop."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        tag = event.get("code", "ok")
        self.log(f"[camera] {event['event']}: {event.get('error', '')}".rstrip(": ") if tag != "ok" else "[camera] camera ok")
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._broadcast(event)))

    async def _broadcast(self, event: dict) -> None:
        text = json.dumps(event)
        for ws in list(self._clients):
            try:
                await ws.send(text)
            except Exception:  # noqa: BLE001 - a closed client is dropped by its own handler
                pass

    # -- connections -----------------------------------------------------------------------------------------------

    async def _handle(self, ws) -> None:
        peer = getattr(ws, "remote_address", "?")
        if not await self._authenticate(ws):
            self.log(f"[camera] refused unpaired client: {peer}")
            return
        self._clients.add(ws)
        sub: asyncio.Task | None = None
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    await ws.send(json.dumps(_error(0, BadRequest("requests are JSON text frames"))))
                    continue
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        raise ValueError
                except ValueError:
                    await ws.send(json.dumps(_error(0, BadRequest("invalid JSON"))))
                    continue
                req_id = msg.get("reqId", 0)
                op = msg.get("op")
                try:
                    if op == "subscribe":
                        args = self._observe_args(msg)
                        fps = msg.get("maxFps", 5.0)
                        if (not isinstance(fps, (int, float)) or isinstance(fps, bool)
                                or not 0 < fps <= MAX_SUBSCRIBE_FPS):
                            raise BadRequest(f"maxFps is a number in (0, {MAX_SUBSCRIBE_FPS:g}]")
                        fps = float(fps)
                        if sub is not None:
                            sub.cancel()
                        sub = asyncio.ensure_future(self._subscription(ws, args, fps))
                        await ws.send(json.dumps({"reqId": req_id, "ok": True}))
                    elif op == "unsubscribe":
                        if sub is not None:
                            sub.cancel()
                            sub = None
                        await ws.send(json.dumps({"reqId": req_id, "ok": True}))
                    elif op == "observe":
                        data = await self._run(self._observe_sync, req_id, self._observe_args(msg))
                        await ws.send(data)
                    else:
                        reply = await self._dispatch(op, msg)
                        await ws.send(json.dumps({"reqId": req_id, "ok": True, **reply}))
                except CameraServiceError as e:
                    await ws.send(json.dumps(_error(req_id, e)))
                except Exception as e:  # noqa: BLE001 - every failure is answered, never a dropped request
                    await ws.send(json.dumps(_error(req_id, e)))
        except websockets.ConnectionClosed:
            pass
        finally:
            if sub is not None:
                sub.cancel()
            self._clients.discard(ws)

    async def _authenticate(self, ws) -> bool:
        try:
            raw = await asyncio.wait_for(ws.recv(), self.auth_timeout_s)
        except asyncio.TimeoutError:
            await self._close_unpaired(ws)
            return False
        except websockets.ConnectionClosed:
            return False
        req_id: object = 0
        op = token = None
        try:
            msg = json.loads(raw)
        except (ValueError, TypeError):
            msg = None
        if isinstance(msg, dict):
            req_id, op, token = msg.get("reqId", 0), msg.get("op"), msg.get("token")
        if op == "auth" and isinstance(token, str) and hmac.compare_digest(token.encode("utf-8"), self._token.encode("utf-8")):
            await ws.send(json.dumps({"reqId": req_id, "ok": True, "service": self.identity()}))
            return True
        try:
            await ws.send(json.dumps({"reqId": req_id, "ok": False, "code": PAIRING_FAILED_CODE,
                                      "error": _PAIRING_REJECTED_ERROR if op == "auth" else _PAIRING_REQUIRED_ERROR}))
        except websockets.ConnectionClosed:
            return False
        await self._close_unpaired(ws)
        return False

    async def _close_unpaired(self, ws) -> None:
        try:
            await ws.close(CLOSE_PAIRING_FAILED, "pairing failed")
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def identity() -> dict:
        return {"name": SERVICE_NAME, "version": SERVICE_VERSION, "protocolVersion": PROTOCOL_VERSION}

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn, *args)

    # -- ops -------------------------------------------------------------------------------------------------------

    @staticmethod
    def _observe_args(msg: dict) -> dict:
        include = msg.get("include", ["grid"])
        if not isinstance(include, list) or not all(isinstance(x, str) for x in include):
            raise BadRequest("include is a list of names")
        scale = msg.get("scale", 1)
        enc = msg.get("imageEncoding", "raw")
        if enc not in wire.ENCODINGS:
            raise BadRequest(f"imageEncoding is one of {wire.ENCODINGS}")
        if not isinstance(scale, int) or isinstance(scale, bool) or scale not in SCALES:
            raise BadRequest(f"scale is one of {SCALES}")
        bad = [x for x in include if x not in INCLUDES]
        if bad or not include:
            raise BadRequest(f"include must name some of {INCLUDES}; got {include}")  # before a frame is consumed
        fresh = msg.get("fresh", True)
        if not isinstance(fresh, bool):  # the string "false" would be truthy
            raise BadRequest(f"fresh is a JSON boolean (true or false), got {fresh!r}")
        return {"include": include, "scale": scale, "encoding": enc, "fresh": fresh}

    def _observe_sync(self, req_id: object, args: dict, subscription: bool = False) -> bytes:
        next_has_mask = getattr(self.source, "next_has_mask", None)
        self.processor.precheck(args["include"], next_has_mask() if next_has_mask is not None else None)
        t0 = time.monotonic()
        frame = self.source.grab(fresh=args["fresh"], timeout_s=self.observe_timeout_s)
        t_grab = time.monotonic() - t0
        obs = self.processor.process(frame, args["include"], args["scale"])
        rec = self._recorder
        if rec is not None and not subscription:  # a subscription (a preview) is not a trial-log observation
            grid = None
            if obs.grid is not None:
                g = obs.grid
                grid = {"mask": g.mask, "height": g.height, "height_unclipped": g.height_unclipped, "coverage": g.coverage,
                        "n_valid": g.n_valid, "filled": g.filled, "seen": g.seen}
            try:
                rec.put(frame, grid=grid, kind="observation", op="observe", req_id=req_id)
            except RecordingError as e:
                # the recorder stops and every client hears why; this observation is still answered (a step replay's
                # frame is never lost to the recorder)
                self._stop_recording_sync(str(e), expected=rec)
        return self._pack(req_id, obs, args, t_grab, subscription)

    def _pack(self, req_id: object, obs: Observation, args: dict, t_grab: float, subscription: bool) -> bytes:
        f = obs.frame
        blobs = []
        t0 = time.perf_counter()
        for name, a in obs.arrays.items():
            if name in IMAGE_INCLUDES and args["encoding"] != "raw":
                ext = ".jpg" if args["encoding"] == "jpeg" and name != "mask" else ".png"
                enc = "jpeg" if ext == ".jpg" else "png"
                img = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if a.ndim == 3 else a
                params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if enc == "jpeg" else [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ok, buf = cv2.imencode(ext, img, params)
                if not ok:
                    raise BadRequest(f"could not encode {name}")
                blobs.append((name, buf.tobytes(), {"dtype": "uint8", "shape": list(a.shape), "encoding": enc}))
            else:
                blobs.append((name, a, {}))
        t_enc = time.perf_counter() - t0
        g = self.processor.grid_spec
        header = {
            "type": "observation", "reqId": None if subscription else req_id, "ok": True, "subscription": subscription,
            "protocolVersion": PROTOCOL_VERSION,
            "frame": {"index": f.index, "source": self.source.kind, "mode": self.processor.calibration.mode,
                      "eye_size": list(f.eye_size), "t_capture_wall": f.t_wall, "source_t_s": f.source_t_s,
                      "age_s": time.monotonic() - f.t_mono},
            "timings_s": {"grab": t_grab, **{k: round(v, 6) for k, v in obs.timings_s.items()}, "encode": t_enc},
            "roi": list(obs.roi) if obs.roi is not None else None,
            "scale": args["scale"],
            "grid": {**g.to_dict(), "channels": ["mask", "height"], "height_units": "m",
                     "layout": "rows from y_max down to y_min, columns from x_min to x_max (table frame)"},
            "cloth_height_median_m": obs.grid.cloth_height_median_m if obs.grid is not None else None,
        }
        return wire.pack(header, blobs)

    async def _subscription(self, ws, args: dict, fps: float) -> None:
        period = 1.0 / fps
        loop = asyncio.get_running_loop()
        while True:
            t0 = loop.time()
            try:
                data = await self._run(self._observe_sync, None, args, True)
            except asyncio.CancelledError:
                raise
            except (ReplayEnded, BadRequest, MaskUnavailable, RecordingError) as e:
                await ws.send(json.dumps({"event": "subscription_error", "code": e.code, "error": str(e)}))
                return
            except CameraServiceError as e:
                # Camera errors are broadcast by the source (camera_error / camera_ok); configuration errors end it.
                if e.code in ("pose_missing", "calibration"):
                    await ws.send(json.dumps({"event": "subscription_error", "code": e.code, "error": str(e)}))
                    return
                await asyncio.sleep(0.5)
                continue
            await ws.send(data)  # returns once written: at most one frame in flight per client
            await asyncio.sleep(max(0.0, period - (loop.time() - t0)))

    async def _dispatch(self, op: object, msg: dict) -> dict:
        if op == "auth":
            raise BadRequest("already paired")
        if op == "info":
            return self.info()
        if op == "set_background":
            n = msg.get("frames", 3)
            if not isinstance(n, int) or not 1 <= n <= MAX_REFERENCE_FRAMES:
                raise BadRequest(f"frames is an integer 1..{MAX_REFERENCE_FRAMES}")
            return await self._run(self._set_background_sync, n)
        if op == "replay_seek":
            idx = msg.get("index")
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise BadRequest("index is an integer")
            self.source.seek(idx)
            return {"source": self.source.status()}
        if op == "record_start":
            return await self._run(self._start_recording_sync, msg.get("trial"), msg.get("rawFps", 0))
        if op == "record_stop":
            return await self._run(self._client_stop_recording_sync)
        raise BadRequest(f"unknown op: {op!r}")

    def info(self) -> dict:
        rec = None
        if self._recorder is not None:
            r = self._recorder
            rec = {**(self._recording or {}), "frames": r.n, "bytes": r.bytes, "dropped": r.dropped,
                   "stopped_reason": r.stopped_reason}
        return {"service": self.identity(), "source": self.source.status(), "camera": self.processor.describe(),
                "pose_source": self.pose_source, "recording": rec,
                "record_root_set": self.record_root is not None}

    def _set_background_sync(self, n: int) -> dict:
        masker = self.processor.masker
        if not isinstance(masker, BackgroundSubtraction):
            raise BadRequest(f"the mask source is {masker.name!r}, not background subtraction")
        if self._recorder is not None:
            # a trial log keeps the one reference it started with (background.png), so its replay rebuilds its masks
            raise BadRequest("set_background is refused while recording: the trial log keeps the reference it started "
                             "with; record_stop first")
        imgs = []
        for _ in range(n):
            frame = self.source.grab(fresh=True, timeout_s=self.observe_timeout_s)
            imgs.append(self.processor.rectified(frame)[0])
        masker.set_reference(imgs, source="set_background")
        return {"mask": masker.describe()}

    def _start_recording_sync(self, trial: object, raw_fps: object) -> dict:
        if self.record_root is None:
            raise RecordingError("no record root: start the service with --record-root")
        if self._recorder is not None:
            raise RecordingError("already recording")
        if not isinstance(raw_fps, (int, float)) or isinstance(raw_fps, bool) or not 0 <= raw_fps <= MAX_SUBSCRIBE_FPS:
            raise BadRequest(f"rawFps is a number 0..{MAX_SUBSCRIBE_FPS:g}")
        if raw_fps and self.source.kind == "replay" and getattr(self.source, "clock", "") == "step":
            raise BadRequest("a step replay has no stream to record: rawFps must be 0")
        d = trial_dir(self.record_root, trial)  # type: ignore[arg-type]
        masker = self.processor.masker
        bg = bg_meta = None
        if isinstance(masker, BackgroundSubtraction) and masker.ready:
            bg = masker.reference_rgb
            bg_meta = {"frames": masker.reference_frames, "mask": masker.describe()}
        self._recorder = RecordingWriter(
            d, mode=self.processor.calibration.mode, calibration_text=self.calibration_text,
            calibration_meta=self.calibration_meta, pose=self.processor.pose, pose_source=self.pose_source,
            source={**self.source.status(), "service": self.identity()}, max_frames=self.record_max_frames,
            max_bytes=self.record_max_bytes, notes=f"trial log {trial}", background=bg, background_meta=bg_meta)
        self._recording = {"trial": trial, "rawFps": raw_fps}
        rec = self._recorder
        if raw_fps and self._loop is not None:
            self._loop.call_soon_threadsafe(lambda: self._start_stream(float(raw_fps), rec))
        return {"recording": {"trial": trial, "rawFps": raw_fps, "max_frames": self.record_max_frames,
                              "max_bytes": self.record_max_bytes}}

    def _start_stream(self, fps: float, rec: RecordingWriter) -> None:
        """On the event loop: the raw stream of `rec`, unless `rec` has already stopped."""
        if self._recorder is not rec:
            return
        old = self._stream_task
        if old is not None:
            old.cancel()  # a stopped recording's task, if it has not seen its stop yet
        trial = (self._recording or {}).get("trial")
        self._stream_task = asyncio.get_running_loop().create_task(self._stream_raw(fps, rec), name=f"raw-stream {trial}")

    def _cancel_stream(self) -> None:
        """From any thread: end the raw stream task (it also ends by itself at its next tick, being bound to its
        recording)."""
        task, self._stream_task = self._stream_task, None
        loop = self._loop
        if task is not None and loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)

    async def _stream_raw(self, fps: float, rec: RecordingWriter) -> None:
        """Raw frames of `rec` at its own rate (live or realtime replay), never through the pipeline. Returns as soon as
        `rec` is no longer the service's recording. The source is read off the event loop (a replay decodes a PNG)."""
        last = -1
        while self._recorder is rec:
            f = await asyncio.to_thread(self.source.peek)
            if self._recorder is not rec:
                return
            if f is not None and f.index != last:
                last = f.index
                try:
                    rec.put(f, kind="stream")
                except RecordingError as e:
                    await self._run(self._stop_recording_sync, str(e), rec)
                    return
            await asyncio.sleep(1.0 / fps)

    def _client_stop_recording_sync(self) -> dict:
        """record_stop. A write that had failed is still an error for the client, after the recorder is closed."""
        out = self._stop_recording_sync("stopped by the client")
        if out is None:
            raise RecordingError("not recording")
        rec = out["recording"]
        if rec.get("error"):
            raise RecordingError(f"recording {rec.get('trial')} failed: {rec['error']} ({rec['frames']} frames written "
                                 f"before it, in {rec['path']})")
        return out

    def _stop_recording_sync(self, reason: str, expected: RecordingWriter | None = None) -> dict | None:
        """On the pipeline thread: close the current recording (only if it is `expected`, when given) and end its raw
        stream. Every paired client gets `recording_stopped` unless the client stopped it and nothing failed. None if
        there was nothing to stop."""
        r = self._recorder
        if r is None or (expected is not None and r is not expected):
            return None
        self._recorder = None
        info = dict(self._recording or {})
        self._recording = None
        self._cancel_stream()
        summary = r.close(raise_on_error=False)
        out = {**info, **summary, "error": r.error, "path": str(Path(r.root.name))}
        by_client = reason == "stopped by the client"
        if r.error is not None or not by_client:
            self.log(f"[camera] recording {info.get('trial')} stopped: {reason}"
                     + (f" (write failed: {r.error})" if r.error and r.error not in reason else "")
                     + f"; {summary['frames']} frames kept")
            if self._loop is not None and not self._loop.is_closed():
                ev = {"event": "recording_stopped", "trial": info.get("trial"), "reason": reason, "error": r.error,
                      **summary, "path": out["path"]}
                self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._broadcast(ev)))
        return {"recording": out}


class ServiceThread:
    """A service listening in a background thread's event loop (scripts and tests: the readiness gate, the bench).

        with ServiceThread(service) as st:   # st.url is ws://127.0.0.1:<ephemeral port>
            ...
    """

    def __init__(self, service: CameraService, host: str = "127.0.0.1", port: int = 0):
        import threading

        self.service = service
        self.host = host
        self.port = int(port)
        self.url = ""
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Future | None = None
        self._thread = threading.Thread(target=self._main, name="camera-service", daemon=True)

    def _main(self) -> None:
        async def run() -> None:
            self._loop = asyncio.get_running_loop()
            self._stop = self._loop.create_future()
            try:
                async with self.service.listen(self.host, self.port) as server:
                    bound = self.service.check_bound(server)
                    host = bound[0][0]
                    self.url = f"ws://{'[' + host + ']' if ':' in host else host}:{bound[0][1]}"
                    self._ready.set()
                    await self._stop
            except BaseException as exc:  # noqa: BLE001 - surfaced to start()
                self._error = exc
                self._ready.set()

        asyncio.run(run())

    def start(self) -> "ServiceThread":
        self._thread.start()
        self._ready.wait(30)
        if self._error is not None:
            raise self._error
        if not self.url:
            raise RuntimeError("the camera service did not start")
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(lambda: self._stop.done() or self._stop.set_result(None))
        self._thread.join(timeout=30)
        self.service.close()

    def __enter__(self) -> "ServiceThread":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
