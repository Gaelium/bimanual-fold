"""The Python side of the Node fleet runner (real/loop/node/fleet.loop.ts; decision 046).

The runner loads robot-sim's real-robot stack from a clean checkout at bimanual-fold's lock pin (`realArmsLoop`, the
per-arm stores and their mirror, `simulationStore`) with that checkout's own vitest, in Node, and takes requests from
here over one loopback TCP connection (JSON lines; the protocol is in the runner's header). This side listens on
127.0.0.1 at a free port >= 5300 and passes the port and a random token to the runner in its environment; the runner's
first line must carry the token.

`FleetLink.request(op, **fields)` sends a request and waits for its answer; `send_pose(q, t)` streams the twin's pose
(not answered; the mirror reads it from `simulationStore`); pushed events (`fault`, `arm`, `barrier_started`) are
stamped with `time.monotonic()` on arrival, kept in `events`, and handed to any `on_event` listeners.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from real.loop import safety

RUNNER_DIR = Path(__file__).resolve().parent / "node"
CONFIG = RUNNER_DIR / "vitest.loop.config.mjs"


class FleetError(RuntimeError):
    pass


class FleetLink:
    def __init__(self, rs_dir: Path, log_path: Path, *, start_timeout_s: float = 90.0):
        self.rs_dir = Path(rs_dir)
        vitest = self.rs_dir / "node_modules" / ".bin" / "vitest"
        if not vitest.exists():
            raise FleetError(f"{vitest} missing: run `pnpm install --frozen-lockfile` in the robot-sim checkout")
        self._token = secrets.token_hex(16)
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._srv.bind(("127.0.0.1", 0))
            self.port = safety.check_port(self._srv.getsockname()[1])
        except BaseException:  # a refused port (or a failed bind) leaves no socket open
            self._srv.close()
            raise
        self._srv.listen(1)
        self._srv.settimeout(start_timeout_s)
        env = {**os.environ, "LOOP_RS": str(self.rs_dir), "LOOP_CONTROL_PORT": str(self.port),
               "LOOP_CONTROL_TOKEN": self._token}
        self.log_path = Path(log_path)
        self._log = self.log_path.open("w")
        self.proc = subprocess.Popen([str(vitest), "run", "--config", str(CONFIG)], cwd=str(self.rs_dir), env=env,
                                     stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            conn, _ = self._srv.accept()
        except socket.timeout:
            self.proc.kill()
            raise FleetError(f"the fleet runner did not connect within {start_timeout_s} s (log {self.log_path})")
        finally:
            self._srv.close()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._conn = conn
        self._rfile = conn.makefile("r", encoding="utf-8")
        self._send_lock = threading.Lock()
        hello = json.loads(self._rfile.readline() or "{}")
        if hello.get("op") != "hello" or not secrets.compare_digest(str(hello.get("token", "")), self._token):
            conn.close()
            self.proc.kill()
            raise FleetError("the fleet runner's first line did not carry the token")
        self._next = 0
        self._pending: dict[int, queue.Queue] = {}
        self._plock = threading.Lock()
        self.events: list[dict] = []
        self.listeners: list[Callable[[dict], None]] = []
        self.closed = False
        self._reader = threading.Thread(target=self._read, name="fleet-reader", daemon=True)
        self._reader.start()

    # -- wire --------------------------------------------------------------------------------------------------
    def _send(self, obj: dict) -> None:
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
        with self._send_lock:
            self._conn.sendall(data)

    def _read(self) -> None:
        try:
            for line in self._rfile:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if "event" in msg:
                    msg["t_mono"] = time.monotonic()
                    self.events.append(msg)
                    for cb in list(self.listeners):
                        try:
                            cb(msg)
                        except Exception:  # noqa: BLE001 - a listener never stops the reader
                            pass
                    continue
                with self._plock:
                    q = self._pending.pop(int(msg.get("id", -1)), None)
                if q is not None:
                    q.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            self.closed = True
            with self._plock:
                for q in self._pending.values():
                    q.put({"ok": False, "error": "fleet runner connection closed"})
                self._pending.clear()

    def request(self, op: str, timeout_s: float = 30.0, **fields) -> dict:
        if self.closed:
            raise FleetError("fleet runner connection closed")
        q: queue.Queue = queue.Queue(maxsize=1)
        with self._plock:
            self._next += 1
            rid = self._next
            self._pending[rid] = q
        self._send({"id": rid, "op": op, **fields})
        try:
            msg = q.get(timeout=timeout_s)
        except queue.Empty:
            with self._plock:
                self._pending.pop(rid, None)
            raise FleetError(f"{op}: no answer within {timeout_s} s") from None
        if not msg.get("ok"):
            raise FleetError(f"{op}: {msg.get('error')}")
        return msg

    def send_pose(self, q: dict[str, list[float]], t: float) -> None:
        if not self.closed:
            self._send({"op": "pose", "q": q, "t": float(t)})

    def close(self, timeout_s: float = 20.0) -> int | None:
        if not self.closed:
            try:
                self.request("exit", timeout_s=5.0)
            except (FleetError, OSError):
                pass
        try:
            self.proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            # vitest forks workers; the runner was started in its own session, so its process group is all of them
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
            self.proc.wait(5)
        try:
            self._conn.close()
        except OSError:
            pass
        self._log.close()
        return self.proc.returncode


PROFILES_DIR = Path(__file__).resolve().parents[2] / "models" / "profiles"


def mock_profile(side: str, bridge_port: int) -> dict:
    """The arm's committed cloth-gripper servo profile (models/profiles/am-arm200-<side>-cloth.profile.json, read, never
    written) for a mock arm: its own design zeros (every joint 2048, the mock servos' start) taken as the calibration
    (`calibrated: true`; E3 calibrates the real arms), and its bridge at ws://127.0.0.1:<bridge_port>. Nothing else
    changes: joint order, ids, signs, ticks per radian, tick limits and the motion block are the profile's."""
    p = json.loads((PROFILES_DIR / f"am-arm200-{side}-cloth.profile.json").read_text())
    url = f"ws://127.0.0.1:{int(bridge_port)}"
    safety.check_bridge_url(url)
    p["calibrated"] = True
    p["connection"] = {**(p.get("connection") or {}), "bridgeUrl": url}
    return p
