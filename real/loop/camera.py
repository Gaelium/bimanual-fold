"""The camera service for the real loop: `python -m real.camera serve --source replay` on loopback (decision 046).

The loop talks to the service only through its wire protocol (real/camera/PROTOCOL.md, via real.camera.client): the
same observe requests a live ZED Mini session makes. The service is started on a free loopback port >= 5300 (never
5173, 5174, 5183) with the replayed stream in step mode (each observe serves the next frame, in recorded order) and
`--record-root` set to the trial's folder, so `record_start` writes the trial log's raw frames and grids with the
service's own recorder and bounds. The pairing code it prints is kept in memory only (the console log has it
redacted).

A replay does not respond to the mock arms: the cloth in its frames moved as the simulated episode moved it, whatever
the loop commands.

`CameraLost` is raised for anything that means the service is gone or not answering (a closed connection, a timeout,
an OS error); a `ServiceError` (a refused request) is never taken for one, whatever its message says, and is not
caught here (the loop stops both arms on it as on any other error).
"""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from real.camera.client import CameraClient
from real.camera.errors import CameraServiceError
from real.loop import safety
from real.loop.trial_log import CAMERA_MAX_BYTES, CAMERA_MAX_FRAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
_CODE = re.compile(r"pairing code: (\S+)")


class CameraLost(RuntimeError):
    pass


class CameraService:
    def __init__(self, recording: Path, record_root: Path, console_log: Path, *, python: str = sys.executable,
                 timeout_s: float = 60.0, client_timeout_s: float = 10.0):
        self.port = safety.free_port()
        record_root.mkdir(parents=True, exist_ok=True)
        cmd = [python, "-u", "-m", "real.camera", "serve", "--source", "replay", "--recording", str(recording),
               "--clock", "step", "--port", str(self.port), "--record-root", str(record_root),
               "--record-max-frames", str(CAMERA_MAX_FRAMES), "--record-max-gib", str(CAMERA_MAX_BYTES / 2 ** 30)]
        self.console_log = Path(console_log)
        self.proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, start_new_session=True)
        found: dict = {}
        ready = threading.Event()

        def pump() -> None:
            with self.console_log.open("w") as fh:
                for line in self.proc.stdout:  # type: ignore[union-attr]
                    m = _CODE.search(line)
                    if m:
                        found["code"] = m.group(1)
                        line = _CODE.sub("pairing code: <redacted>", line)
                    fh.write(line)
                    fh.flush()
                    if "code" in found and ("listening" in line or "serving" in line or "ws://" in line):
                        ready.set()
            ready.set()

        threading.Thread(target=pump, name="camera-console", daemon=True).start()
        deadline = time.monotonic() + timeout_s
        self.client: CameraClient | None = None
        last: Exception | None = None
        while time.monotonic() < deadline and self.proc.poll() is None:
            if "code" in found:
                try:
                    self.client = CameraClient(f"ws://127.0.0.1:{self.port}", found["code"], timeout_s=client_timeout_s)
                    break
                except OSError as e:  # not listening yet
                    last = e
            time.sleep(0.2)
        if self.client is None:
            self.kill()
            raise RuntimeError(f"camera service did not start ({last}); see {self.console_log}")
        self._code = found["code"]

    # -- requests ---------------------------------------------------------------------------------------------
    def _guard(self, fn, *a, **k):
        try:
            return fn(*a, **k)
        except CameraServiceError:  # the service answered: a refusal, not a lost service
            raise
        except (OSError, TimeoutError, EOFError) as e:
            raise CameraLost(f"{type(e).__name__}: {e}") from e
        except Exception as e:  # websockets' ConnectionClosed and friends
            if type(e).__name__.startswith("ConnectionClosed") or "closed" in str(e).lower():
                raise CameraLost(f"{type(e).__name__}: {e}") from e
            raise

    def info(self) -> dict:
        return self._guard(self.client.request, "info")

    def observe(self, include=("grid",), **kw):
        return self._guard(self.client.observe, include, **kw)

    def request(self, op: str, **fields) -> dict:
        return self._guard(self.client.request, op, **fields)

    def kill(self) -> float:
        """SIGKILL the service (the lost-camera fault); returns time.monotonic() at the kill."""
        t = time.monotonic()
        if self.proc.poll() is None:
            self.proc.kill()
        return t

    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except Exception:  # noqa: BLE001
                pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)


def grid_of(obs) -> np.ndarray:
    return np.asarray(obs.arrays["grid"], np.float32)
