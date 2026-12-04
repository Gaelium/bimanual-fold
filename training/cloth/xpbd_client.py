"""Python client of robot-sim's XPBD episode server, `xpbd-serve` protocol v1 (decision 030).

robot-sim's `training/cloth-headless/XPBD-SERVE.md` (at the commit in
`robot_sim.lock.json`) is the protocol: one JSON request per line on the
server's stdin, one JSON reply per line on its stdout, vertex positions as
base64 of little-endian float32, SI units, quaternions [w, x, y, z]. This
module starts the server from a robot-sim checkout (`pnpm headless:build`
must have built `training/cloth-headless/dist/main.js`), sends requests one
at a time and returns the replies as dicts, raising `XpbdServeError` (with
the protocol's error code and field path) when the server refuses one.

Memory and time. Nothing here is sized from simulated data: replies are read
line by line with a hard cap on a line's length (`MAX_REPLY_BYTES`, from the
server's caps: 64 envs x 16,384 vertices x 12 bytes in base64 fits), each
read waits at most `timeout_s`, and the server's stderr goes to a file, not a
pipe that could fill. `positions()` refuses a reply with more values than the
server's garment cap allows.

    with XpbdServer.start() as srv:
        srv.open(envs=2)
        r = srv.reset(envs=[{"env": 0, "garment": "shirt.json", "seed": 1000}])
        x = positions(r["envs"][0])
"""

from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = "xpbd-serve"
PROTOCOL_VERSION = 1
DIST_MAIN = Path("training/cloth-headless/dist/main.js")
# The server's own caps (XPBD-SERVE.md "Caps"): garments of at most 16,384 vertices, at most 1,024 envs.
MAX_GARMENT_VERTICES = 16_384
MAX_ENVS = 64  # the server's default --max-envs; this client never asks for more
# One reply line: every env's positions in base64 (4/3 x 12 bytes per vertex) plus the JSON around them.
MAX_REPLY_BYTES = MAX_ENVS * MAX_GARMENT_VERTICES * 16 + (4 << 20)
# One request line: per env 2 grippers x 256 keyframes (the server's cap) at up to 256 bytes of JSON each, plus the
# env's other fields. The server's default cap (1 MiB) is too small for a batch of 50 fold steps (about 3.4 MB).
REQUEST_BYTES_PER_ENV = 2 * 256 * 256 + 16 * 1024
SERVER_MAX_REQUEST_BYTES = 64 << 20  # the server's largest --max-request-bytes
DEFAULT_TIMEOUT_S = 600.0  # a step of 64 envs runs about 10 s of simulated time in under 2 minutes (XPBD-SERVE.md)


class XpbdServeError(RuntimeError):
    """The server refused a request (`code` is the protocol's error code), died, or did not answer in time."""

    def __init__(self, code: str, message: str, path: str | None = None):
        super().__init__(f"{code}: {message}" + (f" (at {path})" if path else ""))
        self.code = code
        self.message = message
        self.path = path


def encode_positions(x: np.ndarray) -> str:
    """base64 of little-endian float32, 3 per vertex (the protocol's array encoding)."""
    a = np.ascontiguousarray(np.asarray(x, dtype="<f4").reshape(-1, 3))
    return base64.b64encode(a.tobytes()).decode("ascii")


def decode_positions(s: str, max_vertices: int = MAX_GARMENT_VERTICES) -> np.ndarray:
    """(N, 3) float32 positions from the protocol's base64; refuses more than `max_vertices` vertices."""
    if len(s) > (max_vertices * 12 * 4) // 3 + 8:
        raise XpbdServeError("client", f"positions longer than {max_vertices} vertices")
    raw = base64.b64decode(s, validate=True)
    if len(raw) % 12:
        raise XpbdServeError("client", f"positions of {len(raw)} bytes are not whole vertices")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 3)


def positions(env_result: dict) -> np.ndarray:
    """The positions of one env result, float64 (N, 3), checked against `vertexCount`."""
    x = decode_positions(env_result["positions"]).astype(np.float64)
    n = env_result.get("vertexCount")
    if n is not None and len(x) != int(n):
        raise XpbdServeError("client", f"env {env_result.get('env')}: {len(x)} positions for vertexCount {n}")
    return x


def request_cap(max_envs: int) -> int:
    """The request-line cap for a batch of `max_envs` envs (known bounds, not the requests' contents)."""
    return int(min(SERVER_MAX_REQUEST_BYTES, max(1 << 20, int(max_envs) * REQUEST_BYTES_PER_ENV)))


def server_command(robot_sim_dir: Path, executor: str = "gpu", max_envs: int = MAX_ENVS, node: str = "node") -> list[str]:
    """The command line that starts `xpbd-serve` from a robot-sim checkout (run it with cwd = the checkout)."""
    if executor not in ("gpu", "oracle"):
        raise ValueError(f"executor must be gpu or oracle, got {executor!r}")
    if not 1 <= int(max_envs) <= MAX_ENVS:
        raise ValueError(f"max_envs must be 1 to {MAX_ENVS}, got {max_envs}")
    return [node, str(DIST_MAIN), "xpbd-serve", "--executor", executor, "--max-envs", str(int(max_envs)),
            "--max-request-bytes", str(request_cap(max_envs))]


class XpbdServer:
    """One `xpbd-serve` process. Use `XpbdServer.start()` as a context manager; `close()` stops it."""

    def __init__(self, proc: subprocess.Popen, stderr_path: Path | None, timeout_s: float = DEFAULT_TIMEOUT_S,
                 max_request_bytes: int = 1 << 20):
        self.proc = proc
        self.max_request_bytes = int(max_request_bytes)  # the server's request cap: longer lines are refused here
        self.stderr_path = stderr_path
        self.timeout_s = float(timeout_s)
        self._id = 0
        self._lines: queue.Queue = queue.Queue(maxsize=4)
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.info: dict = {}
        self.wall_in_server_s = 0.0  # sum of the server's own wallMs over this client's requests
        self.wall_in_requests_s = 0.0  # sum of the client's round-trip times

    @classmethod
    def start(cls, robot_sim_dir: Path | None = None, executor: str = "gpu", max_envs: int = MAX_ENVS,
              stderr_path: Path | None = None, timeout_s: float = DEFAULT_TIMEOUT_S, command: list[str] | None = None) -> XpbdServer:
        """Start the server from `robot_sim_dir` (default: `tools.robot_sim.find_robot_sim()`), check `hello`.

        `command` replaces the server command (tests use a stand-in); it runs with cwd = robot_sim_dir.
        """
        if robot_sim_dir is None:
            from tools.robot_sim import find_robot_sim

            robot_sim_dir = find_robot_sim()
        robot_sim_dir = Path(robot_sim_dir)
        if command is None:
            if not (robot_sim_dir / DIST_MAIN).is_file():
                raise XpbdServeError("client", f"{robot_sim_dir / DIST_MAIN} is missing: run `pnpm headless:build` in {robot_sim_dir}")
            command = server_command(robot_sim_dir, executor, max_envs)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
        err = open(stderr_path, "ab") if stderr_path is not None else subprocess.DEVNULL
        try:
            proc = subprocess.Popen(command, cwd=robot_sim_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                    bufsize=0)
        finally:
            if stderr_path is not None:
                err.close()
        srv = cls(proc, stderr_path, timeout_s, request_cap(max_envs))
        try:
            srv.info = srv.hello()
        except BaseException:
            srv.kill()
            raise
        if srv.info.get("protocol") != PROTOCOL or srv.info.get("version") != PROTOCOL_VERSION:
            srv.kill()
            raise XpbdServeError("client", f"not {PROTOCOL} v{PROTOCOL_VERSION}: {srv.info.get('protocol')} v{srv.info.get('version')}")
        return srv

    # -- transport ----------------------------------------------------------------------------------
    def _read_loop(self) -> None:
        out = self.proc.stdout
        assert out is not None
        while True:
            line = out.readline(MAX_REPLY_BYTES + 1)
            if not line:
                self._lines.put(None)
                return
            if len(line) > MAX_REPLY_BYTES and not line.endswith(b"\n"):
                self._lines.put(XpbdServeError("client", f"a reply line is longer than {MAX_REPLY_BYTES} bytes"))
                self.kill()
                return
            self._lines.put(line)

    def call(self, cmd: str, **fields: Any) -> dict:
        """Send one request and return its reply; raise XpbdServeError on a refusal, a dead server or a timeout."""
        if self.proc.poll() is not None:
            raise XpbdServeError("client", f"the server has exited (code {self.proc.returncode}); see {self.stderr_path}")
        self._id += 1
        rid = self._id
        line = json.dumps({"v": PROTOCOL_VERSION, "id": rid, "cmd": cmd, **fields}, separators=(",", ":")) + "\n"
        if len(line) > self.max_request_bytes:
            raise XpbdServeError("too_large", f"{cmd} request of {len(line)} bytes is over the server's cap of "
                                              f"{self.max_request_bytes}; not sent")
        t0 = time.perf_counter()
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(line.encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise XpbdServeError("client", f"cannot write to the server: {e}; see {self.stderr_path}") from e
        try:
            got = self._lines.get(timeout=self.timeout_s)
        except queue.Empty:
            self.kill()
            raise XpbdServeError("timeout", f"no reply to {cmd} within {self.timeout_s:.0f} s; the server was stopped") from None
        if got is None:
            raise XpbdServeError("client", f"the server closed its output during {cmd}; see {self.stderr_path}")
        if isinstance(got, XpbdServeError):
            raise got
        self.wall_in_requests_s += time.perf_counter() - t0
        try:
            reply = json.loads(got)
        except json.JSONDecodeError as e:
            raise XpbdServeError("client", f"unreadable reply to {cmd}: {got[:200]!r}") from e
        if not isinstance(reply, dict) or reply.get("v") != PROTOCOL_VERSION:
            raise XpbdServeError("client", f"reply to {cmd} is not a v{PROTOCOL_VERSION} envelope: {str(reply)[:200]}")
        if reply.get("id") is None and not reply.get("ok"):  # a line the server could not read (too_large, parse)
            e = reply.get("error") or {}
            raise XpbdServeError(str(e.get("code", "unknown")), str(e.get("message", "")), e.get("path"))
        if reply.get("id") != rid:
            raise XpbdServeError("client", f"reply id {reply.get('id')!r} does not match request id {rid}")
        if not reply.get("ok"):
            e = reply.get("error") or {}
            raise XpbdServeError(str(e.get("code", "unknown")), str(e.get("message", "")), e.get("path"))
        self.wall_in_server_s += float(reply.get("wallMs", 0.0)) / 1000.0
        return reply

    # -- commands -----------------------------------------------------------------------------------
    def hello(self) -> dict:
        return self.call("hello")

    def open(self, envs: int, **solver: Any) -> dict:
        """Create the batch: `dt`, `substeps`, `detectEvery`, `vtCapacity`, `eeCapacity` (the protocol's names)."""
        return self.call("open", envs=int(envs), **solver)

    def reset(self, envs: list[dict]) -> dict:
        return self.call("reset", envs=envs)

    def step(self, envs: list[dict]) -> dict:
        return self.call("step", envs=envs)

    def close_env(self, env: int) -> dict:
        return self.call("close", env=int(env))

    def close(self, timeout_s: float = 30.0) -> None:
        """Ask the server to stop, then wait for it (kill it if it does not stop)."""
        if self.proc.poll() is None:
            try:
                self.call("close")
            except XpbdServeError:
                pass
            try:
                self.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.kill()
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                if f is not None:
                    f.close()
            except OSError:
                pass

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def __enter__(self) -> XpbdServer:
        return self

    def __exit__(self, *exc: object) -> None:
        if exc[0] is None:
            self.close()
        else:
            self.kill()


def robot_sim_env_dir() -> Path | None:
    """ROBOT_SIM_DIR if set (the checkout every run of this backend should name)."""
    v = os.environ.get("ROBOT_SIM_DIR")
    return Path(v) if v else None
