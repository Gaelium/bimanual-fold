"""The real loop's safety rules in the design phase (spec 9 E4 readiness gate; decision 046; spec 3: "Real hardware only
with Connor present ... Keep the bridge's torque cap (0.6), 700 ms dead-man and slew limits at their defaults or
stricter").

- **Mock arms only.** Every bridge runs with `--mock` (robot-sim's MockBus: no serial port is opened). The loop refuses
  to start if any configured arm port is anything but the string "mock": a device path (/dev/tty.*, /dev/cu.*,
  /dev/ttyUSB*, /dev/ttyACM*), a COM port, or any existing character device.
- **Safety defaults kept.** A bridge command may set only the WebSocket port, `--watchdog-ms` at or under 700 (the
  two-arm setting is 450), and the mock's fault file and event log; every flag that could loosen a safety default
  (torque limit, temperature or load thresholds, speed, acceleration, gains) or open the bridge to the network or a
  browser origin is refused.
- **Loopback, and never Connor's ports.** Every port the loop binds or connects to is >= 5300 and not 5173, 5174 or
  5183; bridge URLs are ws://127.0.0.1:<port>.
"""

from __future__ import annotations

import os
import re
import socket
import stat
from urllib.parse import urlparse

FORBIDDEN_PORTS = (5173, 5174, 5183)
MIN_PORT = 5300
DEADMAN_MAX_MS = 700
SERIAL_PATTERNS = (re.compile(r"^/dev/(tty|cu)\.", re.I), re.compile(r"^/dev/tty(USB|ACM|S|AMA)\d*", re.I),
                   re.compile(r"^COM\d+$", re.I))
ALLOWED_BRIDGE_FLAGS = {"-u": 0, "-m": 1, "--mock": 0, "--ws-port": 1, "--watchdog-ms": 1, "--mock-fault-file": 1,
                        "--mock-event-log": 1}


class SafetyError(RuntimeError):
    """The loop refuses to start."""


def looks_like_serial_port(port: str) -> bool:
    p = str(port or "").strip()
    if not p or p.lower() == "mock":
        return False
    if any(rx.search(p) for rx in SERIAL_PATTERNS):
        return True
    try:
        return stat.S_ISCHR(os.stat(p).st_mode)
    except OSError:
        return False


def check_arm_ports(ports: dict[str, str]) -> None:
    """Every configured arm port must be the mock."""
    for arm, port in ports.items():
        if looks_like_serial_port(port):
            raise SafetyError(f"{arm}: port {port!r} is a serial device; the design-phase loop runs mock arms only")
        if port != "mock":
            raise SafetyError(f"{arm}: port {port!r} is not 'mock'; the design-phase loop runs mock arms only")


def check_port(port: int) -> int:
    p = int(port)
    if p in FORBIDDEN_PORTS or p < MIN_PORT or p > 65535:
        raise SafetyError(f"port {p}: the loop uses ports >= {MIN_PORT}, never {FORBIDDEN_PORTS}")
    return p


def free_port() -> int:
    """A free loopback port >= 5300 that is not one of Connor's dev servers' (the OS's ephemeral range)."""
    for _ in range(100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
        if p >= MIN_PORT and p not in FORBIDDEN_PORTS:
            return p
    raise SafetyError("no free port >= 5300")


def check_bridge_url(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "ws" or u.hostname not in ("127.0.0.1", "localhost", "::1") or u.port is None:
        raise SafetyError(f"bridge URL {url!r}: the loop's bridges are ws://127.0.0.1:<port>")
    check_port(u.port)


def check_bridge_command(cmd: list[str]) -> None:
    """A mock bridge with the safety defaults (module docstring)."""
    args = list(cmd[1:])
    if "--mock" not in args:
        raise SafetyError("the loop starts bridges with --mock only (no serial port)")
    i = 0
    while i < len(args):
        a = args[i]
        if a not in ALLOWED_BRIDGE_FLAGS:
            raise SafetyError(f"bridge flag {a!r} is not allowed in the design-phase loop")
        n = ALLOWED_BRIDGE_FLAGS[a]
        if n and i + 1 >= len(args):
            raise SafetyError(f"bridge flag {a} needs a value")
        if a == "-m" and args[i + 1] != "bridge":
            raise SafetyError("the loop runs `-m bridge` only")
        if a == "--ws-port":
            check_port(int(args[i + 1]))
        if a == "--watchdog-ms" and not 0 < int(args[i + 1]) <= DEADMAN_MAX_MS:
            raise SafetyError(f"--watchdog-ms {args[i + 1]}: the dead-man stays at or under {DEADMAN_MAX_MS} ms")
        i += 1 + n
