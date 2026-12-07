"""Mock arms for the real loop: robot-sim's bridge with its mock driver, one process per arm, and the fault injection and
timing of robot-sim's two-arm drill (decision 039; `src/store/realRobotFleet.drill.ts`), in Python.

Each arm is `python -m bridge --mock --ws-port P --watchdog-ms 450 --mock-fault-file F --mock-event-log L` started in
the robot-sim checkout's `packages/robot-sim-bridge` (the two-arm setting of packages/robot-sim-bridge/docs/two-arms.md;
450 ms is stricter than the 700 ms default). The torque cap (0.6), the slew and speed caps and every other safety
default are left at the bridge's own: `bridge_command` refuses any flag that could loosen them.

Faults (the drill's kinds):
- `thermal`, `overload`, `buserror`, `hang`: the mock driver's own (`FAULT_KINDS` of bridge/drivers/mock.py), written to
  the arm's fault file, which the mock applies at its next bus call and logs (`fault`).
- `kill` (SIGKILL) and `freeze` (SIGSTOP) of the arm's bridge process.
- `disconnect` (the page's socket to the bridge cut) and `deadman` (the arm's own target stream stopped with its torque
  on) are the page's: the Node runner injects them (fleet.py).

Timing, from the mocks' event logs (`time.monotonic()`, which every process on the machine shares), as the drill times
it: the other arm's torque-off after the faulted arm's own torque-off (thermal, overload, deadman, disconnect: both arms
off, the spread between them), after the faulted bridge's last logged write (kill, freeze: it logs nothing more, so the
true latency is at most this), or after the moment the mock applied the fault (buserror, hang). A killed, frozen, failed
or hung arm cannot be torqued off by anything (its bridge or its bus is gone; docs/two-arms.md): for those the faulted
arm keeps torque and only the other arm's stop is timed.

The pairing code each bridge prints is kept in memory only; the console log written to disk has it redacted.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from real.loop import safety

ARMS = ("left", "right")
WATCHDOG_MS = 450  # docs/two-arms.md: every bridge of a group runs with --watchdog-ms 450 (stricter than 700)
BOUND_MS = 700  # spec 9 E2: a fault on either arm torques off both within 700 ms
FILE_FAULTS = ("thermal", "overload", "buserror", "hang")  # the mock driver's FAULT_KINDS
SIGNAL_FAULTS = ("kill", "freeze")
PAGE_FAULTS = ("disconnect", "deadman")
FAULT_KINDS = ("thermal", "overload", "buserror", "hang", "disconnect", "deadman", "kill", "freeze")
# nothing can cut the faulted arm's torque (its bridge is dead or stopped, or its bus failed or hangs)
KEEPS_TORQUE = ("kill", "freeze", "buserror", "hang")
# the fleet's latched fault kind for each injected fault (the drill's table)
LATCHED_KIND = {"thermal": "thermal", "overload": "overload", "deadman": "deadman", "disconnect": "disconnect",
                "kill": "disconnect", "freeze": "command", "buserror": "command", "hang": "command"}
_CODE = re.compile(r"pairing code: (\S+)")


@dataclass
class MockBridge:
    arm: str
    port: int
    fault_file: Path
    event_log: Path
    console_log: Path
    proc: subprocess.Popen
    code: str = field(repr=False)
    _console: list[str] = field(default_factory=list, repr=False)

    def exited(self) -> bool:
        return self.proc.poll() is not None

    def set_faults(self, faults: dict) -> None:
        """Replace the fault file in one step (the mock re-reads it at its next bus call)."""
        tmp = self.fault_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(faults))
        os.replace(tmp, self.fault_file)

    def inject(self, kind: str) -> float:
        """Inject a file or signal fault; returns time.monotonic() at the injection."""
        t = time.monotonic()
        if kind in FILE_FAULTS:
            self.set_faults({kind: "all"})
        elif kind == "kill":
            self.proc.send_signal(signal.SIGKILL)
        elif kind == "freeze":
            self.proc.send_signal(signal.SIGSTOP)
        else:
            raise ValueError(f"{kind} is not a bridge-side fault (the page injects {PAGE_FAULTS})")
        return t

    def resume(self) -> None:
        if not self.exited():
            self.proc.send_signal(signal.SIGCONT)

    def clear_faults(self) -> None:
        if self.fault_file.exists() and not self.exited():
            self.set_faults({})

    def events(self) -> list[dict]:
        return read_events(self.event_log)

    def stop(self, timeout_s: float = 5.0) -> None:
        """SIGCONT (a frozen bridge), clear its faults (a hung bus), SIGTERM, then SIGKILL."""
        self.resume()
        self.clear_faults()
        if not self.exited():
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout_s)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout_s)


def bridge_command(python: str, port: int, fault_file: Path, event_log: Path, *, watchdog_ms: int = WATCHDOG_MS,
                   extra: tuple[str, ...] = ()) -> list[str]:
    """The mock bridge's command line; refuses anything that is not the mock or that loosens a safety default."""
    cmd = [python, "-u", "-m", "bridge", "--mock", "--ws-port", str(int(port)), "--watchdog-ms", str(int(watchdog_ms)),
           "--mock-fault-file", str(fault_file), "--mock-event-log", str(event_log), *extra]
    safety.check_bridge_command(cmd)
    return cmd


def start_bridge(arm: str, rs_dir: Path, python: str, case_dir: Path, *, port: int | None = None,
                 timeout_s: float = 20.0) -> MockBridge:
    """Start one mock bridge and read its pairing code (memory only). The bridge runs in robot-sim's bridge package, so
    its fault file and event log are passed as absolute paths (a relative case folder would name files it cannot
    open)."""
    case_dir = Path(case_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    port = safety.free_port() if port is None else safety.check_port(port)
    fault_file, event_log = case_dir / f"{arm}-faults.json", case_dir / f"{arm}-events.jsonl"
    console = case_dir / f"{arm}-bridge-console.log"
    cmd = bridge_command(python, port, fault_file, event_log)
    proc = subprocess.Popen(cmd, cwd=str(Path(rs_dir) / "packages" / "robot-sim-bridge"), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    lines: list[str] = []
    found: dict = {}
    ready = threading.Event()

    def pump() -> None:
        with console.open("w") as fh:
            for line in proc.stdout:  # type: ignore[union-attr]
                m = _CODE.search(line)
                if m:
                    found["code"] = m.group(1)
                    line = _CODE.sub("pairing code: <redacted>", line)
                lines.append(line)
                fh.write(line)
                fh.flush()
                if "code" in found and "safety: dead-man" in "".join(lines[-20:]):
                    ready.set()
        ready.set()

    threading.Thread(target=pump, name=f"bridge-{arm}", daemon=True).start()
    if not ready.wait(timeout_s) or "code" not in found or proc.poll() is not None:
        proc.kill()
        raise RuntimeError(f"mock bridge {arm} did not start: {''.join(lines)[-2000:]}")
    return MockBridge(arm, port, fault_file, event_log, console, proc, found["code"], lines)


# ---------------------------------------------------------------------------
# Event logs and the drill's timing
# ---------------------------------------------------------------------------

def read_events(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line being written as we read
            continue
    return out


def torque_off(events: list[dict]) -> float | None:
    """The first torque-off after the arm was last enabled (None while it has torque, or never had it)."""
    last_on = -1
    for i, e in enumerate(events):
        if e.get("event") == "torque" and e.get("on"):
            last_on = i
    if last_on < 0:
        return None
    for e in events[last_on + 1:]:
        if e.get("event") == "torque" and e.get("on") is False:
            return float(e["t"])
    return None


def torque_on_at(events: list[dict]) -> float | None:
    ons = [float(e["t"]) for e in events if e.get("event") == "torque" and e.get("on")]
    return ons[-1] if ons else None


def last_write(events: list[dict], before: float = float("inf")) -> float | None:
    w = [float(e["t"]) for e in events if e.get("event") == "write" and float(e["t"]) <= before]
    return w[-1] if w else None


def fault_applied(events: list[dict]) -> float | None:
    """When the mock applied an injected fault (its first `fault` event with a fault in it)."""
    for e in events:
        if e.get("event") == "fault" and e.get("faults"):
            return float(e["t"])
    return None


def writes_after(events: list[dict], t: float | None) -> int:
    if t is None:
        return 0
    return sum(1 for e in events if e.get("event") == "write" and float(e["t"]) > t)


def max_write_gap_ms(events: list[dict], t0: float, t1: float) -> float | None:
    """The longest gap between target writes in [t0, t1] (both ends count), ms."""
    ts = [t0] + [float(e["t"]) for e in events if e.get("event") == "write" and t0 <= float(e["t"]) <= t1] + [t1]
    if t1 <= t0:
        return None
    return max((b - a) * 1000.0 for a, b in zip(ts, ts[1:]))


def stop_timing(kind: str, arm: str, events: dict[str, list[dict]], t_injected: float | None = None) -> dict:
    """The drill's numbers for a fault of `kind` on `arm` (module docstring). Review round 5: a stop the fault did not
    cause is not a pass. The spread must not be negative (the other arm torqued off before the faulted bridge's last
    write or before the mock applied the fault), and, given the injection time (`time.monotonic()`, the mocks' clock),
    every torque-off timed must follow it (`offs_after_injection`; None when it is not given)."""
    other = "right" if arm == "left" else "left"
    offs = {a: torque_off(events[a]) for a in ARMS}
    keeps = kind in KEEPS_TORQUE
    t_ref: float | None
    if kind in SIGNAL_FAULTS:
        t_ref, ref = last_write(events[arm]), "faulted bridge's last logged write"
    elif kind in ("buserror", "hang"):
        t_ref, ref = fault_applied(events[arm]), "mock applied the fault"
    else:
        both = [offs[a] for a in ARMS if offs[a] is not None]
        t_ref, ref = (min(both) if both else None), "first arm's torque-off"
    other_off = offs[other]
    if kind in KEEPS_TORQUE or kind in SIGNAL_FAULTS:
        spread = (other_off - t_ref) * 1000.0 if other_off is not None and t_ref is not None else None
    else:
        spread = ((max(offs.values()) - min(offs.values())) * 1000.0
                  if offs["left"] is not None and offs["right"] is not None else None)
    faulted_kept = offs[arm] is None
    after_inj = (None if t_injected is None
                 else all(t > t_injected for t in offs.values() if t is not None))
    ok = (other_off is not None and spread is not None and 0.0 <= spread <= BOUND_MS
          and (faulted_kept if keeps else offs[arm] is not None) and after_inj is not False)
    applied = fault_applied(events[arm])
    return {
        "kind": kind, "arm": arm, "other": other, "reference": ref,
        "t_ref": t_ref, "faulted_off_t": offs[arm], "other_off_t": other_off,
        "spread_ms": None if spread is None else round(spread, 2), "bound_ms": BOUND_MS,
        "faulted_kept_torque": faulted_kept, "faulted_can_be_cut": not keeps,
        "detection_ms": (round((offs[arm] - applied) * 1000.0, 1) if applied is not None and offs[arm] is not None
                         else None),
        "writes_after_off": {a: writes_after(events[a], offs[a]) for a in ARMS},
        "t_injected": t_injected, "offs_after_injection": after_inj,
        "stop_ok": bool(ok),
    }
