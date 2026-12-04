"""Hardware-session capture over robot-sim's bridge: touch readings and the servo-response log (decision 035).

Runs ONLY in the hardware phase's Calibrate session, which Connor starts
(docs/hardware/calibration.md). It speaks the bridge's existing wire protocol
v3 (robot-sim packages/robot-sim-bridge/docs/protocol.md: auth, connect,
read_state, write_targets, set_torque, estop, the safety_estop push frame); no
bridge change. Every safeguard of the bridge stays on: the 0.6 torque cap, the
700 ms dead-man, the thermal and overload watchdogs. The tool adds its own:

- touches never enable torque (the bridge opens the bus with torque off; Connor
  moves the arm by hand, as Simulo's calibration wizard has him do);
- the servo plan starts and ends at the arm's park pose and moves one joint at
  a time inside the planning limits (models/joint-limits.json), its whole path
  collision-checked (servo_fit.hardware_plan), no faster than the profile's
  mirror slew cap (2.0 rad/s by default, never more); the tool refuses to start
  unless the arm is within START_TOL_RAD of the plan's start, seeds the goals with
  the present pose before torque comes on (nothing snaps), streams every
  SEND_INTERVAL_S (well inside the dead-man), and stops on a safety_estop frame,
  on any bridge error, and on Ctrl-C (which sends estop);
- the pairing code is read from the BRIDGE_TOKEN environment variable or
  typed at a hidden prompt; it is never printed or logged.

Dependencies: the standard library, numpy, and `websockets` (the bridge's own
requirement, robot-sim packages/robot-sim-bridge/bridge/requirements.txt), so it
runs in the bridge's Python. websockets is imported only when a real bridge is
used; tests drive the same code with a fake.

Usage (hardware session only):
    python -m real.calibration.capture touches --arm left --sheet grid --out <raw>/left-grid.jsonl --port /dev/tty.usbmodemXXXX
    python -m real.calibration.capture servo --arm left --plan <plan.json> --out <raw>/left-servo.jsonl --port ... --hardware-session
The excitation plan comes from `python -m real.calibration.servo_fit plan` (collision-checked there).
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import math
import os
import select
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from real.calibration.servo_log import ServoLogWriter, mapping_from_profile, rad_to_ticks, ticks_to_rad

PROTOCOL_VERSION = 3
SEND_INTERVAL_S = 0.025  # robot-sim's mirror sends every 25 ms (profile motion default)
HEARTBEAT_S = 0.2  # re-send held goals while waiting (the bridge's dead-man is 700 ms)
MAX_SPEED_RAD_S = 2.0  # never faster than the mirror's default slew cap (robot-sim profileDefaults.ts:46)
RAMP_SPEED_RAD_S = 0.3  # to and from the plan's start
START_TOL_RAD = 0.10  # the arm must already be this close to the plan's start (its park pose) on every joint
TOUCH_READS = 10
TOUCH_MAX_SPREAD_TICKS = 3  # the arm must be still: 3 ticks = 4.6 mrad
MAX_FRAME_BYTES = 1 << 20
TOUCH_FORMAT = "bimanual-fold-touch-log/1"
REPO_ROOT = Path(__file__).resolve().parents[2]


class BridgeError(RuntimeError):
    """The bridge answered ok: false."""


class SafetyStop(RuntimeError):
    """The bridge pushed safety_estop: torque is already cut bus-side."""


class BridgeClient:
    """Synchronous client for one bridge connection (protocol v3). `transport` is injectable for tests.

    A transport has send(text), recv(timeout) -> text and close().
    """

    def __init__(self, url: str, token: str, *, transport=None, timeout: float = 5.0) -> None:
        if transport is None:
            from websockets.sync.client import connect  # the bridge's own dependency

            transport = _WsTransport(connect(url, open_timeout=timeout, max_size=MAX_FRAME_BYTES))  # no Origin header
        self.t = transport
        self.timeout = timeout
        self._req = 0
        self.safety_reason: str | None = None
        reply = self.request("auth", token=token)
        ver = (reply.get("bridge") or {}).get("protocolVersion", 0)
        if ver < PROTOCOL_VERSION:
            raise BridgeError(f"bridge protocol {ver} < {PROTOCOL_VERSION}: refusing to drive hardware through it")
        self.bridge = reply["bridge"]

    def request(self, op: str, **payload) -> dict:
        self._req += 1
        rid = self._req
        self.t.send(json.dumps({"reqId": rid, "op": op, **payload}))
        deadline = time.monotonic() + self.timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise BridgeError(f"no answer to {op} within {self.timeout} s")
            msg = json.loads(self.t.recv(left))
            if msg.get("event") == "safety_estop":
                self.safety_reason = str(msg.get("reason", ""))
                raise SafetyStop(self.safety_reason)
            if msg.get("reqId") != rid:
                continue
            if not msg.get("ok"):
                raise BridgeError(f"{op}: {msg.get('error')} ({msg.get('code', '')})")
            return msg

    def connect_bus(self, port: str, baud: int, ids: list[int], protocol: str | None) -> dict:
        r = self.request("connect", port=port, baud=int(baud), servoIds=list(ids), **({"protocol": protocol} if protocol else {}))
        self.bridge = {**self.bridge, **r.get("bridge", {})}
        return r

    def read_state(self, ids: list[int]) -> list[dict]:
        return self.request("read_state", ids=list(ids))["servos"]

    def write_targets(self, targets: list[dict]) -> None:
        self.request("write_targets", targets=targets)

    def set_torque(self, enable: bool, ids: list[int] | None = None) -> None:
        self.request("set_torque", enable=bool(enable), **({"ids": list(ids)} if ids is not None else {}))

    def estop(self) -> None:
        self.request("estop")

    def close(self) -> None:
        try:
            self.request("disconnect")
        except (BridgeError, SafetyStop, OSError):
            pass
        self.t.close()


class _WsTransport:
    def __init__(self, ws) -> None:
        self.ws = ws

    def send(self, text: str) -> None:
        self.ws.send(text)

    def recv(self, timeout: float) -> str:
        return self.ws.recv(timeout=timeout)

    def close(self) -> None:
        self.ws.close()


# ---------------------------------------------------------------------------
# Touches (torque off)
# ---------------------------------------------------------------------------


def capture_touch(client: BridgeClient, ids: list[int], *, reads: int = TOUCH_READS, period: float = 0.02,
                  max_spread: int = TOUCH_MAX_SPREAD_TICKS, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Median ticks of `reads` reads, and whether the arm held still (every servo's spread <= max_spread ticks)."""
    rows = []
    for k in range(reads):
        got = {int(s["id"]): int(s["ticks"]) for s in client.read_state(ids)}
        missing = [i for i in ids if i not in got]
        if missing:
            raise BridgeError(f"servos {missing} missing from read_state")
        rows.append([got[i] for i in ids])
        if k + 1 < reads:
            sleep(period)
    a = np.array(rows)
    spread = (a.max(0) - a.min(0)).astype(int)
    return {"ticks": {str(i): int(round(float(np.median(a[:, k])))) for k, i in enumerate(ids)},
            "spread": {str(i): int(s) for i, s in zip(ids, spread)}, "reads": reads, "still": bool(np.all(spread <= max_spread))}


def write_touch_header(fh, *, arm: str, sheet: str, profile: dict, tool: str, created: str, bridge: dict, notes: str = "") -> None:
    fh.write(json.dumps({"format": TOUCH_FORMAT, "kind": "header", "arm": arm, "sheet": sheet, "created": created,
                         "profile": {"profileId": profile.get("profileId"), "joints": mapping_from_profile(profile)},
                         "touch_tool": tool, "bridge": bridge, "notes": notes}, separators=(",", ":")) + "\n")
    fh.flush()


def write_touch_log(path: Path | str, q_by_label: dict, profile: dict, *, arm: str, sheet: str,
                    tool: str = "synthetic", created: str = "synthetic") -> Path:
    """A touch log as run_touches writes it, from joint angles (rad, the profile's first joints): synthetic sessions."""
    mapping = mapping_from_profile(profile)
    with Path(path).open("x") as fh:
        write_touch_header(fh, arm=arm, sheet=sheet, profile=profile, tool=tool, created=created, bridge={"version": "synthetic"})
        for t, (lab, q) in enumerate(q_by_label.items()):
            ticks = {str(m["servoId"]): int(rad_to_ticks(v, m)) for v, m in zip(q, mapping)}
            for m in mapping[len(q):]:
                ticks[str(m["servoId"])] = int(m["zeroOffsetTicks"])
            fh.write(json.dumps({"kind": "touch", "label": lab, "t": float(t), "ticks": ticks, "spread": {k: 0 for k in ticks},
                                 "reads": TOUCH_READS, "still": True}, separators=(",", ":")) + "\n")
    return Path(path)


def load_touches(path: Path | str, n_joints: int = 6) -> dict:
    """{label: q (n_joints,) rad} of the last still touch per label, plus the header, from a touch log."""
    lines = Path(path).read_text().splitlines()
    head = json.loads(lines[0])
    if head.get("format") != TOUCH_FORMAT:
        raise ValueError(f"not a {TOUCH_FORMAT} log")
    by_name = {m["jointName"]: m for m in head["profile"]["joints"]}
    from tools.arm_model import JOINTS

    mapping = [by_name[f"{head['arm']}_{j}"] for j in JOINTS[:n_joints]]  # arm joints in kinematic order, by name
    out = {}
    for text in lines[1:]:
        obj = json.loads(text)
        if obj.get("kind") != "touch" or not obj.get("still"):
            continue
        out[obj["label"]] = np.array([float(ticks_to_rad(obj["ticks"][str(m["servoId"])], m)) for m in mapping])
    return {"header": head, "q": out}


def run_touches(client: BridgeClient, profile: dict, labels: list[str], out: Path, *, arm: str, sheet: str, tool: str,
                ask: Callable[[str], str] = input, sleep: Callable[[float], None] = time.sleep) -> int:
    """Interactive: for each label, Connor holds the touch point on it and presses Enter. Torque stays off."""
    ids = [int(j["servoId"]) for j in profile["joints"]]
    client.set_torque(False)  # the bus opens with torque off; say so again before anyone handles the arm
    t0 = time.monotonic()
    n = 0
    with Path(out).open("x") as fh:
        write_touch_header(fh, arm=arm, sheet=sheet, profile=profile, tool=tool,
                           created=dt.datetime.now().isoformat(timespec="seconds"), bridge=client.bridge)
        for lab in labels:
            while True:
                reply = ask(f"[{arm} {sheet}] Hold the touch point on {lab}, keep still, press Enter (s = skip, q = quit): ").strip().lower()
                if reply == "q":
                    return n
                if reply == "s":
                    break
                r = capture_touch(client, ids, sleep=sleep)
                fh.write(json.dumps({"kind": "touch", "label": lab, "t": round(time.monotonic() - t0, 3), **r}, separators=(",", ":")) + "\n")
                fh.flush()
                if r["still"]:
                    n += 1
                    break
                print(f"  moved during the reads (spread {r['spread']} ticks): hold still and press Enter again")
    return n


# ---------------------------------------------------------------------------
# Servo-response plan (torque on)
# ---------------------------------------------------------------------------


def load_plan(path: Path | str) -> dict:
    d = json.loads(Path(path).read_text())
    for k in ("t", "q", "segments", "joint_names", "limits"):
        if k not in d:
            raise ValueError(f"plan misses {k!r}")
    d["t"], d["q"], d["limits"] = np.asarray(d["t"], float), np.asarray(d["q"], float), np.asarray(d["limits"], float)
    return d


def check_plan(plan: dict, max_speed: float) -> None:
    """Refuse a plan outside its limits or faster than max_speed (rad/s) between samples."""
    q, t, lim = plan["q"], plan["t"], plan["limits"]
    if np.any(q < lim[:, 0] - 1e-9) or np.any(q > lim[:, 1] + 1e-9):
        raise ValueError("plan leaves the joint limits")
    v = np.abs(np.diff(q, axis=0)) / np.maximum(np.diff(t)[:, None], 1e-9)
    if np.any(v > max_speed * (1 + 1e-6)):
        raise ValueError(f"plan asks for {v.max():.3f} rad/s, above the {max_speed} rad/s cap")


def _step_toward(cur: np.ndarray, tgt: np.ndarray, max_step: float) -> np.ndarray:
    return cur + np.clip(tgt - cur, -max_step, max_step)


def run_plan(client: BridgeClient, profile: dict, plan: dict, writer: ServoLogWriter, *,
             clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
             wait_enter: Callable[[float], bool] | None = None, interval: float = SEND_INTERVAL_S,
             say: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True)) -> dict:
    """Play the plan on one arm, logging every write and read. Returns counts; raises SafetyStop/BridgeError."""
    mapping = mapping_from_profile(profile)
    names = [m["jointName"] for m in mapping]
    if names != list(plan["joint_names"]):
        raise ValueError(f"plan joints {plan['joint_names']} differ from the profile's {names}")
    ids = [m["servoId"] for m in mapping]
    cap = min(MAX_SPEED_RAD_S, float(profile.get("motion", {}).get("maxVelocityRadS", MAX_SPEED_RAD_S)))
    check_plan(plan, cap)
    lim = plan["limits"]
    t0 = clock()

    def now() -> float:
        return clock() - t0

    def to_targets(q: np.ndarray) -> list[dict]:
        return [{"id": i, "ticks": int(rad_to_ticks(v, m))} for i, v, m in zip(ids, q, mapping)]

    def read() -> np.ndarray:
        a = now()
        servos = client.read_state(ids)
        writer.read(a, now(), servos)
        got = {int(s["id"]): int(s["ticks"]) for s in servos}
        return np.array([float(ticks_to_rad(got[i], m)) for i, m in zip(ids, mapping)])

    def send(q: np.ndarray) -> None:
        q = np.clip(q, lim[:, 0], lim[:, 1])
        tg = to_targets(q)
        writer.cmd(now(), tg)
        client.write_targets(tg)

    counts = {"writes": 0, "reads": 0}
    try:
        present = read()
        off = np.abs(present - plan["q"][0])
        if np.any(off > START_TOL_RAD):
            raise ValueError(f"the arm is {np.round(off, 3).tolist()} rad from the plan's start (its park pose): "
                             "move it there by hand first (torque off)")
        send(present)  # goals = present pose before torque: nothing snaps
        client.set_torque(True)
        writer.event(now(), "torque_on", "")
        cur = present.copy()
        # Nothing moves until Connor, hands off the arm, presses Enter (the arm holds the present pose meanwhile).
        if wait_enter is not None:
            say("Torque is on and the arm holds where it is. Let go, step back, then press Enter to start the plan.")
            while not wait_enter(HEARTBEAT_S):
                send(cur)
                counts["writes"] += 1
            say("Plan running. Power switch or Ctrl-C stops it.")
        # Ramp to the plan's start, then play it, then ramp back to where the arm started.
        phases = [("ramp_in", None), ("plan", None), ("ramp_out", None)]
        for phase, _ in phases:
            if phase == "plan":
                k = 0
                start = now()
                open_segs = {}
                while k < len(plan["t"]):
                    tp = now() - start
                    while k < len(plan["t"]) and plan["t"][k] <= tp:
                        k += 1
                    tgt = plan["q"][max(k - 1, 0)]
                    for s in plan["segments"]:
                        key = (s["segment"], s["joint"])
                        if key not in open_segs and tp >= s["t_start"]:
                            writer.mark(now(), s["segment"], s["joint"], "start")
                            open_segs[key] = False
                        if open_segs.get(key) is False and tp >= s["t_end"]:
                            writer.mark(now(), s["segment"], s["joint"], "end")
                            open_segs[key] = True
                    cur = _step_toward(cur, tgt, cap * interval)
                    send(cur)
                    read()
                    counts["writes"] += 1
                    counts["reads"] += 1
                    sleep(max(0.0, interval - ((now() - start) - tp)))
                for s in plan["segments"]:
                    if open_segs.get((s["segment"], s["joint"])) is False:
                        writer.mark(now(), s["segment"], s["joint"], "end")
            else:
                goal = plan["q"][0] if phase == "ramp_in" else present
                while np.max(np.abs(goal - cur)) > 1e-9:
                    cur = _step_toward(cur, goal, RAMP_SPEED_RAD_S * interval)
                    send(cur)
                    read()
                    counts["writes"] += 1
                    counts["reads"] += 1
                    sleep(interval)
        # Hold (heartbeat) until Connor confirms the arm is supported, then release torque.
        if wait_enter is not None:
            while not wait_enter(HEARTBEAT_S):
                send(cur)
                counts["writes"] += 1
        client.set_torque(False)
        writer.event(now(), "torque_off", "")
    except SafetyStop as e:
        writer.event(now(), "safety_estop", str(e))
        raise
    except KeyboardInterrupt:
        client.estop()
        writer.event(now(), "estop", "Ctrl-C")
        raise
    except Exception as e:
        try:
            client.estop()
        finally:
            writer.event(now(), "estop", f"client error: {e}")
        raise
    return counts


def _stdin_enter(timeout: float) -> bool:
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if r:
        sys.stdin.readline()
        return True
    return False


def _token() -> str:
    tok = os.environ.get("BRIDGE_TOKEN")
    return tok if tok else getpass.getpass("Bridge pairing code (hidden): ")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("touches", "servo"):
        p = sub.add_parser(name)
        p.add_argument("--arm", choices=("left", "right"), required=True)
        p.add_argument("--profile", help="servo profile JSON (default: models/profiles/am-arm200-<arm>.profile.json after the wizard)")
        p.add_argument("--url", default="ws://127.0.0.1:8765")
        p.add_argument("--port", required=True, help="serial port of this arm's bus (or anything with a --mock bridge)")
        p.add_argument("--baud", type=int, default=1_000_000)
        p.add_argument("--protocol", default=None)
        p.add_argument("--out", required=True)
    pt = sub.choices["touches"]
    pt.add_argument("--sheet", choices=("grid", "board"), required=True)
    pt.add_argument("--labels", default=None, help="comma-separated (default: P1..P9 for grid, T1..T4,C1..C4 for board)")
    pt.add_argument("--tool", default="stock_fin_tip_edge", help="name of the touch point used (recorded in the log)")
    ps = sub.choices["servo"]
    ps.add_argument("--plan", required=True)
    ps.add_argument("--hardware-session", action="store_true",
                    help="required: confirms Connor started the hardware session and is at the power switch")
    ps.add_argument("--no-hold", action="store_true", help="release torque right after the plan (mock bridges only)")
    a = ap.parse_args(argv)
    prof_path = Path(a.profile) if a.profile else REPO_ROOT / "models" / "profiles" / f"am-arm200-{a.arm}.profile.json"
    profile = json.loads(prof_path.read_text())
    ids = [int(j["servoId"]) for j in profile["joints"]]
    if a.cmd == "servo" and not a.hardware_session:
        ap.error("servo moves the arm: pass --hardware-session (only in a session Connor has started)")
    client = BridgeClient(a.url, _token())
    try:
        client.connect_bus(a.port, a.baud, ids, a.protocol)
        if a.cmd == "touches":
            labels = a.labels.split(",") if a.labels else ([f"P{k}" for k in range(1, 10)] if a.sheet == "grid" else
                                                            ["T1", "T2", "T3", "T4", "C1", "C2", "C3", "C4"])
            n = run_touches(client, profile, labels, Path(a.out), arm=a.arm, sheet=a.sheet, tool=a.tool)
            print(json.dumps({"touches": n, "out": a.out}))
        else:
            plan = load_plan(a.plan)
            created = dt.datetime.now().isoformat(timespec="seconds")
            with ServoLogWriter(a.out, arm=a.arm, profile=profile, bridge=client.bridge, created=created,
                                plan=plan.get("config"), safety={"max_speed_rad_s": MAX_SPEED_RAD_S, "send_interval_s": SEND_INTERVAL_S,
                                                                 "ramp_speed_rad_s": RAMP_SPEED_RAD_S}) as w:
                wait = None if a.no_hold else (lambda tmo: _stdin_enter(tmo))
                if wait is not None:
                    print("Hold the arm at its park pose until torque comes on. After the plan the arm holds its "
                          "start pose: support it, then press Enter to release torque.")
                counts = run_plan(client, profile, plan, w, wait_enter=wait)
            print(json.dumps({**counts, "out": a.out}))
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
