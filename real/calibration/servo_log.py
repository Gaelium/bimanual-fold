"""Servo-response log format (decision 035): what the bridge sent and read, one JSON object per line.

Spec 9 E3, "Servos": log commanded against measured trajectories. The log is
built only from the bridge's existing telemetry (robot-sim
packages/robot-sim-bridge, wire protocol v3, read-only here; no bridge change):

- a `write_targets` request carries `targets: [{id, ticks}]`;
- a `read_state` response carries `servos: [ServoReading]`, ServoReading =
  `{id, ticks, load?, temperature?, voltage?}` (load a signed fraction of full
  scale, temperature in deg C, voltage in V; protocol.ts).

Positions stay raw ticks, as on the wire. The header carries the servo
profile's joint mapping, so a reader converts with robot-sim's formula
(src/realrobot/jointMapping.ts): rad = (ticks - zeroOffsetTicks) / (sign * ticksPerRadian).
Times are the logging client's monotonic clock in seconds from the session
start; a read has its request time t0 and answer time t1 (the bridge reads the
bus in between), and a reader dates it at the midpoint.

Lines (`kind`):
- `header` (first line): format, arm, created (ISO date), bridge {version, protocolVersion, driver},
  profile {profileId, joints: [{jointName, servoId, sign, zeroOffsetTicks, ticksPerRadian, minTick, maxTick}]},
  plan (the excitation plan's config, or null), safety (the caps the client ran under), power, notes.
- `cmd`: {t, targets: [{id, ticks}]}: one write_targets request.
- `read`: {t0, t1, servos: [ServoReading]}: one read_state round trip.
- `mark`: {t, segment, joint, event: "start" | "end"}: plan segment boundaries.
- `event`: {t, event, reason}: e.g. a `safety_estop` push frame, a client stop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np

FORMAT = "bimanual-fold-servo-log/1"
MAPPING_KEYS = ("jointName", "servoId", "sign", "zeroOffsetTicks", "ticksPerRadian", "minTick", "maxTick")


def mapping_from_profile(profile: dict) -> list[dict]:
    """The per-joint mapping a log header carries (robot-sim ServoJointMapping fields)."""
    out = []
    for j in profile["joints"]:
        missing = [k for k in MAPPING_KEYS if k not in j]
        if missing:
            raise ValueError(f"profile joint {j.get('jointName')} misses {missing}")
        out.append({k: j[k] for k in MAPPING_KEYS})
    return out


def ticks_to_rad(ticks, m: dict):
    return (np.asarray(ticks, float) - m["zeroOffsetTicks"]) / (m["sign"] * m["ticksPerRadian"])


def rad_to_ticks(rad, m: dict):
    """robot-sim radiansToTicks: zero + sign * rad * ticksPerRadian, rounded, clamped to [minTick, maxTick]."""
    raw = m["zeroOffsetTicks"] + m["sign"] * np.asarray(rad, float) * m["ticksPerRadian"]
    return np.clip(np.round(raw), m["minTick"], m["maxTick"]).astype(int)


class ServoLogWriter:
    """Writes one log; every line is flushed as it is written, so a crash keeps everything up to it."""

    def __init__(self, path: Path | str, *, arm: str, profile: dict, bridge: dict | None, created: str,
                 plan: dict | None = None, safety: dict | None = None, power: str | None = None, notes: str = "") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] = self.path.open("x")
        self.mapping = mapping_from_profile(profile)
        self._line({"format": FORMAT, "kind": "header", "arm": arm, "created": created, "bridge": bridge or {},
                    "profile": {"profileId": profile.get("profileId"), "joints": self.mapping},
                    "plan": plan, "safety": safety or {}, "power": power, "notes": notes})

    def _line(self, obj: dict) -> None:
        self._fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._fh.flush()

    def cmd(self, t: float, targets: list[dict]) -> None:
        self._line({"kind": "cmd", "t": round(float(t), 6), "targets": [{"id": int(x["id"]), "ticks": int(x["ticks"])} for x in targets]})

    def read(self, t0: float, t1: float, servos: list[dict]) -> None:
        keep = ("id", "ticks", "load", "temperature", "voltage")
        self._line({"kind": "read", "t0": round(float(t0), 6), "t1": round(float(t1), 6),
                    "servos": [{k: s[k] for k in keep if k in s} for s in servos]})

    def mark(self, t: float, segment: str, joint: str | None, event: str) -> None:
        if event not in ("start", "end"):
            raise ValueError(event)
        self._line({"kind": "mark", "t": round(float(t), 6), "segment": segment, "joint": joint, "event": event})

    def event(self, t: float, event: str, reason: str = "") -> None:
        self._line({"kind": "event", "t": round(float(t), 6), "event": event, "reason": reason})

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "ServoLogWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class ServoLog:
    """A loaded log, in radians, in the profile's joint order."""

    header: dict
    joint_names: list[str]
    cmd_t: np.ndarray  # (M,)
    cmd_rad: np.ndarray  # (M, J): each command line's targets, earlier values held for ids a line leaves out
    read_t: np.ndarray  # (R,) midpoints of the read round trips
    meas_rad: np.ndarray  # (R, J), nan where a servo was missing from a read
    load: np.ndarray  # (R, J), nan where not reported
    segments: list[dict] = field(default_factory=list)  # {segment, joint, t_start, t_end}
    events: list[dict] = field(default_factory=list)

    def command_at(self, t: np.ndarray) -> np.ndarray:
        """Zero-order hold of the commands at times t (the last command sent at or before t); nan before the first."""
        t = np.asarray(t, float)
        i = np.searchsorted(self.cmd_t, t, side="right") - 1
        out = np.full((len(t), self.cmd_rad.shape[1]), np.nan)
        ok = i >= 0
        out[ok] = self.cmd_rad[i[ok]]
        return out


def load(path: Path | str) -> ServoLog:
    lines = Path(path).read_text().splitlines()
    if not lines:
        raise ValueError("empty log")
    header = json.loads(lines[0])
    if header.get("format") != FORMAT or header.get("kind") != "header":
        raise ValueError(f"not a {FORMAT} log: {lines[0][:80]!r}")
    mapping = header["profile"]["joints"]
    names = [m["jointName"] for m in mapping]
    col = {m["servoId"]: k for k, m in enumerate(mapping)}
    n = len(mapping)
    cmd_t, cmd, read_t, meas, load_ = [], [], [], [], []
    last = np.full(n, np.nan)
    opened: dict[tuple, float] = {}
    segments, events = [], []
    t_prev = -np.inf
    for ln, text in enumerate(lines[1:], start=2):
        obj = json.loads(text)
        kind = obj.get("kind")
        t = obj.get("t", obj.get("t0"))
        if t is None or t < t_prev - 1e-9:
            raise ValueError(f"line {ln}: time missing or going backwards")
        t_prev = t
        if kind == "cmd":
            row = last.copy()
            for x in obj["targets"]:
                k = col[int(x["id"])]
                row[k] = ticks_to_rad(x["ticks"], mapping[k])
            last = row
            cmd_t.append(t)
            cmd.append(row)
        elif kind == "read":
            if obj["t1"] < obj["t0"]:
                raise ValueError(f"line {ln}: read answered before it was sent")
            row = np.full(n, np.nan)
            lrow = np.full(n, np.nan)
            for s in obj["servos"]:
                k = col.get(int(s["id"]))
                if k is None:
                    continue
                row[k] = ticks_to_rad(s["ticks"], mapping[k])
                if s.get("load") is not None:
                    lrow[k] = float(s["load"])
            read_t.append(0.5 * (obj["t0"] + obj["t1"]))
            meas.append(row)
            load_.append(lrow)
        elif kind == "mark":
            key = (obj["segment"], obj["joint"])
            if obj["event"] == "start":
                opened[key] = t
            else:
                segments.append({"segment": obj["segment"], "joint": obj["joint"], "t_start": opened.pop(key), "t_end": t})
        elif kind == "event":
            events.append(obj)
        else:
            raise ValueError(f"line {ln}: unknown kind {kind!r}")
    return ServoLog(header, names, np.array(cmd_t), np.array(cmd).reshape(-1, n), np.array(read_t),
                    np.array(meas).reshape(-1, n), np.array(load_).reshape(-1, n), segments, events)


def write_log(path: Path | str, log: ServoLog, profile: dict, *, arm: str, created: str, read_latency: float = 0.004,
              notes: str = "") -> Path:
    """Write a ServoLog (radians) in the wire format, as capture.py would have logged it (ticks, t0/t1 reads).

    For synthetic logs: each read is split into a round trip of read_latency around its midpoint; commands and
    reads are interleaved in time order. Returns the path.
    """
    w = ServoLogWriter(path, arm=arm, profile=profile, bridge={"version": "synthetic"}, created=created,
                       plan=log.header.get("plan"), notes=notes)
    m = w.mapping
    if [x["jointName"] for x in m] != list(log.joint_names):
        raise ValueError("log joints differ from the profile's")
    ids = [x["servoId"] for x in m]
    starts = sorted((s["t_start"], s["joint"], s["segment"], "start") for s in log.segments)
    ends = sorted((s["t_end"], s["joint"], s["segment"], "end") for s in log.segments)
    items = [(t, 0, ("cmd", k)) for k, t in enumerate(log.cmd_t)]
    items += [(t - read_latency / 2, 1, ("read", k)) for k, t in enumerate(log.read_t)]
    items += [(t, 2, ("mark", (j, s, e))) for t, j, s, e in starts + ends]
    with w:
        for t, _, (kind, k) in sorted(items, key=lambda x: (x[0], x[1])):
            if kind == "cmd":
                ticks = [int(rad_to_ticks(v, mm)) for v, mm in zip(log.cmd_rad[k], m)]
                w.cmd(t, [{"id": i, "ticks": tk} for i, tk in zip(ids, ticks)])
            elif kind == "read":
                w.read(t, t + read_latency, [{"id": i, "ticks": int(rad_to_ticks(v, mm))} for i, v, mm in zip(ids, log.meas_rad[k], m)
                                             if not np.isnan(v)])
            else:
                j, s, e = k
                w.mark(t, s, j, e)
    return Path(path)
