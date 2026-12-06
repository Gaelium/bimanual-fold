"""Spec 8's step primitive: one bimanual pick-and-place, or "done".

Spec 8, Action and executor: "One step is a bimanual pick-and-place primitive. For each arm: act or wait, pick
point, grasp yaw, grasp mode (scoop along the table or pinch from above), place point and lift height. A "done"
output ends the episode; the limit is 12 steps."

Frames and units: points are (x, y) on the table top in the world (zone) frame of training/cloth/scene.py, metres;
yaw is the heading of the gripper's closing axis in that frame, radians; lift is the carry's peak height above the
straight pick-place line, metres (the floating executor carries along a half-ellipse, decision 028's arc).

Grasp modes: "pinch" is decision 028's top-down pinch with the fingertips at the table (the attachment grasp catches
every layer under the jaw volume). "scoop" is in the schema because spec 8 names it; the floating-gripper executor of
this item does not model it and refuses it (decision 042), and the expert never emits it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

ARMS = ("left", "right")
MODES = ("pinch", "scoop")
MAX_STEPS = 12  # spec 1 and spec 8: "the limit is 12 steps"
MAX_LIFT_M = 0.5  # a carry's peak above the pick-place line; bounds the executor's path whatever a policy outputs


@dataclass(frozen=True)
class ArmAction:
    """One arm's part of a step. A waiting arm (act=False) carries no pick or place."""

    act: bool = False
    pick: tuple[float, float] | None = None
    yaw: float | None = None
    mode: str = "pinch"
    place: tuple[float, float] | None = None
    lift: float | None = None

    def validate(self) -> None:
        if not self.act:
            if any(v is not None for v in (self.pick, self.place, self.yaw, self.lift)):
                raise ValueError("a waiting arm carries no pick, place, yaw or lift")
            return
        if self.mode not in MODES:
            raise ValueError(f"grasp mode must be one of {MODES}, got {self.mode!r}")
        for name, p in (("pick", self.pick), ("place", self.place)):
            if p is None or len(p) != 2 or not all(math.isfinite(float(v)) for v in p):
                raise ValueError(f"{name} must be a finite (x, y), got {p!r}")
        if self.yaw is None or not math.isfinite(float(self.yaw)):
            raise ValueError(f"yaw must be finite, got {self.yaw!r}")
        if self.lift is None or not (math.isfinite(float(self.lift)) and 0.0 <= self.lift <= MAX_LIFT_M):
            raise ValueError(f"lift must be finite, 0 to {MAX_LIFT_M} m, got {self.lift!r}")

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("pick", "place"):
            if d[k] is not None:
                d[k] = [float(v) for v in d[k]]
        return d


@dataclass(frozen=True)
class Action:
    """A step for both arms, or done. `label` and `note` are the expert's own bookkeeping (which fold, why); a student
    does not predict them."""

    arms: dict[str, ArmAction] = field(default_factory=lambda: {a: ArmAction() for a in ARMS})
    done: bool = False
    label: str = ""
    note: dict = field(default_factory=dict)

    def validate(self) -> None:
        if set(self.arms) != set(ARMS):
            raise ValueError(f"an action names both arms {ARMS}, got {sorted(self.arms)}")
        for a in self.arms.values():
            a.validate()
        acting = [n for n, a in self.arms.items() if a.act]
        if self.done and acting:
            raise ValueError("a done action moves no arm")
        if not self.done and not acting:
            raise ValueError("a step moves at least one arm (else it is done)")

    @property
    def acting(self) -> list[str]:
        return [n for n in ARMS if self.arms[n].act]

    def to_dict(self) -> dict:
        return {"done": self.done, "label": self.label, "arms": {n: a.to_dict() for n, a in self.arms.items()},
                **({"note": self.note} if self.note else {})}


def done(label: str = "done", note: dict | None = None) -> Action:
    return Action(done=True, label=label, note=note or {})
