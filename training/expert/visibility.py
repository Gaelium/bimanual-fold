"""The hidden-pick rate (Connor's answer 3, 7 Dec 2026; decision 047's reading; decision 051): is the point the expert
grasps visible from the rig's left camera at the state it plans from?

Decision 047's reading of answer 3: a pick is *hidden* when cloth lies between decision 008's left camera optical centre
(models/rig/camera.json, `pose.left_optical_centre_m`, in placement.json's zone frame, which is the simulator's world
frame) and the grasped point, at the planning state (the cloth as the planner read it for the step that ran). Reported
per step and per episode; not gated, and the expert's choices are never filtered by it.

Decision 051's measurement:

- **The grasped point** is the vertex the planner chose for that arm (the action's `note["grasps"][arm]["vertex"]`):
  privileged, the expert's own choice. A step whose action names no vertex for an acting arm is not measured.
- **Cloth between** is any triangle of the garment mesh, other than the triangles that contain the vertex, that the
  segment from the vertex to the optical centre crosses farther than COVER_MIN_M from the vertex (Moller-Trumbore on
  every triangle; the mesh is about 2,000 vertices, so every array is sized by the mesh). COVER_MIN_M is a choice
  made here: the training cloth's layers rest about 2 mm apart (vertex sphere radius 1.5 mm plus flex radius 0.5 mm,
  training/cloth/scene.py), so 1 mm keeps the vertex's own surface out and counts a layer resting on it.
- Reported with the number of crossings (`layers`, an upper bound on the layers: two triangles sharing an edge the
  segment passes through count twice) and the farthest crossing's distance along the segment (`cover_m`).

Nothing here is a camera image: no occlusion by the arms (both are at park when the planner reads the cloth), no
field of view (decision 008's camera covers the zone with both arms parked), no depth noise.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

CAMERA_JSON = Path(__file__).resolve().parents[2] / "models" / "rig" / "camera.json"
COVER_MIN_M = 0.001  # decision 051 (module docstring): a choice, not a prior
EPS = 1e-12


@lru_cache(maxsize=1)
def left_optical_centre() -> tuple[float, float, float]:
    """Decision 008's left optical centre in the zone frame (m)."""
    d = json.loads(CAMERA_JSON.read_text())
    c = d["pose"]["left_optical_centre_m"]
    return (float(c[0]), float(c[1]), float(c[2]))


def crossings(x: np.ndarray, tris: np.ndarray, v: int, eye, min_m: float = COVER_MIN_M) -> np.ndarray:
    """Distances (m) from vertex v, along the segment to `eye`, at which the segment crosses a triangle that does not
    contain v, farther than min_m from v (sorted)."""
    x = np.asarray(x, float)
    tris = np.asarray(tris, int)
    p = x[int(v)]
    d = np.asarray(eye, float) - p
    length = float(np.linalg.norm(d))
    if not (math.isfinite(length) and length > 0):
        return np.zeros(0)
    keep = ~np.any(tris == int(v), axis=1)
    t = tris[keep]
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    e1, e2 = b - a, c - a
    h = np.cross(np.broadcast_to(d, e2.shape), e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > EPS
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = p - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    w = inv * (q @ d)
    tt = inv * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (tt * length > min_m) & (tt <= 1.0)
    return np.sort(tt[hit] * length)


def hidden_pick(x: np.ndarray, tris: np.ndarray, v: int, eye=None, min_m: float = COVER_MIN_M) -> dict:
    """One grasped vertex at one state: hidden or not, the crossings and the farthest one."""
    eye = left_optical_centre() if eye is None else eye
    cr = crossings(x, tris, v, eye, min_m)
    return {"vertex": int(v), "hidden": bool(len(cr) > 0), "layers": int(len(cr)),
            "cover_m": round(float(cr[-1]), 5) if len(cr) else 0.0}


def step_hidden(x: np.ndarray, tris: np.ndarray, action) -> dict:
    """Per acting arm of an action, its grasped vertex's reading at the planning state x (arms without a vertex in the
    action's note are listed as not measured)."""
    grasps = ((action.note or {}).get("grasps") or {}) if action is not None else {}
    out: dict = {"arms": {}, "not_measured": []}
    for arm in action.acting if action is not None else []:
        g = grasps.get(arm)
        if not g or g.get("vertex") is None:
            out["not_measured"].append(arm)
            continue
        out["arms"][arm] = hidden_pick(x, tris, int(g["vertex"]))
    out["picks"] = len(out["arms"])
    out["hidden"] = sum(int(r["hidden"]) for r in out["arms"].values())
    return out


def episode_hidden(steps: list[dict]) -> dict:
    """An episode's rate: hidden picks over measured picks, and the steps with any hidden pick."""
    picks = sum(s.get("picks", 0) for s in steps)
    hid = sum(s.get("hidden", 0) for s in steps)
    return {"picks": picks, "hidden": hid, "rate": (hid / picks) if picks else None,
            "steps": len(steps), "steps_with_hidden": sum(int(s.get("hidden", 0) > 0) for s in steps)}
