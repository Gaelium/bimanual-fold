"""The scripted fold's gripper motion is shared by every cloth backend (decision 029).

`scripted_fold.plan_fold_motion` and `path_point` are the flex episode's own planning and path arithmetic, so the
XPBD backend samples exactly the motion flex runs. The characterization test pins flex's gripper commands (every
mocap pose the episode sets, the jaw angles and the grasp calls of the three fold steps, physics stubbed out) to the
digest they had before the planning was factored out: the refactor moved no flex number.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth.scene import SceneConfig, build_scene

# sha256 of the trace below, computed at bimanual-fold 7b222e0 (before the planning was factored out)
FLEX_TRACE_SHA256 = "9b443954c0bd203c01e37b124fc1cb9cacc64cce33b8c01de07303bc03a82144"


def _rest_in_shirt_frame(mesh):
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    return pose, np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])


def flex_command_trace(seed: int = 1003) -> list[tuple]:
    """Every gripper command flex's Episode issues over the three fold steps, with the physics stubbed out."""
    mesh = sf.seeded_garment(seed)
    scene = build_scene(mesh, SceneConfig())
    pose, rest_shirt = _rest_in_shirt_frame(mesh)
    ep = sf.Episode(scene, sf.FoldScript())
    trace: list[tuple] = []
    ep.step_physics = lambda n, phase: trace.append(("physics", n, phase)) or True  # type: ignore[method-assign]
    set_gripper = scene.set_gripper

    def rec_set(name, p, r, a):
        trace.append(("set", name, tuple(np.asarray(p, float).tolist()), tuple(np.asarray(r, float).ravel().tolist()), float(a)))
        set_gripper(name, p, r, a)

    scene.set_gripper = rec_set  # type: ignore[method-assign]
    close = ep.grasp.close
    ep.grasp.close = lambda g: trace.append(("close", g)) or close(g)  # type: ignore[method-assign]
    for name, picks, places in sf.plan_steps(mesh, rest_shirt, ep.script):
        out = ep.fold_step(name, picks, {g: sf._to_world(pose, xy) for g, xy in places.items()})
        trace.append(("step", name, float(out["carry_s"])))
    return trace


def _digest(trace: list[tuple]) -> str:
    return hashlib.sha256(repr(trace).encode()).hexdigest()


def test_flex_gripper_commands_are_unchanged():
    assert _digest(flex_command_trace()) == FLEX_TRACE_SHA256
