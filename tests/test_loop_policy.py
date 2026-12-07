"""The real loop's plumbing stand-in policy (real/loop/policy.py; decision 046): it reads only the observation grid and
outputs spec 8 steps; the student is a drop-in replacement (the same `act` / `step_infeasible` interface)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from real.depth.grid import GridSpec
from real.loop import policy as P
from training.expert.primitive import ARMS, MAX_STEPS


def grid_from_rects(rects, spec=GridSpec()):
    """A (2, ny, nx) grid whose mask is the union of table-frame rectangles (x0, x1, y0, y1)."""
    ny, nx = spec.shape
    xs = spec.x_min + (np.arange(nx) + 0.5) * spec.cell_m
    ys = spec.y_max - (np.arange(ny) + 0.5) * spec.cell_m
    X, Y = np.meshgrid(xs, ys)
    m = np.zeros((ny, nx), np.float32)
    for x0, x1, y0, y1 in rects:
        m[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = 1.0
    g = np.zeros((2, ny, nx), np.float32)
    g[0] = m
    g[1] = 0.002 * m
    return g


# a T-shirt-like mask: body 0.30 wide x 0.40 long (hem at y = -0.22), sleeves out to x = +-0.25 near the top
SHIRT = [(-0.15, 0.15, -0.22, 0.18), (-0.25, 0.25, 0.08, 0.18)]


def obs(step=0, grid=None, spec=GridSpec()):
    return P.LoopObservation(step=step, grid=grid if grid is not None else grid_from_rects(SHIRT, spec),
                             grid_spec=dataclasses.asdict(spec), frame={}, joints={}, gripper={})


def test_the_stand_in_takes_the_left_hem_corner_then_the_right_then_is_done():
    pol = P.StandInPolicy()
    a0 = pol.act(obs(0))
    a0.validate()
    assert a0.acting == ["left"] and not a0.arms["right"].act
    pick = np.array(a0.arms["left"].pick)
    assert -0.16 < pick[0] < -0.10 and -0.23 < pick[1] < -0.17  # inside the mask, near the bottom-left corner
    a1 = pol.act(obs(1))
    assert a1.acting == ["right"]
    assert 0.10 < a1.arms["right"].pick[0] < 0.16
    a2 = pol.act(obs(2))
    assert a2.done


def test_the_carry_is_the_exercise_recipe_toward_the_cloths_centre():
    a = P.StandInPolicy().act(obs(0)).arms["left"]
    pick, place = np.array(a.pick), np.array(a.place)
    d = place - pick
    assert math.isclose(float(np.linalg.norm(d)), P.CARRY_M, rel_tol=1e-9)
    assert math.isclose(math.atan2(d[1], d[0]), a.yaw, abs_tol=1e-9)
    # toward the mask's centroid (up and to the right of the bottom-left corner)
    assert d[0] > 0 and d[1] > 0
    assert math.isclose(a.lift, P.LIFT_RATIO * 0.5 * P.CARRY_M)
    assert a.mode == "pinch"


def test_the_pick_is_on_cloth_and_inset_from_the_edge():
    spec = GridSpec()
    g = grid_from_rects(SHIRT, spec)
    a = P.StandInPolicy().act(obs(0, g)).arms["left"]
    r, c, inside = spec.cell_index(np.array([a.pick[0]]), np.array([a.pick[1]]))
    assert inside[0] and g[0, r[0], c[0]] == 1.0


def test_no_cloth_seen_is_done_with_the_reason():
    spec = GridSpec()
    g = np.zeros((2, *spec.shape), np.float32)
    a = P.StandInPolicy().act(obs(0, g))
    assert a.done and "no cloth" in a.label


def test_the_stand_in_never_exceeds_the_step_limit_and_answers_infeasible_with_stop():
    pol = P.StandInPolicy(order=("left",) * 20)
    assert pol.act(obs(MAX_STEPS)).done
    assert pol.step_infeasible(pol.act(obs(0)), {"reason": "ik"}) is None


def test_the_grid_is_read_from_the_observations_own_spec():
    spec = GridSpec(cell_m=0.006, x_min=-0.42, x_max=0.42, y_min=-0.336, y_max=0.336)
    a = P.StandInPolicy().act(obs(0, grid_from_rects(SHIRT, spec), spec))
    assert -0.16 < a.arms["left"].pick[0] < -0.10


def test_the_observation_carries_only_what_the_real_loop_has():
    names = {f.name for f in dataclasses.fields(P.LoopObservation)}
    assert names == {"step", "grid", "grid_spec", "frame", "joints", "gripper"}


def test_a_policy_is_anything_with_act_and_the_loop_checks_it():
    class Student:
        name = "student"

        def act(self, o):
            return P.StandInPolicy().act(o)

    P.check_policy(Student())
    with pytest.raises(TypeError):
        P.check_policy(object())
    assert set(ARMS) == {"left", "right"}
