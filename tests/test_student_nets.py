"""Both student networks (training/student/nets.py, train.py): shapes, losses and masks, decoders, a software test that
each can overfit a handful of synthetic grids on MPS (a test, never a result: no student is trained in this item), and
ONNX export with parity between PyTorch and onnxruntime on the same input."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from real.depth.grid import DEFAULT_GRID
from training.expert.primitive import Action, ArmAction, done
from training.student import actions as A
from training.student import nets as N
from training.student import train as T

NY, NX = DEFAULT_GRID.shape


def synthetic(n: int = 6, seed: int = 0):
    """n grids with one rectangular 'shirt' each, and an expert-like label: the left arm picks the rectangle's lower-left
    corner (inset 1.5 cm) and carries it 12 cm toward +x; the last sample is done."""
    rng = np.random.default_rng(seed)
    X, Y = DEFAULT_GRID.centres()
    grids, aux, labels = [], [], []
    for i in range(n):
        cx, cy = rng.uniform(-0.15, 0.15), rng.uniform(-0.12, 0.12)
        w, h = rng.uniform(0.15, 0.25), rng.uniform(0.2, 0.3)
        m = (np.abs(X - cx) < w / 2) & (np.abs(Y - cy) < h / 2)
        g = np.zeros((2, NY, NX), np.float32)
        g[0] = m
        g[1] = m * (0.002 + 0.004 * rng.random((NY, NX)))
        grids.append(g)
        aux.append(A.aux_features(i))
        if i == n - 1:
            labels.append(done())
            continue
        pick = (cx - w / 2 + 0.015, cy - h / 2 + 0.015)
        yaw = math.atan2(cy - pick[1], cx - pick[0])
        labels.append(Action({"left": ArmAction(True, pick, yaw, "pinch", (pick[0] + 0.12, pick[1]), 0.05),
                              "right": ArmAction()}, label="synthetic"))
    arr = {"grid": np.stack(grids), "aux": np.stack(aux)}
    enc = [A.encode(a) for a in labels]
    for k in ("done", "act", "pick_xy", "place_xy", "yaw", "mode", "lift"):
        arr[f"label_{k}"] = np.stack([np.asarray(getattr(e, k)) for e in enc])
    return arr, labels


def keypoint_synthetic(n: int = 4, seed: int = 1):
    """n rectangles with ten keypoints each, a function of the shape (corners, edge midpoints, two inner points), and a
    visibility that is a function of the keypoint and the rectangle's width."""
    rng = np.random.default_rng(seed)
    X, Y = DEFAULT_GRID.centres()
    K = len(N.KEYPOINTS)
    grids, aux, xy, vis = [], [], np.zeros((n, K, 2)), np.zeros((n, K), np.float32)
    for i in range(n):
        cx, cy = rng.uniform(-0.15, 0.15), rng.uniform(-0.12, 0.12)
        w, h = rng.uniform(0.15, 0.25), rng.uniform(0.2, 0.3)
        m = (np.abs(X - cx) < w / 2) & (np.abs(Y - cy) < h / 2)
        g = np.zeros((2, NY, NX), np.float32)
        g[0] = m
        g[1] = m * 0.003
        grids.append(g)
        aux.append(A.aux_features(0))
        dx, dy = w / 2 - 0.01, h / 2 - 0.01
        pts = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy), (0, -dy), (dx, 0), (0, dy), (-dx, 0), (-dx / 2, 0), (dx / 2, 0)]
        xy[i] = [(cx + a, cy + b) for a, b in pts]
        vis[i] = [(k % 2 == 0) if w > 0.2 else (k % 3 == 0) for k in range(K)]
    return {"grid": np.stack(grids), "aux": np.stack(aux)}, xy, vis


def test_pickplace_net_shapes_and_decoder():
    m = N.PickPlaceNet(width=8)
    g, a = N.example_inputs(2)
    out = m(g, a)
    assert [tuple(o.shape) for o in out] == [(2, 2, NY, NX), (2, 2, NY, NX), (2, 2, A.YAW_BINS, NY, NX), (2, 2, NY, NX),
                                            (2, 2), (2, 1), (2, 2)]
    act = N.decode_pickplace([o.detach().numpy() for o in out], 1)
    act.validate()


def test_keypoint_net_shapes_and_decoder():
    m = N.KeypointNet(width=8)
    heat, vis = m(*N.example_inputs(3))
    assert tuple(heat.shape) == (3, len(N.KEYPOINTS), NY, NX) and tuple(vis.shape) == (3, len(N.KEYPOINTS))
    pts, pv = N.decode_keypoints([heat.detach().numpy(), vis.detach().numpy()], 2)
    assert set(pts) == set(N.KEYPOINTS) == set(pv) and all(0 <= p <= 1 for p in pv.values())
    assert len(N.KEYPOINTS) == 10


def test_the_loss_is_masked_to_acting_arms_and_steps_not_done():
    arr, _ = synthetic(3)
    tgt = N.pickplace_targets(arr)
    m = N.PickPlaceNet(width=8)
    out = m(torch.as_tensor(arr["grid"]), torch.as_tensor(arr["aux"]))
    _, parts = N.pickplace_loss(out, tgt)
    assert all(math.isfinite(v) for v in parts.values())
    # the right arm never acts, the last step is done: changing their pick targets changes nothing
    t2 = {k: v.clone() for k, v in tgt.items()}
    t2["pick_rc"][:, 1] = 5
    t2["pick_rc"][2, 0] = 7
    _, p2 = N.pickplace_loss(out, t2)
    assert p2["pick"] == parts["pick"]


def test_targets_report_points_outside_the_grid():
    rc, out = N.xy_to_rc_array(np.array([[0.0, 0.0], [0.6, 0.0], [0.0, -0.5]]))
    assert out.tolist() == [False, True, True] and rc[1, 1] == NX - 1 and rc[2, 0] == NY - 1


def ybin_dist(a: int, b: int) -> int:
    d = abs(int(a) - int(b)) % A.YAW_BINS
    return min(d, A.YAW_BINS - d)


def test_pickplace_net_overfits_a_handful_of_grids_on_mps():
    """A software test (recorded as a test, never a result): five labelled steps and a done one are fitted: the same
    arms and done, pick and place within 2 cells (1 cm), the yaw within one bin (5.6 deg), the lift within 1 cm."""
    arr, labels = synthetic(6)
    torch.manual_seed(0)
    m = N.PickPlaceNet(width=16)
    h = T.fit(m, arr["grid"], arr["aux"], N.pickplace_targets(arr), T.TrainConfig(steps=1000, batch_size=6, lr=3e-3,
                                                                                    sigma_cells=0.0, seed=0))
    assert h["device"] == ("mps" if torch.backends.mps.is_available() else "cpu")
    assert h["loss"][-1] < 0.3 * h["loss"][0], (h["loss"][0], h["loss"][-1], h["parts"])
    out = T.predict(m, arr["grid"], arr["aux"])
    for i, lab in enumerate(labels):
        got = N.decode_pickplace(out, i)
        assert got.done == lab.done, (i, got.to_dict())
        if lab.done:
            continue
        assert got.acting == ["left"], (i, got.to_dict())
        e, g = A.encode(lab), A.encode(got)
        assert np.abs(e.pick_rc[0] - g.pick_rc[0]).max() <= 2 and np.abs(e.place_rc[0] - g.place_rc[0]).max() <= 2, \
            (i, e.pick_rc[0], g.pick_rc[0], e.place_rc[0], g.place_rc[0])
        assert ybin_dist(g.yaw_bin[0], e.yaw_bin[0]) <= 1 and abs(g.lift[0] - 0.05) < 0.01, (i, g.yaw_bin, e.yaw_bin, g.lift)


def test_keypoint_net_overfits_a_handful_of_grids_on_mps():
    arr, xy, vis = keypoint_synthetic(4)
    torch.manual_seed(0)
    m = N.KeypointNet(width=16)
    h = T.fit(m, arr["grid"], arr["aux"], N.keypoint_targets(xy, vis), T.TrainConfig(steps=1000, batch_size=4, lr=3e-3,
                                                                                       sigma_cells=0.0, seed=0))
    assert h["loss"][-1] < 0.3 * h["loss"][0], (h["loss"][0], h["loss"][-1], h["parts"])
    out = T.predict(m, arr["grid"], arr["aux"])
    for i in range(len(xy)):
        pts, pv = N.decode_keypoints(out, i)
        for k, name in enumerate(N.KEYPOINTS):
            assert np.abs(pts[name] - xy[i, k]).max() <= 2 * DEFAULT_GRID.cell_m + 1e-9, (i, name, pts[name], xy[i, k])
            assert (pv[name] > 0.5) == bool(vis[i, k]), (i, name, pv[name], vis[i, k])


@pytest.mark.parametrize("cls", [N.PickPlaceNet, N.KeypointNet])
def test_onnx_export_matches_pytorch(cls):
    torch.manual_seed(3)
    m = cls(width=8)
    data = N.export_onnx(m)
    for seed, batch in ((0, 1), (1, 3)):
        g, a = N.example_inputs(batch, seed)
        diff = N.onnx_parity(m, data, g, a)
        assert set(diff) == set(N.output_names(m))
        assert max(diff.values()) < 1e-4, diff


def _clear(x: np.ndarray, gap: float = 1e-3) -> bool:
    """True when the top two values of x differ by more than gap (an argmax that float noise cannot flip)."""
    f = np.sort(np.asarray(x, np.float64).reshape(-1))
    return f.size < 2 or f[-1] - f[-2] > gap


def test_onnx_matches_pytorch_after_training():
    arr, labels = synthetic(4, seed=5)
    torch.manual_seed(1)
    m = N.PickPlaceNet(width=8)
    T.fit(m, arr["grid"], arr["aux"], N.pickplace_targets(arr), T.TrainConfig(steps=40, batch_size=4, seed=1))
    data = N.export_onnx(m)
    ref = T.predict(m, arr["grid"], arr["aux"])
    got = N.onnx_session(data).run(None, {"grid": arr["grid"], "aux": arr["aux"]})
    for name, x, y in zip(N.PP_OUTPUTS, ref, got):
        assert np.max(np.abs(x - y)) <= 1e-4 * max(1.0, float(np.max(np.abs(x)))), (name, float(np.max(np.abs(x - y))))
    compared = 0
    for i in range(len(labels)):
        heads = [ref[0][i, a] for a in range(2)] + [ref[1][i, a] for a in range(2)]
        rc = [np.unravel_index(int(np.argmax(ref[0][i, a])), ref[0][i, a].shape) for a in range(2)]
        logits = np.concatenate([[ref[3][i, a][rc[a]] for a in range(2)], ref[4][i].ravel(), ref[5][i].ravel()])
        # the scoop logit at each pick, the act and done logits: a sign that float noise cannot flip
        heads += [ref[2][i, a][:, rc[a][0], rc[a][1]] for a in range(2)]  # the yaw bins at each pick
        if all(_clear(hd) for hd in heads) and np.min(np.abs(logits)) > 1e-3:
            a, b = N.decode_pickplace(ref, i).to_dict(), N.decode_pickplace(got, i).to_dict()
            for arm in ("left", "right"):  # the lift is continuous: equal within the outputs' tolerance, the rest exact
                la, lb = a["arms"][arm].pop("lift", None), b["arms"][arm].pop("lift", None)
                assert (la is None) == (lb is None) and (la is None or abs(la - lb) <= 1e-4), (i, arm, la, lb)
            assert a == b, (i, a, b)
            compared += 1
    assert compared >= 1  # the decode was compared on at least one item


def test_keypoint_onnx_matches_pytorch_after_training():
    """Decision 050 section 9: every output agrees untrained and after training, for both networks (review round 2 adds
    KeypointNet after training): the heatmaps and visibility logits within 1e-4 of their scale, and the decoded
    keypoints (each heatmap's best cell, away from ties) and visibility (the logit's sign, away from 0) the same."""
    arr, xy, vis = keypoint_synthetic(4, seed=2)
    torch.manual_seed(2)
    m = N.KeypointNet(width=8)
    T.fit(m, arr["grid"], arr["aux"], N.keypoint_targets(xy, vis), T.TrainConfig(steps=40, batch_size=4, seed=2))
    data = N.export_onnx(m)
    ref = T.predict(m, arr["grid"], arr["aux"])
    got = N.onnx_session(data).run(None, {"grid": arr["grid"], "aux": arr["aux"]})
    for name, x, y in zip(N.KP_OUTPUTS, ref, got):
        assert np.max(np.abs(x - y)) <= 1e-4 * max(1.0, float(np.max(np.abs(x)))), (name, float(np.max(np.abs(x - y))))
    compared = 0
    for i in range(len(xy)):
        pa, va = N.decode_keypoints(ref, i)
        pb, vb = N.decode_keypoints(got, i)
        for k, name in enumerate(N.KEYPOINTS):
            if _clear(ref[0][i, k]):
                np.testing.assert_array_equal(pa[name], pb[name])
                compared += 1
            if abs(float(ref[1][i, k])) > 1e-3:
                assert (va[name] > 0.5) == (vb[name] > 0.5), (i, name)
    assert compared >= 1
