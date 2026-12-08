"""Spec 8's two student networks over the observation grid (PyTorch), their losses, decoders and ONNX export.

Spec 8, Policies (train both, compare in sim):
1. "Keypoint detector + planner: a network predicts keypoints and their visibility from the grid; the expert's planning
   code runs on the predicted keypoints." -> `KeypointNet` (here) and `training/student/keypoint_planner.py`.
2. "Direct pick-and-place: fully convolutional heatmaps over the grid (pick and place per arm, yaw bins), trained by
   imitation plus DAgger." -> `PickPlaceNet`.
"Train with PyTorch on MPS, export to ONNX, and run it in Simulo's worker."

Inputs (both networks): `grid` (B, 2, 136, 168) float32, decision 034's [cloth mask, height above the table in m], and
`aux` (B, 1) float32, the steps taken over spec 8's 12 (`actions.aux_features`). Inside the network the height is divided
by H_SCALE_M, two coordinate channels (x and y over the grid, -1 to 1) are added so that the fully convolutional heads
can tell left from right and the fold lines' places (the zone frame is fixed: the camera and the table do not move), and
the aux value is broadcast as a fifth channel.

The backbone is a small U-Net (three stride-2 stages, 136 x 168 -> 17 x 21, GroupNorm, ReLU, nearest-neighbour
upsampling with skips) whose full-resolution features feed per-cell heads and whose pooled bottleneck feeds per-episode
heads. Sizes are choices of this item, not tuned (no student is trained here: spec 8's expert gate comes first).

PickPlaceNet outputs, per arm (ARMS order): pick logits over cells (2, H, W); place logits (2, H, W); yaw-bin logits at
every cell (2, K, H, W), read at the pick; scoop logits (2, H, W), read at the pick; act logits (2); and done (1); lift
(2, m). Pick and place are independent spatial softmaxes (the place is not conditioned on the pick: a choice, recorded).

KeypointNet outputs: one heatmap of logits per keypoint (10, H, W) over `flat_shirt.FOLD_KEYPOINTS` (shoulders, sleeve
tips, armpits, hem corners, collar front and back) and a visibility logit per keypoint (10).

Losses: cross entropy over each spatial softmax against the label's cell (a Gaussian of `sigma_cells` around it when
sigma > 0), masked to the arms that act (pick, place, yaw, scoop, lift) or to the steps that are not done (act);
binary cross entropy for done, act, scoop and visibility; smooth L1 for the lift.

ONNX: the TorchScript-based exporter (`dynamo=False`, opset 17), because the default torch.export-based exporter of the
pinned torch 2.15.0 needs `onnxscript`, which is not a dependency; inputs `grid` and `aux` with a dynamic batch axis.
`onnx_parity` runs PyTorch and onnxruntime (CPU) on the same input and reports the largest difference per output.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from real.depth.grid import DEFAULT_GRID
from training.garment.flat_shirt import FOLD_KEYPOINTS
from training.student import actions as A

H_SCALE_M = 0.05
OPSET = 17
PP_OUTPUTS = ("pick", "place", "yaw", "scoop", "act", "done", "lift")
KP_OUTPUTS = ("heatmap", "visibility")
KEYPOINTS = tuple(FOLD_KEYPOINTS)


def _block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    g = min(8, cout)
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.GroupNorm(g, cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(g, cout), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    def __init__(self, width: int = 32, grid_shape: tuple[int, int] = DEFAULT_GRID.shape):
        super().__init__()
        h, w = grid_shape
        if h % 8 or w % 8:
            raise ValueError("the grid must divide by 8 (three stride-2 stages)")
        ys = torch.linspace(1.0, -1.0, h)  # row 0 is y_max (decision 034's layout)
        xs = torch.linspace(-1.0, 1.0, w)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack([X, Y])[None].float(), persistent=False)
        c = [width, 2 * width, 4 * width, 4 * width]
        self.e0 = _block(5, c[0])
        self.e1 = _block(c[0], c[1], 2)
        self.e2 = _block(c[1], c[2], 2)
        self.e3 = _block(c[2], c[3], 2)
        self.d2 = _block(c[3] + c[2], c[2])
        self.d1 = _block(c[2] + c[1], c[1])
        self.d0 = _block(c[1] + c[0], c[0])
        self.out_channels = c[0]
        self.pool_channels = c[3]

    def forward(self, grid: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = grid.shape
        x = torch.cat([grid[:, :1], grid[:, 1:2] / H_SCALE_M, self.coords.expand(b, -1, -1, -1),
                       aux[:, :1, None, None].expand(b, 1, h, w)], dim=1)
        f0 = self.e0(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        u2 = self.d2(torch.cat([F.interpolate(f3, scale_factor=2.0, mode="nearest"), f2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2.0, mode="nearest"), f1], 1))
        u0 = self.d0(torch.cat([F.interpolate(u1, scale_factor=2.0, mode="nearest"), f0], 1))
        return u0, f3.mean(dim=(2, 3))


class PickPlaceNet(nn.Module):
    """Policy 2 (module docstring)."""

    def __init__(self, width: int = 32, yaw_bins: int = A.YAW_BINS):
        super().__init__()
        self.K = yaw_bins
        self.backbone = Backbone(width)
        c = self.backbone.out_channels
        self.cells = nn.Conv2d(c, A.N_ARMS * (3 + yaw_bins), 1)
        self.glob = nn.Sequential(nn.Linear(self.backbone.pool_channels + A.AUX_DIM, 64), nn.ReLU(inplace=True),
                                  nn.Linear(64, 2 * A.N_ARMS + 1))

    def forward(self, grid: torch.Tensor, aux: torch.Tensor):
        f, g = self.backbone(grid, aux)
        b, _, h, w = f.shape
        o = self.cells(f)
        n = A.N_ARMS
        pick, place, scoop = o[:, 0:n], o[:, n:2 * n], o[:, 2 * n:3 * n]
        yaw = o[:, 3 * n:].reshape(b, n, self.K, h, w)
        z = self.glob(torch.cat([g, aux], 1))
        return pick, place, yaw, scoop, z[:, :n], z[:, n:n + 1], z[:, n + 1:]


class KeypointNet(nn.Module):
    """Policy 1's network (module docstring)."""

    def __init__(self, width: int = 32, n_keypoints: int = len(KEYPOINTS)):
        super().__init__()
        self.backbone = Backbone(width)
        self.heat = nn.Conv2d(self.backbone.out_channels, n_keypoints, 1)
        self.vis = nn.Sequential(nn.Linear(self.backbone.pool_channels + A.AUX_DIM, 64), nn.ReLU(inplace=True),
                                 nn.Linear(64, n_keypoints))

    def forward(self, grid: torch.Tensor, aux: torch.Tensor):
        f, g = self.backbone(grid, aux)
        return self.heat(f), self.vis(torch.cat([g, aux], 1))


# ---------------------------------------------------------------------------------------------------------------------
# Targets and losses
# ---------------------------------------------------------------------------------------------------------------------

def xy_to_rc_array(xy: np.ndarray, grid=DEFAULT_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized actions.xy_to_rc: (..., 2) table points -> (row, col) int64 arrays (nearest cell) and an outside mask."""
    xy = np.asarray(xy, float)
    ny, nx = grid.shape
    c = np.floor((xy[..., 0] - grid.x_min) / grid.cell_m).astype(np.int64)
    r = np.floor((grid.y_max - xy[..., 1]) / grid.cell_m).astype(np.int64)
    out = (r < 0) | (r >= ny) | (c < 0) | (c >= nx)
    return np.stack([np.clip(r, 0, ny - 1), np.clip(c, 0, nx - 1)], -1), out


def pickplace_targets(arr: dict[str, np.ndarray], yaw_bins: int = A.YAW_BINS) -> dict[str, torch.Tensor]:
    """Training targets from a dataset's label arrays (`Dataset.training_arrays`)."""
    pick_rc, _ = xy_to_rc_array(arr["label_pick_xy"])
    place_rc, _ = xy_to_rc_array(arr["label_place_xy"])
    yb = np.vectorize(lambda y: A.yaw_to_bin(y, yaw_bins))(arr["label_yaw"]).astype(np.int64)
    return {"done": torch.as_tensor(arr["label_done"], dtype=torch.float32),
            "act": torch.as_tensor(arr["label_act"], dtype=torch.float32),
            "pick_rc": torch.as_tensor(pick_rc), "place_rc": torch.as_tensor(place_rc), "yaw_bin": torch.as_tensor(yb),
            "scoop": torch.as_tensor(arr["label_mode"], dtype=torch.float32),
            "lift": torch.as_tensor(arr["label_lift"], dtype=torch.float32)}


def _spatial_ce(logits: torch.Tensor, rc: torch.Tensor, sigma: float) -> torch.Tensor:
    """Cross entropy of (B, C, H, W) logits over H*W against cells (B, C, 2); per (B, C)."""
    b, c, h, w = logits.shape
    lp = F.log_softmax(logits.reshape(b, c, h * w), dim=-1)
    if sigma <= 0:
        idx = (rc[..., 0] * w + rc[..., 1]).clamp(0, h * w - 1)
        return -lp.gather(-1, idx[..., None])[..., 0]
    ys = torch.arange(h, device=logits.device, dtype=logits.dtype)
    xs = torch.arange(w, device=logits.device, dtype=logits.dtype)
    dy = (ys[None, None, :] - rc[..., 0:1].to(logits.dtype)) ** 2
    dx = (xs[None, None, :] - rc[..., 1:2].to(logits.dtype)) ** 2
    t = torch.exp(-(dy[..., :, None] + dx[..., None, :]) / (2 * sigma * sigma)).reshape(b, c, h * w)
    t = t / t.sum(-1, keepdim=True)
    return -(t * lp).sum(-1)


def _at_cells(x: torch.Tensor, rc: torch.Tensor) -> torch.Tensor:
    """(B, C, ..., H, W) values at per-(B, C) cells (B, C, 2) -> (B, C, ...)."""
    b, c = x.shape[:2]
    h, w = x.shape[-2:]
    flat = x.reshape(b, c, -1, h * w)
    idx = (rc[..., 0] * w + rc[..., 1]).clamp(0, h * w - 1)
    return flat.gather(-1, idx[:, :, None, None].expand(b, c, flat.shape[2], 1))[..., 0].reshape(x.shape[:-2])


def pickplace_loss(out, tgt: dict[str, torch.Tensor], sigma_cells: float = 1.0) -> tuple[torch.Tensor, dict]:
    pick, place, yaw, scoop, act, done, lift = out
    notdone = 1.0 - tgt["done"]
    m = tgt["act"] * notdone[:, None]  # arms that act on a step that is not done
    nm = m.sum().clamp_min(1.0)
    parts = {
        "done": F.binary_cross_entropy_with_logits(done[:, 0], tgt["done"]),
        "act": (F.binary_cross_entropy_with_logits(act, tgt["act"], reduction="none") * notdone[:, None]).sum()
        / (2 * notdone.sum().clamp_min(1.0)),
        "pick": (_spatial_ce(pick, tgt["pick_rc"], sigma_cells) * m).sum() / nm,
        "place": (_spatial_ce(place, tgt["place_rc"], sigma_cells) * m).sum() / nm,
        "yaw": (F.cross_entropy(_at_cells(yaw, tgt["pick_rc"]).permute(0, 2, 1), tgt["yaw_bin"], reduction="none") * m).sum()
        / nm,
        "scoop": (F.binary_cross_entropy_with_logits(_at_cells(scoop[:, :, None], tgt["pick_rc"])[..., 0], tgt["scoop"],
                                                     reduction="none") * m).sum() / nm,
        "lift": (F.smooth_l1_loss(lift, tgt["lift"], reduction="none", beta=0.01) * m).sum() / nm,
    }
    total = sum(parts.values())
    return total, {k: float(v.detach()) for k, v in parts.items()}


def keypoint_targets(xy: np.ndarray, visible: np.ndarray) -> dict[str, torch.Tensor]:
    """(N, K, 2) table points and (N, K) visibility -> targets (a point outside the grid is masked out of the heatmap)."""
    rc, out = xy_to_rc_array(xy)
    return {"rc": torch.as_tensor(rc), "inside": torch.as_tensor(~out, dtype=torch.float32),
            "visible": torch.as_tensor(visible, dtype=torch.float32)}


def keypoint_loss(out, tgt: dict[str, torch.Tensor], sigma_cells: float = 1.0) -> tuple[torch.Tensor, dict]:
    heat, vis = out
    m = tgt["inside"]
    parts = {"heatmap": (_spatial_ce(heat, tgt["rc"], sigma_cells) * m).sum() / m.sum().clamp_min(1.0),
             "visibility": F.binary_cross_entropy_with_logits(vis, tgt["visible"])}
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Decoders (numpy, from either PyTorch's or onnxruntime's outputs)
# ---------------------------------------------------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def decode_pickplace(outputs: list[np.ndarray] | tuple, i: int = 0, label: str = "student"):
    """Spec 8's step from PickPlaceNet's outputs for batch item i (actions.decode)."""
    pick, place, yaw, scoop, act, done, lift = (np.asarray(o) for o in outputs)
    n, h, w = pick.shape[1:]
    pick_rc = np.array([divmod(int(np.argmax(pick[i, a])), w) for a in range(n)])
    place_rc = np.array([divmod(int(np.argmax(place[i, a])), w) for a in range(n)])
    yb = np.array([int(np.argmax(yaw[i, a, :, r, c])) for a, (r, c) in enumerate(pick_rc)])
    sp = np.array([_sigmoid(scoop[i, a, r, c]) for a, (r, c) in enumerate(pick_rc)])
    return A.decode(float(_sigmoid(done[i, 0])), _sigmoid(act[i]), pick_rc, place_rc, yb, sp, lift[i],
                    bins=yaw.shape[2], label=label)


def decode_keypoints(outputs, i: int = 0, grid=DEFAULT_GRID) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """{keypoint: (x, y) of its heatmap's best cell} and {keypoint: visibility probability} for batch item i."""
    heat, vis = (np.asarray(o) for o in outputs)
    w = heat.shape[-1]
    pts, pv = {}, {}
    for k, name in enumerate(KEYPOINTS):
        r, c = divmod(int(np.argmax(heat[i, k])), w)
        pts[name] = np.array(A.rc_to_xy(r, c, grid))
        pv[name] = float(_sigmoid(vis[i, k]))
    return pts, pv


# ---------------------------------------------------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------------------------------------------------

def example_inputs(batch: int = 1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ny, nx = DEFAULT_GRID.shape
    grid = torch.zeros(batch, 2, ny, nx)
    grid[:, 0] = (torch.rand(batch, ny, nx, generator=g) > 0.6).float()
    grid[:, 1] = grid[:, 0] * torch.rand(batch, ny, nx, generator=g) * 0.03
    aux = torch.rand(batch, A.AUX_DIM, generator=g)
    return grid, aux


def output_names(model: nn.Module) -> tuple[str, ...]:
    return PP_OUTPUTS if isinstance(model, PickPlaceNet) else KP_OUTPUTS


def export_onnx(model: nn.Module, path: Path | None = None) -> bytes:
    """The model (on CPU, eval mode) as ONNX bytes; written to `path` too when given."""
    import warnings

    m = model.to("cpu").eval()
    grid, aux = example_inputs(1)
    names = output_names(m)
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)  # GroupNorm's batch-size check, constant when traced
        torch.onnx.export(m, (grid, aux), buf, dynamo=False, opset_version=OPSET, input_names=["grid", "aux"],
                          output_names=list(names),
                          dynamic_axes={"grid": {0: "batch"}, "aux": {0: "batch"}, **{n: {0: "batch"} for n in names}})
    data = buf.getvalue()
    if path is not None:
        Path(path).write_bytes(data)
    return data


def onnx_session(data: bytes):
    import onnxruntime as ort

    return ort.InferenceSession(data, providers=["CPUExecutionProvider"])


def onnx_parity(model: nn.Module, data: bytes, grid: torch.Tensor, aux: torch.Tensor) -> dict[str, float]:
    """Largest |PyTorch - onnxruntime| per output on one input (both on CPU)."""
    m = model.to("cpu").eval()
    with torch.no_grad():
        ref = [t.numpy() for t in m(grid, aux)]
    got = onnx_session(data).run(None, {"grid": grid.numpy(), "aux": aux.numpy()})
    return {n: float(np.max(np.abs(a - b))) if a.size else 0.0 for n, a, b in zip(output_names(m), ref, got)}


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def device(prefer: str = "auto") -> torch.device:
    """MPS when available (spec 8: "Train with PyTorch on MPS"), else CPU; or the named device."""
    if prefer == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(prefer)


def finite(x: float) -> bool:
    return math.isfinite(float(x))
