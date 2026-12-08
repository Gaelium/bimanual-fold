"""Behaviour cloning (imitation) of the expert's labels for both student networks, PyTorch on MPS (spec 8).

`fit(model, arrays, cfg)` trains a network on a dataset's arrays (`Dataset.training_arrays` or DAgger's
`dataset.aggregate`): minibatches drawn by a seeded generator, Adam, the network's loss from training/student/nets.py.
It returns the loss history; it holds every array on the device (datasets here are small; a lazy loader for Phase D's
sizes is the data-generation item's), and refuses more than `dataset.MAX_IN_MEMORY_FRAMES` grids before copying any.

No student is trained in this item (spec 8: the expert must first reach >= 90% Tier-1 success in full-arm sim): the
only calls are tests that a network can overfit a handful of samples (synthetic grids or at most 20 episodes), recorded
as tests, never as results.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from training.student import nets as N


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 200
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    sigma_cells: float = 1.0
    seed: int = 0
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


def _batch(tgt: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in tgt.items()}


def fit(model: torch.nn.Module, grid: np.ndarray, aux: np.ndarray, targets: dict[str, torch.Tensor],
        cfg: TrainConfig = TrainConfig(), log_every: int = 0) -> dict:
    """Train `model` (PickPlaceNet or KeypointNet) on (grid, aux) -> targets; returns {"loss": [...], "parts": last,
    "device": ..., "wall_s": ...}."""
    if len(grid) == 0:
        raise ValueError("no samples")
    from training.student import dataset as D

    D.check_in_memory(len(grid), "train.fit")
    dev = N.device(cfg.device)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = model.to(dev).train()
    g = torch.as_tensor(np.asarray(grid, np.float32), device=dev)
    a = torch.as_tensor(np.asarray(aux, np.float32), device=dev)
    tgt = {k: v.to(dev) for k, v in targets.items()}
    loss_fn = N.pickplace_loss if isinstance(model, N.PickPlaceNet) else N.keypoint_loss
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist, parts = [], {}
    t0 = time.perf_counter()
    n = len(g)
    for step in range(cfg.steps):
        idx = torch.randint(0, n, (min(cfg.batch_size, n),), generator=gen).to(dev)
        out = model(g[idx], a[idx])
        loss, parts = loss_fn(out, _batch(tgt, idx), cfg.sigma_cells)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {parts}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            print(f"step {step} loss {hist[-1]:.4f} {parts}", flush=True)
    if dev.type == "mps":
        torch.mps.synchronize()
    return {"loss": hist, "parts": parts, "device": str(dev), "wall_s": time.perf_counter() - t0,
            "samples": int(n), "config": cfg.to_dict()}


def predict(model: torch.nn.Module, grid: np.ndarray, aux: np.ndarray, device: str = "cpu") -> list[np.ndarray]:
    dev = N.device(device)
    m = model.to(dev).eval()
    with torch.no_grad():
        out = m(torch.as_tensor(np.asarray(grid, np.float32), device=dev),
                torch.as_tensor(np.asarray(aux, np.float32), device=dev))
    return [o.cpu().numpy() for o in out]


def step_time(model: torch.nn.Module, batch_size: int, steps: int = 20, device: str = "auto", warmup: int = 3) -> dict:
    """Median seconds per training step at `batch_size` on synthetic grids (for the data budget's training line)."""
    dev = N.device(device)
    grid, aux = N.example_inputs(batch_size, seed=1)
    if isinstance(model, N.PickPlaceNet):
        tgt = {"done": torch.zeros(batch_size), "act": torch.ones(batch_size, 2),
               "pick_rc": torch.full((batch_size, 2, 2), 60), "place_rc": torch.full((batch_size, 2, 2), 70),
               "yaw_bin": torch.zeros(batch_size, 2, dtype=torch.long), "scoop": torch.zeros(batch_size, 2),
               "lift": torch.full((batch_size, 2), 0.05)}
    else:
        tgt = {"rc": torch.full((batch_size, len(N.KEYPOINTS), 2), 60), "inside": torch.ones(batch_size, len(N.KEYPOINTS)),
               "visible": torch.ones(batch_size, len(N.KEYPOINTS))}
    model = model.to(dev).train()
    loss_fn = N.pickplace_loss if isinstance(model, N.PickPlaceNet) else N.keypoint_loss
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    g, a = grid.to(dev), aux.to(dev)
    t = {k: v.to(dev) for k, v in tgt.items()}
    times = []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        loss, _ = loss_fn(model(g, a), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if dev.type == "mps":
            torch.mps.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return {"device": str(dev), "batch_size": batch_size, "steps": steps, "median_s": float(np.median(times)),
            "max_s": float(np.max(times)), "parameters": N.count_parameters(model)}
