"""The student policies behind the real loop's interface (`act(LoopObservation) -> Action`, decision 046), running a network
through PyTorch or through its ONNX export (onnxruntime, CPU), as Simulo's worker and the real loop would run it.

- `PickPlacePolicy` (policy 2): one forward pass per step, decoded by `nets.decode_pickplace`.
- `keypoints_fn` (policy 1's network) for `keypoint_planner.KeypointPolicy`: keypoints and visibility from the first
  observation (`nets.decode_keypoints`).

The input is the observation's grid and the steps taken (`actions.aux_features`); nothing else of the observation is
read (joint states and gripper feedback are carried for the real loop's logs and for later networks).
"""

from __future__ import annotations

import hashlib

import numpy as np

from real.loop.policy import LoopObservation
from training.expert.primitive import Action
from training.student import actions as A
from training.student import nets as N


def inputs(obs: LoopObservation) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(obs.grid, np.float32)[None], A.aux_features(int(obs.step))[None]


class OnnxRunner:
    """onnxruntime (CPU) on an exported network; `sha256` names the exact bytes (the evaluation harness pins it)."""

    def __init__(self, data: bytes):
        self.data = bytes(data)
        self.sha256 = hashlib.sha256(self.data).hexdigest()
        self.sess = N.onnx_session(self.data)

    def __call__(self, grid: np.ndarray, aux: np.ndarray) -> list[np.ndarray]:
        return self.sess.run(None, {"grid": grid, "aux": aux})


class TorchRunner:
    def __init__(self, model, device: str = "cpu"):
        import torch

        self.torch = torch
        self.dev = N.device(device)
        self.model = model.to(self.dev).eval()

    def __call__(self, grid: np.ndarray, aux: np.ndarray) -> list[np.ndarray]:
        with self.torch.no_grad():
            out = self.model(self.torch.as_tensor(grid, device=self.dev), self.torch.as_tensor(aux, device=self.dev))
        return [o.cpu().numpy() for o in out]


class PickPlacePolicy:
    name = "policy2-pickplace"

    def __init__(self, runner):
        self.runner = runner

    def reset(self) -> None:
        pass

    def act(self, obs: LoopObservation) -> Action:
        return N.decode_pickplace(self.runner(*inputs(obs)), 0, label=self.name)

    def step_infeasible(self, action: Action, report: dict) -> Action | None:
        return None  # decision 045's rule: no answer stops the episode on the report


def keypoints_fn(runner):
    """Policy 1's `keypoints_fn` from a KeypointNet runner."""

    def fn(obs: LoopObservation):
        return N.decode_keypoints(runner(*inputs(obs)), 0)

    return fn
