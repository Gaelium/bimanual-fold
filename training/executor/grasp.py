"""The attachment grasp on the arms' cloth jaws (spec 6; decision 028's mechanism, decision 031's jaw; decision 045).

`ArmAttachmentGrasp` is decision 028's `AttachmentGrasp` (training/cloth/grasp.py: connect equalities, the episode's
miss and slip draws, the independent set, release) with three changes for the full-arm scene:

- **Where.** The jaw frame is the arm's `<side>_Fixed_Jaw` body as the simulation has it at the close (not a commanded
  pose), and the slots' anchors are points of that body (training/executor/scene.py re-targets them).
- **What.** The vertices inside the cloth jaw's own volume (training/executor/jaw.py, measured on the CAD export) at the
  jaw's actual opening, instead of the stock jaw's prior box.
- **Gathering.** Over the close, held offsets move onto the lower finger's grip plane (jaw.gather) instead of onto the
  stock jaw's closed-gap midpoint; the independent set and the slot overflow still keep the vertices nearest the grasp
  point (motion.GRASP_POINT_F, the floating executor's TCP line) first.
"""

from __future__ import annotations

import numpy as np

from training.cloth.grasp import Attachment, AttachmentGrasp, GraspNoise, draw_grasp
from training.executor import jaw as J
from training.executor.motion import GRASP_POINT_F


class ArmAttachmentGrasp(AttachmentGrasp):
    def __init__(self, arm_scene, noise: GraspNoise = GraspNoise(), rng: np.random.Generator | None = None,
                 independent: bool = True, jaw: J.ClothJaw | None = None):
        super().__init__(arm_scene.cloth, noise, rng, independent=independent)
        if self.mode != "connect":
            raise ValueError("the full-arm grasp uses connect slots (SceneConfig.attach = 'connect')")
        self.arm_scene = arm_scene
        self.jaw = J.cloth_jaw() if jaw is None else jaw
        self._ref = np.array([GRASP_POINT_F[0], GRASP_POINT_F[1]])

    def gap(self, side: str) -> float:
        a = self.arm_scene.arms[side]
        return self.jaw.gap_of(float(self.arm_scene.data.qpos[a.qadr[6]]))

    def caught(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        o, r = self.arm_scene.jaw_pose(side)
        return J.caught(self.scene.positions(), o, r, self.jaw, self.gap(side))

    def _order(self, off: np.ndarray) -> np.ndarray:
        """Nearest the grasp point's approach line first (stable)."""
        return np.argsort(np.linalg.norm(off[:, :2] - self._ref, axis=1), kind="stable")

    def _independent(self, ids: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keep: list[int] = []
        held: set[int] = set()
        for i in self._order(off):
            v = int(ids[i])
            if self._nbr[v] & held:
                continue
            keep.append(int(i))
            held.add(v)
        k = np.array(sorted(keep), dtype=int)
        return ids[k], off[k]

    def close(self, name: str) -> Attachment:
        """As AttachmentGrasp.close (three uniforms per close, whatever the outcome), with the cloth jaw's volume."""
        self.release(name)
        draw = draw_grasp(self.rng, self.noise)
        ids, off = self.caught(name)
        n_caught = int(len(ids))
        if self.independent and len(ids):
            ids, off = self._independent(ids, off)
        att = Attachment(name)
        att.missed = draw.missed
        if not att.missed and len(ids):
            slots = self.scene.eq_slots[name]
            if len(ids) > len(slots):
                order = self._order(off)[: len(slots)]
                att.overflow = len(ids) - len(slots)
                ids, off = ids[order], off[order]
            m = self.scene.model
            for k, (v, o) in enumerate(zip(ids, off)):
                e = slots[k]
                m.eq_obj2id[e] = self.scene.vert_body[v]
                m.eq_data[e, 0:3] = o
                m.eq_data[e, 3:6] = 0.0
                self.scene.data.eq_active[e] = 1
                att.slots.append(e)
            att.vertices, att.offsets, att.offsets0 = ids, off.copy(), off.copy()
            att.slip_at = draw.slip_at
        self.held[name] = att
        self.log.append({"event": "close", "gripper": name, "time": float(self.scene.data.time), "caught": n_caught,
                         "held": int(len(att.vertices)), "missed": att.missed, "slip_at": att.slip_at,
                         "overflow": att.overflow, "gap_m": round(self.gap(name), 5)})
        return att

    def set_closure(self, name: str, frac: float) -> None:
        att = self.held.get(name)
        if att is None or not att.held:
            return
        att.offsets = J.gather(att.offsets0, self.jaw, frac)
        for e, o in zip(att.slots, att.offsets):
            self.scene.model.eq_data[e, 0:3] = o
