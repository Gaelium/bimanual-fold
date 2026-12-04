"""The scripted three-step fold on robot-sim's XPBD cloth, through the episode server (decision 030).

The XPBD backend of the episode interface. Everything that defines an episode
is shared with the MuJoCo flex backend (`training/cloth/scripted_fold.py`):
- the seed's garment, Tier-1 start and episode stream (`seeded_garment`, `episode_rng`, `sample_noise`);
- the fold plan (`plan_steps`) and each fold step's gripper motion (`plan_fold_motion`, `path_point`, minimum-jerk
  timing), read from the cloth's positions at the step's start, as flex reads them;
- the grasp-noise model (`grasp.draw_grasp`: three uniforms per close from the episode's stream, in flex's close
  order), sent to the server as explicit `draws`, and the jaw volume (`grasp.JawVolume`);
- the measurements: `fold_metric.evaluate` (spec 1), `layering.inside_other_layer` (Gate B, decision 026's nominal
  thickness) and the edge stretch at rest, all computed here in Python from the positions the server returns.

What differs is the cloth and how time is cut. The server advances whole XPBD
steps (`XpbdConfig.dt`); each phase of a fold step lasts round(duration / dt)
steps, as flex's phases last round(duration / timestep) of its steps, and the
gripper path is sampled at step boundaries (at most `MAX_KEYS_*` keyframes per
phase, still on step boundaries; the server moves linearly between them).
Grippers: floating TCP frames with the stock AM-ARM200 jaw colliders (or none,
`jaw="none"`), where flex's grippers collide with nothing. The table is the
plane z = 0 without edges (the server's), where flex's is a 1.0 x 0.8 m box;
the metric uses the same table rectangle for both.

Stability per episode (Gate B pre-check, not Gate B): non-finite positions
(`nonFiniteVertices` or `dead`), an explosion (the server's flag: some edge at
`explode_stretch` = 2x its rest length or more during a step, or a vertex
farther than 3 m, flex's bound), and the worst edge stretch at rest after the
start settle, each fold's settle and the final settle. An env that explodes or
dies is not stepped again (flex stops its episode there too); its episode fails.

Batches. All envs of a batch run in lockstep in one server process (the
solver settings are batch-wide), one env per seed.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from training.cloth import layering, priors
from training.cloth.grasp import GraspNoise, JawVolume, draw_grasp
from training.cloth.scene import SceneConfig
from training.cloth.scripted_fold import (FoldMotion, FoldScript, _min_jerk, _to_world, episode_rng, path_point,
                                          plan_fold_motion, plan_steps, sample_noise, seeded_garment, start_pose)
from training.cloth.xpbd_client import XpbdServer, encode_positions, positions
from training.eval import fold_metric
from training.garment import export
from training.garment.mesh import GarmentMesh, MeshConfig, unique_edges

GRIPPERS = ("left", "right")
PARK = {"left": (-0.45, -0.25, 0.25), "right": (0.45, -0.25, 0.25)}  # decision 028's park (the server's default)
MAX_KEYS_DESCEND = 32
MAX_KEYS_CARRY = 180
MAX_KEYS_RISE = 24  # 1 + 32 + 1 + 180 + 1 + 24 = 239 keyframes at most, under the server's 256
MAX_CANDIDATES = 64  # xpbd-serve's cap on vtCapacity and eeCapacity (robot-sim src/clothXpbd/batch.ts)
EXPLOSION_BOUND_M = 3.0  # flex's position bound (scripted_fold.Episode.step_physics)
_FLEX_TABLE = SceneConfig()  # the table rectangle the metric uses, the same for both backends


@dataclass(frozen=True)
class XpbdConfig:
    """Every setting of an XPBD candidate: the batch-wide solver, the per-env material and contacts, the jaws.

    Defaults are the server's (robot-sim `xpbd-serve` v1 at the pin): decision 026's nominal priors for density,
    bending rigidity and both friction coefficients; stretch compliance 0 (inextensible, uncalibrated); velocity
    damping 1/s (no prior); 1.5 mm collision thickness and 3 mm margin; 10 substeps of 1/60 s, detection every 5.
    """

    # batch-wide (open)
    dt: float = 1.0 / 60.0
    substeps: int = 10
    detect_every: int = 5
    vt_capacity: int = 16
    ee_capacity: int = 16
    # material (reset.material)
    areal_density: float = priors.nominal("areal_density")
    bending_rigidity: float = priors.nominal("bending_rigidity")
    stretch_compliance: float = 0.0
    damping: float = 1.0
    # contacts
    table_mu: float = priors.nominal("friction_cloth_surface")
    self_contact: bool = True
    self_thickness: float = 0.0015
    self_margin: float = 0.003
    self_mu: float = priors.nominal("friction_cloth_cloth")
    offset: float = priors.nominal("thickness") / 2  # table and collider offset: half the fabric thickness
    # grippers
    jaw: str = "stock"  # "stock": the AM-ARM200 jaw colliders; "none": no colliders (the grasp still attaches)
    explode_stretch: float = 2.0

    def validate(self) -> None:
        if not (self.dt > 0 and 1 <= self.substeps <= 64 and 1 <= self.detect_every <= self.substeps):
            raise ValueError(f"bad solver settings: dt {self.dt}, substeps {self.substeps}, detect_every {self.detect_every}")
        if not (1 <= self.vt_capacity <= MAX_CANDIDATES and 1 <= self.ee_capacity <= MAX_CANDIDATES):
            raise ValueError(f"candidate capacities must be 1-{MAX_CANDIDATES}: {self.vt_capacity}, {self.ee_capacity}")
        if self.jaw not in ("stock", "none"):
            raise ValueError(f"jaw must be stock or none, got {self.jaw!r}")
        if min(self.stretch_compliance, self.bending_rigidity, self.damping) < 0:
            raise ValueError("compliance, rigidity and damping must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def open_fields(self) -> dict:
        return {"dt": self.dt, "substeps": self.substeps, "detectEvery": self.detect_every,
                "vtCapacity": self.vt_capacity, "eeCapacity": self.ee_capacity}

    def reset_fields(self) -> dict:
        return {
            "material": {"arealDensity": self.areal_density, "bendingRigidity": self.bending_rigidity,
                         "stretchCompliance": self.stretch_compliance, "damping": self.damping},
            "table": {"muStatic": self.table_mu, "muKinetic": self.table_mu, "height": 0.0, "offset": self.offset},
            "self": ({"thickness": self.self_thickness, "margin": self.self_margin, "muStatic": self.self_mu,
                      "muKinetic": self.self_mu} if self.self_contact else False),
            "colliderOffset": self.offset,
            "explodeStretch": self.explode_stretch,
        }


def tcp_quat(rot: np.ndarray) -> list[float]:
    """[w, x, y, z] of a rotation matrix (the protocol's quaternion order)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).ravel())
    return [float(v) for v in q]


def jaw_model_file(jaw: str, default_jaw: dict, directory: Path) -> str | None:
    """The jaw model file for a jaw variant (None: the server's stock jaw). "none" drops every collider."""
    if jaw == "stock":
        return None
    if jaw == "none":
        model = {**default_jaw, "name": f"{default_jaw['name']}-no-colliders", "fixedColliders": [], "movingColliders": [],
                 "source": default_jaw["source"] + "; colliders removed (bimanual-fold decision 030 candidate)"}
        directory.mkdir(parents=True, exist_ok=True)
        p = directory / "jaw-no-colliders.json"
        p.write_text(json.dumps(model, indent=1) + "\n")
        return str(p)
    raise ValueError(jaw)


def garment_file(mesh: GarmentMesh, directory: Path, key: str) -> str:
    """Write the placed garment as a garment-mesh v1 file (vertices and start positions already in the world frame)."""
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / f"{key}.json"
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        export.write_json(mesh, tmp)
        tmp.replace(p)
    return str(p)


def _steps(duration: float, dt: float) -> int:
    return max(1, int(round(duration / dt)))


def _sample(n: int, cap: int) -> list[int]:
    """Step indices 1..n sampled at most `cap` times, always ending at n (keyframes stay on step boundaries)."""
    if n <= cap:
        return list(range(1, n + 1))
    return sorted({int(round(i * n / cap)) for i in range(1, cap + 1)})


@dataclass
class StepTimeline:
    """One fold step's keyframes per gripper, the step's length and the phase starts (in XPBD steps)."""

    keyframes: dict[str, list[dict]]
    n_steps: int
    phase_start: dict[str, int]
    close_segments: list[tuple[int, int]] = field(default_factory=list)  # (start, end) step indices of close / release


def step_timeline(mo: FoldMotion, dt: float, gather: bool = True) -> StepTimeline:
    """The keyframes of a fold step's motion at the backend's step `dt` (FoldScript's phases, flex's paths)."""
    n_desc, n_close, n_carry = _steps(mo.descend_s, dt), _steps(mo.close_s, dt), _steps(mo.carry_s, dt)
    n_rel, n_rise, n_settle = _steps(mo.release_s, dt), _steps(mo.rise_s, dt), _steps(mo.settle_s, dt)
    t_close = n_desc
    t_carry = t_close + n_close
    t_rel = t_carry + n_carry
    t_rise = t_rel + n_rel
    t_settle = t_rise + n_rise
    out: dict[str, list[dict]] = {}
    for g in mo.pick:
        q = tcp_quat(mo.rot[g])

        def kf(step: int, pos: np.ndarray, grip: str) -> dict:
            return {"t": step * dt, "pos": [float(v) for v in pos], "quat": q, "gripper": grip}

        k = [kf(0, mo.approach[g], "open")]
        k += [kf(i, path_point(mo.approach[g], mo.pick[g], float(_min_jerk(i / n_desc))), "open") for i in _sample(n_desc, MAX_KEYS_DESCEND)]
        k.append(kf(t_carry, mo.pick[g], "closed"))
        k += [kf(t_carry + i, path_point(mo.pick[g], mo.place[g], float(_min_jerk(i / n_carry)), mo.lift, mo.arc), "closed")
              for i in _sample(n_carry, MAX_KEYS_CARRY)]
        k.append(kf(t_rise, mo.place[g], "open"))
        k += [kf(t_rise + i, path_point(mo.place[g], mo.up[g], float(_min_jerk(i / n_rise))), "open") for i in _sample(n_rise, MAX_KEYS_RISE)]
        out[g] = k
    return StepTimeline(out, t_settle + n_settle, {"descend": 0, "close": t_close, "carry": t_carry, "release": t_rel,
                                                    "rise": t_rise, "settle": t_settle},
                        [(t_close, t_carry), (t_rel, t_rise)])


def _slerp(qa: list[float], qb: list[float], u: float) -> list[float]:
    a, b = np.asarray(qa, float), np.asarray(qb, float)
    if np.array_equal(a, b):
        return list(qa)
    d = float(a @ b)
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / np.sin(th)
    return [float(v) for v in q / np.linalg.norm(q)]


def keys_in(keys: list[dict], lo: int, hi: int, dt: float) -> list[dict]:
    """The keyframes of steps (lo, hi] of a timeline as one command of its own, re-timed from step lo.

    A command moves a gripper from where the previous one left it to its keyframes and holds it after the last
    (XPBD-SERVE.md "Keyframes"), so a chunk that ends between two keyframes gets one at its end on the line between
    them, and the first chunk keeps the timeline's t = 0 keyframe (a jump between steps): the chunks then make the
    one-command motion. A chunk may not end inside a close or a release (the open/closed state of that keyframe)."""
    steps = [int(round(k["t"] / dt)) for k in keys]
    out = [{**k, "t": (i - lo) * dt} for k, i in zip(keys, steps) if lo < i <= hi or i == lo == 0]
    j = next((j for j, i in enumerate(steps) if i > hi), None)
    if j is not None and j > 0 and steps[j - 1] < hi:
        a, b, ia, ib = keys[j - 1], keys[j], steps[j - 1], steps[j]
        if a["gripper"] != b["gripper"]:
            raise ValueError(f"a chunk ending at step {hi} splits the {a['gripper']} -> {b['gripper']} segment {ia}-{ib}")
        u = (hi - ia) / (ib - ia)
        pa, pb = np.asarray(a["pos"], float), np.asarray(b["pos"], float)
        out.append({**a, "t": (hi - lo) * dt, "pos": [float(v) for v in pa + u * (pb - pa)], "quat": _slerp(a["quat"], b["quat"], u)})
    return out


@dataclass
class EnvState:
    seed: int
    mesh: GarmentMesh
    rest_shirt: np.ndarray
    pose: fold_metric.Pose2D
    rng: np.random.Generator
    noise: GraspNoise
    edges: np.ndarray
    rest_len: np.ndarray
    x: np.ndarray | None = None
    alive: bool = True
    result: dict = field(default_factory=lambda: {"steps": []})
    stats: dict = field(default_factory=lambda: {"finite": True, "exploded": False, "peak_stretch": 0.0, "max_speed_m_s": 0.0,
                                                 "out_of_bounds": False, "vt_overflow": 0, "ee_overflow": 0, "reach_exceeded": 0,
                                                 "margin_exceeded": 0, "max_vt_candidates": 0, "max_ee_candidates": 0,
                                                 "capacity_overflow_steps": 0, "sim_time_s": 0.0, "xpbd_steps": 0})
    grasp_log: list = field(default_factory=list)

    def stretch(self, x: np.ndarray) -> float:
        return float((np.linalg.norm(x[self.edges[:, 0]] - x[self.edges[:, 1]], axis=1) / self.rest_len).max())


def _rest_in_shirt_frame(mesh: GarmentMesh) -> tuple[fold_metric.Pose2D, np.ndarray]:
    pose = start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    return pose, np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])


def _layering(x: np.ndarray, tri: np.ndarray) -> dict:
    return {k: v for k, v in layering.inside_other_layer(x, tri).items() if k != "flags"}


@dataclass
class FrameLog:
    """Optional per-frame capture for rendering: positions and gripper poses at every chunk boundary of one env."""

    env: int = 0
    every_steps: int = 2
    frames: list[dict] = field(default_factory=list)


class XpbdBatch:
    """A lockstep batch of seeded Tier-1 episodes on one server (one env per seed)."""

    def __init__(self, srv: XpbdServer, seeds: list[int], cfg: XpbdConfig = XpbdConfig(), script: FoldScript = FoldScript(),
                 noise: GraspNoise | tuple[tuple[float, float], tuple[float, float]] = GraspNoise(), tuck: bool = True,
                 mesh_config: MeshConfig | None = None, work_dir: Path = Path("runs/xpbd-work"),
                 metric: fold_metric.MetricParams = fold_metric.MetricParams(), frames: FrameLog | None = None):
        cfg.validate()
        self.srv, self.cfg, self.script, self.metric, self.frames = srv, cfg, script, metric, frames
        self.work_dir = Path(work_dir)
        self.envs: list[EnvState] = []
        mc_key = hashlib.sha256(json.dumps(asdict(mesh_config) if mesh_config else None, sort_keys=True).encode()).hexdigest()[:10]
        self.garments: list[str] = []
        for s in seeds:
            mesh = seeded_garment(int(s), tuck=tuck, mesh_config=mesh_config)
            rng = episode_rng(int(s))
            nz = noise if isinstance(noise, GraspNoise) else sample_noise(rng, noise[0], noise[1])
            pose, rest_shirt = _rest_in_shirt_frame(mesh)
            e = unique_edges(mesh.triangles)
            rest_len = np.linalg.norm(mesh.rest[e[:, 0]] - mesh.rest[e[:, 1]], axis=1)
            self.envs.append(EnvState(int(s), mesh, rest_shirt, pose, rng, nz, e, rest_len))
            self.garments.append(garment_file(mesh, self.work_dir / "garments", f"seed{int(s)}-{'tuck' if tuck else 'notuck'}-{mc_key}"))
        self.jaw = jaw_model_file(cfg.jaw, srv.info["defaults"]["jaw"], self.work_dir) if cfg.jaw != "stock" else None
        self.wall_s = 0.0

    # -- server helpers ----------------------------------------------------------------------------
    def _gripper_start(self) -> dict:
        from training.kinematics import grasp as kgrasp

        out = {}
        for g, yaw in (("left", 0.0), ("right", math.pi)):
            out[g] = {"pos": list(PARK[g]), "quat": tcp_quat(kgrasp.top_down(yaw)), "gripper": "open", **({"jaw": self.jaw} if self.jaw else {})}
        return out

    def _absorb(self, i: int, r: dict, phase: str) -> None:
        """Fold one env result into the env's state and stats."""
        ev = self.envs[i]
        x = positions(r)
        ev.x = x
        st, s = ev.stats, r.get("stats", {})
        st["sim_time_s"] = float(r.get("simTime", st["sim_time_s"]))
        st["xpbd_steps"] += int(r.get("steps", 0))
        st["peak_stretch"] = max(st["peak_stretch"], float(s.get("maxEdgeStretch", 0.0)))
        st["max_speed_m_s"] = max(st["max_speed_m_s"], float(r.get("maxSpeed", 0.0)))
        for k_src, k_dst in (("vtOverflow", "vt_overflow"), ("eeOverflow", "ee_overflow"), ("reachExceeded", "reach_exceeded"),
                             ("marginExceeded", "margin_exceeded")):
            st[k_dst] += int(s.get(k_src, 0))
        st["max_vt_candidates"] = max(st["max_vt_candidates"], int(s.get("maxVtCandidates", 0)))
        st["max_ee_candidates"] = max(st["max_ee_candidates"], int(s.get("maxEeCandidates", 0)))
        if r.get("capacityOverflow"):
            st["capacity_overflow_steps"] += 1
        finite = bool(np.isfinite(x).all()) and int(s.get("nonFiniteVertices", 0)) == 0 and not r.get("dead")
        if not finite:
            st["finite"] = False
            ev.alive = False
        elif r.get("exploded") or float(np.abs(x).max()) > EXPLOSION_BOUND_M:
            st["exploded"] = True
            st["out_of_bounds"] = st["out_of_bounds"] or float(np.abs(x).max()) > EXPLOSION_BOUND_M
            ev.alive = False
        for gr in r.get("grasps", []) or []:
            ev.grasp_log.append({"event": "close", "phase": phase, **gr})
        for rl in r.get("releases", []) or []:
            ev.grasp_log.append({"event": "slip" if rl.get("slipped") else "release", "phase": phase, **rl})
        if self.frames is not None and i == self.frames.env:
            self.frames.frames.append({"time": st["sim_time_s"], "phase": phase, "x": x.astype(np.float32),
                                       "grippers": {g: v.get("pose") for g, v in (r.get("grippers") or {}).items()},
                                       "jaw": {g: v.get("state") for g, v in (r.get("grippers") or {}).items()},
                                       "max_edge_stretch": float(s.get("maxEdgeStretch", 0.0)), "exploded": bool(r.get("exploded"))})

    def _step(self, requests: list[tuple[int, dict]], phase: str) -> None:
        if not requests:
            return
        t0 = time.perf_counter()
        reply = self.srv.step([{"env": i, **req} for i, req in requests])
        self.wall_s += time.perf_counter() - t0
        for (i, _), r in zip(requests, reply["envs"]):
            if int(r["env"]) != i:
                raise RuntimeError(f"step reply for env {r['env']} where env {i} was expected")
            self._absorb(i, r, phase)

    # -- the episode -------------------------------------------------------------------------------
    def reset(self) -> None:
        cfg, sp = self.cfg, self.script
        t0 = time.perf_counter()
        fields = cfg.reset_fields()
        reply = self.srv.reset([{"env": i, "garment": self.garments[i], "seed": ev.seed, "settle": sp.start_settle,
                                 "grippers": self._gripper_start(), **fields} for i, ev in enumerate(self.envs)])
        self.wall_s += time.perf_counter() - t0
        for i, r in enumerate(reply["envs"]):
            self._absorb(i, r, "start_settle")
            ev = self.envs[i]
            ev.result["rest_stretch"] = ev.stretch(ev.x) if ev.alive else float("nan")
            if ev.alive:
                ev.result["layering_start"] = _layering(ev.x, ev.mesh.triangles)

    def fold_steps(self) -> None:
        cfg, sp = self.cfg, self.script
        plans = [plan_steps(ev.mesh, ev.rest_shirt, sp) for ev in self.envs]
        volume = JawVolume()
        for k in range(3):
            reqs, motions = [], {}
            for i, ev in enumerate(self.envs):
                if not ev.alive:
                    continue
                name, picks, places_shirt = plans[i][k]
                places = {g: _to_world(ev.pose, xy) for g, xy in places_shirt.items()}
                mo = plan_fold_motion(name, ev.x, picks, places, sp, _FLEX_TABLE.table_half)
                tl = step_timeline(mo, cfg.dt)
                grippers = {}
                draws = {}
                for g in picks:  # flex's close order: the plan's gripper order for this step
                    d = draw_grasp(ev.rng, ev.noise)
                    draws[g] = d
                for g in GRIPPERS:
                    if g in picks:
                        grippers[g] = {"keyframes": tl.keyframes[g], "volume": {"lo": list(volume.lo), "hi": list(volume.hi)},
                                       "gather": sp.gather, "draws": {"miss": draws[g].missed, "slipAt": draws[g].slip_at}}
                motions[i] = (name, mo, tl, draws)
                reqs.append((i, {"duration": tl.n_steps * cfg.dt, "grippers": grippers}))
            if self.frames is not None and any(i == self.frames.env for i, _ in reqs):
                self._step_chunked(reqs, motions)
            else:
                self._step(reqs, plans[0][k][0])
            for i, _ in reqs:
                ev = self.envs[i]
                name, mo, tl, draws = motions[i]
                closes = [g for g in ev.grasp_log if g["event"] == "close" and g.get("phase", "").startswith(name)]
                held = {c["gripper"]: int(c.get("held", 0)) for c in closes}
                slipped = sorted({c["gripper"] for c in closes if c.get("slipped")})
                out = {"step": name, "ok": ev.alive, "held": held, "carry_s": mo.carry_s, "slipped": slipped,
                       "xpbd_steps": tl.n_steps, "draws": {g: asdict(d) for g, d in draws.items()}}
                if ev.alive:
                    out["rest_stretch"] = ev.stretch(ev.x)
                    out["layering"] = _layering(ev.x, ev.mesh.triangles)
                ev.result["steps"].append(out)

    def _step_chunked(self, reqs: list[tuple[int, dict]], motions: dict) -> None:
        """Run a fold step in short commands so the frame log gets positions every `every_steps` steps.

        Chunks never end inside a close or release segment (the grasp events and the gather act within one
        command), and `keys_in` gives each chunk the keyframes of the one-command motion. The physics need not be
        the one-command run's to the bit: the render compares its episode with the recorded run's
        (training/cloth/xpbd_render.py `--source-run`)."""
        cfg = self.cfg
        if any(ev.noise.p_miss or ev.noise.p_slip for ev in self.envs):
            raise ValueError("a frame log needs zero grasp noise: a slip's time is defined over one command's carry")
        n = max(motions[i][2].n_steps for i, _ in reqs)
        cuts: list[int] = []
        segs = [s for i, _ in reqs for s in motions[i][2].close_segments]
        c = 0
        while c < n:
            nxt = min(n, c + self.frames.every_steps)
            while any(a <= nxt < b for a, b in segs):  # never end a chunk inside a close or a release
                nxt += 1
            cuts.append(min(nxt, n))
            c = cuts[-1]
        lo = 0
        name = motions[reqs[0][0]][0]
        for hi in cuts:
            sub = []
            for i, req in reqs:
                tl = motions[i][2]
                if lo >= tl.n_steps or not self.envs[i].alive:
                    continue
                g = {gname: {**gv, "keyframes": keys_in(gv["keyframes"], lo, hi, cfg.dt)} for gname, gv in req["grippers"].items()}
                g = {gname: gv for gname, gv in g.items() if gv["keyframes"]}
                t_close_end = tl.phase_start["carry"]
                if not lo < t_close_end <= hi:  # the draws go with the command that holds the close
                    g = {gname: {k: v for k, v in gv.items() if k != "draws"} for gname, gv in g.items()}
                sub.append((i, {"duration": (min(hi, tl.n_steps) - lo) * cfg.dt, "grippers": g}))
            phase = next((p for p, s in sorted(motions[reqs[0][0]][2].phase_start.items(), key=lambda kv: -kv[1]) if lo >= s), "descend")
            self._step(sub, f"{name}:{phase}")
            lo = hi

    def final_settle(self) -> None:
        sp = self.script
        live = [(i, {"duration": _steps(sp.final_settle, self.cfg.dt) * self.cfg.dt}) for i, ev in enumerate(self.envs) if ev.alive]
        if self.frames is not None and any(i == self.frames.env for i, _ in live):
            n = _steps(sp.final_settle, self.cfg.dt)
            for lo in range(0, n, self.frames.every_steps):
                self._step([(i, {"duration": (min(n, lo + self.frames.every_steps) - lo) * self.cfg.dt}) for i, _ in live], "final_settle")
        else:
            self._step(live, "final_settle")

    def results(self) -> list[dict]:
        hx, hy = _FLEX_TABLE.table_half
        cx, cy = _FLEX_TABLE.table_center
        out = []
        n_envs = len(self.envs)
        for ev in self.envs:
            r = ev.result
            ok = ev.alive and len(r["steps"]) == 3 and all(s["ok"] for s in r["steps"])
            r["final_rest_stretch"] = ev.stretch(ev.x) if ok else float("nan")
            r["metric"] = fold_metric.evaluate(ev.x, ev.mesh.triangles, ev.rest_shirt, ev.mesh.params, ev.pose,
                                               (cx - hx, cx + hx, cy - hy, cy + hy), len(r["steps"]), params=self.metric)
            if not ok:
                r["metric"]["success"] = False
            st = ev.stats
            r.update({
                "ok": ok, "finite": st["finite"], "exploded": st["exploded"], "out_of_bounds": st["out_of_bounds"],
                "peak_stretch": st["peak_stretch"], "max_speed_m_s": st["max_speed_m_s"], "sim_time_s": st["sim_time_s"],
                "xpbd_steps": st["xpbd_steps"],
                # lockstep: every env of the batch shares the wall time; per env it is the batch's wall / envs
                "wall_s": self.wall_s / n_envs, "batch_wall_s": self.wall_s, "batch_envs": n_envs,
                "rtf": st["sim_time_s"] / self.wall_s if self.wall_s > 0 else float("nan"),
                "capacity": {k: st[k] for k in ("vt_overflow", "ee_overflow", "reach_exceeded", "margin_exceeded", "max_vt_candidates",
                                                "max_ee_candidates", "capacity_overflow_steps")},
                "grasp_log": ev.grasp_log,
                "seed": ev.seed, "noise": asdict(ev.noise), "tuck": ev.mesh.meta.get("tuck"), "tier1": ev.mesh.meta["tier1"],
                "size_scale": ev.mesh.meta.get("size_scale"), "n_vertices": ev.mesh.n_vertices,
            })
            r["layering_max"] = max([s.get("layering", {}).get("fraction", 0.0) for s in r["steps"]] or [float("nan")])
            rest = [r["rest_stretch"], *(s["rest_stretch"] for s in r["steps"] if "rest_stretch" in s), r["final_rest_stretch"]]
            rest = [v for v in rest if math.isfinite(v)]
            r["rest_stretch_worst"] = max(rest) if rest else float("nan")
            out.append(r)
        return out

    def run(self) -> list[dict]:
        self.reset()
        self.fold_steps()
        self.final_settle()
        return self.results()


def run_batch(seeds: list[int], cfg: XpbdConfig = XpbdConfig(), script: FoldScript = FoldScript(),
              noise: GraspNoise | tuple[tuple[float, float], tuple[float, float]] = GraspNoise(), tuck: bool = True,
              mesh_config: MeshConfig | None = None, work_dir: Path = Path("runs/xpbd-work"), robot_sim_dir: Path | None = None,
              stderr_path: Path | None = None, frames: FrameLog | None = None, srv: XpbdServer | None = None) -> tuple[list[dict], dict]:
    """Run one lockstep batch of seeded episodes on a fresh server (or `srv`, already opened). Returns (episodes, timing)."""
    own = srv is None
    t0 = time.perf_counter()
    if own:
        srv = XpbdServer.start(robot_sim_dir, max_envs=max(1, len(seeds)), stderr_path=stderr_path)
    try:
        t_open = time.perf_counter()
        if own:
            srv.open(envs=len(seeds), **cfg.open_fields())
        batch = XpbdBatch(srv, list(seeds), cfg, script, noise, tuck, mesh_config, work_dir, frames=frames)
        t_run = time.perf_counter()
        eps = batch.run()
        t_end = time.perf_counter()
        info = {"device": srv.info.get("device"), "executor": srv.info.get("executor")}
    finally:
        if own:
            srv.close()
    timing = {"batch": len(seeds), "wall_s_total": time.perf_counter() - t0, "wall_s_episodes": t_end - t_run,
              "wall_s_server_requests": batch.wall_s, "wall_s_setup": t_run - t_open, "server": info,
              "episodes_per_hour_batch": len(seeds) * 3600.0 / (t_end - t_run) if t_end > t_run else None}
    return eps, timing


__all__ = ["XpbdConfig", "XpbdBatch", "FrameLog", "run_batch", "step_timeline", "keys_in", "tcp_quat", "replace", "encode_positions"]
