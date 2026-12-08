"""A held-out seed's episode draws for the student's gate episodes (S1, S2, T2): the same draws the training construction
gives a training seed, for a frozen seed of a named held-out set only.

Every training sampler refuses reserved-range seeds (`training.seeds.training_seed`), and that stays so: this module adds
no flag or bypass to them. Like `training/eval/heldout_sampler.py` (decision 040), it holds private, unguarded twins of
the samplers an episode needs beyond the garment, each the guarded sampler's own construction (the same streams, spawn
keys, draws and order) without the guard, and a test pins each twin equal to its guarded original on training seeds,
so the two cannot drift apart:

- `_episode_rng(s)`: scripted_fold.episode_rng (grasp-noise stream, spawn key 28);
- `_material(s)`: gate_b.sample_material (decision 026's material, spawn key (29, 1));
- `_appearance(s)`, `_table_texture`, `_step_texture`, `_shirt_texture`: real/stereo_render/appearance.py's
  sample_appearance and its three textures (spawn keys 34, (34, 1), (34, 2), (34, 3));
- `_observation_rng(s)`: training/student/observation.observation_rng (spawn key 8);
- `HeldoutRenderer`: the rig stereo renderer whose `set_appearance` builds the textures with the twins (its guarded
  original would refuse a held-out appearance's seed).

The garment and start come from `heldout_sampler.heldout_garment`. Public entry: `heldout_draws(run, seed, ...)`, which
takes the evaluation run itself (`gates.student.EvaluationRun`, opened by its guard) and accepts only a frozen seed of
that run's set (`heldout_sampler.heldout_seed`). Only the student's evaluation harness (training/eval/gates/student.py)
calls it.
"""

from __future__ import annotations

import colorsys
import math

import numpy as np

from real.stereo_render import appearance as ap
from training.cloth import gate_b, priors
from training.cloth import scripted_fold as sf
from training.eval import heldout_sampler as hs
from training.student import observation as O


def _gen(s: int, key) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(s), spawn_key=tuple(key))))


def _episode_rng(s: int) -> np.random.Generator:
    return _gen(s, (sf.EPISODE_STREAM_KEY,))


def _material(s: int) -> dict[str, float]:
    rng = _gen(s, gate_b.MATERIAL_STREAM_KEY)
    out = {}
    for name in gate_b.MATERIAL_KEYS:
        _, (lo, hi), law = priors.PRIORS[name]
        u = float(rng.uniform())
        if law == "log-uniform":
            out[name] = float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
        elif law == "uniform":
            out[name] = float(lo + u * (hi - lo))
        else:
            raise ValueError(f"{name}: sampling law {law!r}")
    return out


def _appearance(s: int) -> ap.Appearance:
    rng = _gen(s, (ap.APPEARANCE_STREAM,))
    kind = ap.TABLE_KINDS[int(rng.choice(len(ap.TABLE_KINDS), p=ap.TABLE_KIND_P))]
    table = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.6), rng.uniform(0.3, 0.9))
    contrast = rng.uniform(*ap.TABLE_CONTRAST[kind])
    yt = ap.luminance(table)
    for _ in range(64):
        shirt = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.3, 1.0), rng.uniform(0.15, 0.95))
        if abs(ap.luminance(shirt) - yt) >= ap.SHIRT_MIN_CONTRAST:
            break
    else:  # pragma: no cover
        shirt = (0.05, 0.05, 0.05) if yt > 0.5 else (0.95, 0.95, 0.95)
    return ap.Appearance(
        seed=int(s), table_kind=kind, table_rgb=tuple(float(x) for x in table), table_contrast=float(contrast),
        shirt_rgb=tuple(float(x) for x in shirt), shirt_texture=float(rng.uniform(0.0, ap.SHIRT_TEXTURE_MAX)),
        light_elevation_deg=float(rng.uniform(45.0, 85.0)), light_azimuth_deg=float(rng.uniform(0.0, 360.0)),
        light_diffuse=float(rng.uniform(0.35, 0.7)), ambient=float(rng.uniform(0.2, 0.45)),
        blur_sigma_px=float(rng.uniform(0.0, 0.6)), noise_sigma=float(rng.uniform(0.5, 2.5)),
        right_gain=float(rng.uniform(0.97, 1.03)),
        pose_dpos_m=tuple(float(x) for x in rng.uniform(-ap.POSE_TOL_M, ap.POSE_TOL_M, 3)),
        pose_drot_deg=tuple(float(x) for x in rng.uniform(-ap.POSE_TOL_DEG, ap.POSE_TOL_DEG, 3)),
    )


def _table_texture(app: ap.Appearance, n: int = ap.TEX_TABLE_PX) -> np.ndarray:
    rng = _gen(app.seed, (ap.APPEARANCE_STREAM, 1))
    if app.table_kind == "grain":
        period = rng.uniform(3.0, 10.0)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        th = rng.uniform(0.0, np.pi)
        across = np.cos(th) * yy + np.sin(th) * xx
        along = -np.sin(th) * yy + np.cos(th) * xx
        warp = ap._noise(rng, n, (64.0, 16.0), (0.7, 0.3)) * rng.uniform(5.0, 20.0)
        pat = 0.5 + 0.5 * np.sin(2 * np.pi * (across + warp) / period + 0.3 * np.sin(along / rng.uniform(40, 120)))
        pat = 0.7 * pat + 0.3 * ap._noise(rng, n, (2.0, 6.0), (0.5, 0.5))
    else:
        pat = ap._noise(rng, n, (2.0, 6.0, 20.0), (0.5, 0.3, 0.2))
    return ap._to_rgb8(app.table_rgb, pat, app.table_contrast)


def _step_texture(app: ap.Appearance, n: int = 256) -> np.ndarray:
    rng = _gen(app.seed, (ap.APPEARANCE_STREAM, 2))
    pat = ap._noise(rng, n, (2.5, 8.0), (0.6, 0.4))
    return ap._to_rgb8(app.table_rgb, pat, max(app.table_contrast, 0.1))


def _shirt_texture(app: ap.Appearance, n: int = ap.TEX_SHIRT_PX) -> np.ndarray:
    rng = _gen(app.seed, (ap.APPEARANCE_STREAM, 3))
    pat = ap._noise(rng, n, (1.3, 2.6, 3.9), (0.5, 0.3, 0.2))
    f = 1.0 - app.shirt_texture * pat
    g = np.clip(f * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def _observation_rng(s: int) -> np.random.Generator:
    return _gen(s, (O.OBS_STREAM,))


def heldout_renderer_factory():
    """RigStereoRenderer with set_appearance built from the twins (module docstring)."""
    from real.stereo_render.renderer import RigStereoRenderer

    class HeldoutRenderer(RigStereoRenderer):
        def set_appearance(self, app: ap.Appearance) -> None:
            m = self.model
            for name, img in (("e1_table", _table_texture(app)), ("e1_shirt", _shirt_texture(app)),
                              ("e1_step", _step_texture(app))):
                tid = self.tex_ids[name]
                adr, size = m.tex_adr[tid], m.tex_width[tid] * m.tex_height[tid] * 3
                m.tex_data[adr:adr + size] = img.reshape(-1)
                self._upload("texture", tid)
            rgba = (*app.shirt_rgb, 1.0)
            m.geom_rgba[self.cloth_gid] = rgba
            m.mat_rgba[self.mat_shirt] = rgba
            m.light_dir[self.light_id] = ap.light_direction(app)
            m.light_diffuse[self.light_id] = [app.light_diffuse] * 3
            m.light_specular[self.light_id] = [0.0] * 3
            m.vis.headlight.ambient = [app.ambient] * 3
            m.vis.headlight.diffuse = [0.1] * 3
            m.vis.headlight.specular = [0.0] * 3
            self.appearance = app

    return HeldoutRenderer


def _draws(s: int, mesh, spec, obs_randomization: O.ObsRandomization):
    """rollout.training_draws's construction for seed s, unguarded, with the garment given (private: tests pin it equal
    to training_draws on training seeds; callers go through `heldout_draws`)."""
    from training.cloth import sweep
    from training.cloth.grasp import GraspNoise
    from training.cloth.scene import with_overrides
    from training.expert import run as XR
    from training.student.rollout import Draws

    cfg, script = sweep.candidate(XR.CLOTH)
    mat = None
    if spec.material == "randomized":
        mat = _material(s)
        cfg = with_overrides(cfg, **{gate_b.MATERIAL_KEYS[k]: v for k, v in mat.items()})
    elif spec.material != "nominal":
        raise ValueError(f"material must be nominal or randomized, got {spec.material!r}")
    rng = _episode_rng(s)
    gn = sf.sample_noise(rng, XR.MISS_RATE_RANGE, XR.SLIP_RATE_RANGE) if spec.noise == "on" else GraspNoise()
    orng = _observation_rng(s)
    draw = obs_randomization.draw(orng) if spec.randomize_obs else O.NOMINAL
    return Draws(int(s), mesh, cfg, script, mat, gn, rng, _appearance(s), draw, orng)


def heldout_draws(run, seed: object, spec, obs_randomization: O.ObsRandomization):
    """A frozen held-out seed's `rollout.Draws`, inside an evaluation run only: `run` is the
    `gates.student.EvaluationRun` (anything else raises EvaluationRefused), and the seed must be one of its set's
    (anything else raises EvaluationRefused or HeldOutSeedError), checked before any draw."""
    from training.cloth import sweep
    from training.eval.gates.student import EvaluationRefused, EvaluationRun
    from training.expert import run as XR

    if not isinstance(run, EvaluationRun):
        raise EvaluationRefused("held-out draws exist only inside an EvaluationRun (gates.student.EvaluationRun.open)")
    set_name = run.gate.set_name
    s = hs.heldout_seed(set_name, seed)
    if s not in run.seeds:
        raise EvaluationRefused(f"seed {s} is not one of this run's {set_name} seeds")
    mesh = hs.heldout_garment(set_name, s, mesh_config=sweep.candidate_mesh(XR.CLOTH))
    return _draws(s, mesh, spec, obs_randomization)
