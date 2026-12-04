"""Cited sensor priors (`models/sensors/sensor_priors.json`) and per-episode parameter draws.

Each episode draws one `EpisodeParams` from the priors with its own sensor
RNG stream. Every option reads the same draw, in the same fixed order, so two
options compared on one seed share the cloth, the pad and the grip force and
differ only in what they measure. `mode="nominal"` returns every parameter at
its nominal value (the noise of single readings still applies).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIORS_PATH = REPO_ROOT / "models" / "sensors" / "sensor_priors.json"
MATERIAL_PATH = REPO_ROOT / "models" / "cloth" / "material_priors.json"
MODES = ("prior", "nominal")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(PRIORS_PATH.read_text())


def entry(name: str) -> dict:
    return load()["parameters"][name]


def nominal(name: str):
    return entry(name)["value"]


def draw(name: str, rng: np.random.Generator, mode: str = "prior") -> float:
    """One draw of a scalar parameter. Always consumes exactly one uniform, so the stream stays aligned."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    e = entry(name)
    u = float(rng.uniform())
    if mode == "nominal" or e["range"] is None or e["sampling"] == "fixed":
        return float(e["value"])
    lo, hi = (float(x) for x in e["range"])
    if e["sampling"] == "uniform":
        return lo + u * (hi - lo)
    if e["sampling"] == "log-uniform":
        if lo <= 0:
            raise ValueError(f"{name}: log-uniform needs a positive range, got {e['range']}")
        return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
    raise ValueError(f"{name}: unknown sampling {e['sampling']!r}")


@lru_cache(maxsize=1)
def layer_thickness_prior_m() -> tuple[float, tuple[float, float]]:
    """Decision 026's fabric thickness: (nominal, (lo, hi)) in metres, uniform."""
    t = json.loads(MATERIAL_PATH.read_text())["parameters"]["thickness"]
    if t["sampling"] != "uniform":
        raise ValueError(f"material thickness sampling changed to {t['sampling']!r}; update the sensor priors")
    return float(t["value"]), (float(t["range"][0]), float(t["range"][1]))


def kes_tm_ratio() -> float:
    """TM / T0 of KES fabric A: 1 - 2 WC / (LC Pm T0), with T0 in cm (see sensor_priors.json kes_tm_ratio)."""
    k = nominal("kes_fabric_a")
    pm = float(nominal("kes_max_pressure_gf_cm2"))
    t0_cm = k["T_mm"] / 10.0
    return 1.0 - 2.0 * k["WC_gf_cm_per_cm2"] / (k["LC"] * pm * t0_cm)


def gent_young_mpa(shore_a: float) -> float:
    """Gent's relation (sensor_priors.json gent_relation): Young's modulus in MPa from Shore A hardness."""
    if not 0.0 <= shore_a < 100.0:
        raise ValueError(f"Shore A must be in [0, 100), got {shore_a}")
    return 0.0981 * (56.0 + 7.62336 * shore_a) / (0.137505 * (254.0 - 2.54 * shore_a))


def mm_per_tick(rotation_rad: float) -> float:
    """Jaw-gap change per encoder tick for a transmission that opens the full aperture over `rotation_rad`."""
    steps = float(nominal("encoder_steps_per_rev"))
    return float(nominal("gripper_aperture_mm")) / rotation_rad * (2.0 * math.pi / steps)


@dataclass(frozen=True)
class EpisodeParams:
    """Everything the signal models need for one episode (one shirt, one pad instance, one session)."""

    grip_force_N: float
    layer_thickness_mm: float          # uncompressed (decision 026)
    pinch_compression_factor: float
    pad_young_MPa: float               # TPU / silicone pad (R4, Gent)
    pad_thickness_mm: float
    skin_young_MPa: float              # soft magnetic skin
    gap_mm_per_tick: float
    stall_repeatability_mm: float
    load_noise_sigma: float
    load_per_mm_stack: float
    load_level: float                  # held load of an empty close (cancels in the tare)
    optical_gain: float
    vcnl_noise_counts: float
    vcnl_offset_counts: float
    cloth_R1: float
    cloth_T1: float
    dark_R: float
    vl6180x_noise_mm: float
    tof_offset_residual_mm: float
    tof_rate_noise_rel: float
    mlx_noise_uT: float
    magnet_remanence_T: float
    magnetic_gain: float
    elastomer_repeatability_rel: float
    elastomer_floor_mm: float
    magnet_drift_rel: float

    @property
    def compressed_layer_mm(self) -> float:
        """One layer's thickness under the pinch: t x TM/T0 x pinch factor."""
        return self.layer_thickness_mm * kes_tm_ratio() * self.pinch_compression_factor

    def pad_k_N_per_mm3(self, material: str) -> float:
        """Pad stiffness per unit area (N/mm per mm^2): E / h, for 'tpu' (the C3 pad) or 'skin' (magnetic skin)."""
        e = {"tpu": self.pad_young_MPa, "skin": self.skin_young_MPa}[material]
        return e / self.pad_thickness_mm


def sample_episode(rng: np.random.Generator, mode: str = "prior") -> EpisodeParams:
    """One episode's parameters. Consumes exactly one uniform per field, in a fixed order, whatever the mode."""
    t_nom, (t_lo, t_hi) = layer_thickness_prior_m()
    u_t = float(rng.uniform())
    thickness_mm = 1e3 * (t_nom if mode == "nominal" else t_lo + u_t * (t_hi - t_lo))
    shore = draw("pad_shore_a", rng, mode)
    rot = draw("gripper_servo_rotation_rad", rng, mode)
    values = dict(
        grip_force_N=draw("grip_force_N", rng, mode),
        layer_thickness_mm=thickness_mm,
        pinch_compression_factor=draw("pinch_compression_factor", rng, mode),
        pad_young_MPa=gent_young_mpa(shore),
        pad_thickness_mm=draw("pad_thickness_mm", rng, mode),
        skin_young_MPa=draw("skin_young_MPa", rng, mode),
        gap_mm_per_tick=mm_per_tick(rot),
        stall_repeatability_mm=draw("stall_repeatability_mm", rng, mode),
        load_noise_sigma=draw("load_noise_sigma", rng, mode),
        load_per_mm_stack=draw("load_per_mm_stack", rng, mode),
        load_level=draw("load_level_empty", rng, mode),
        optical_gain=draw("optical_gain_spread", rng, mode),
        vcnl_noise_counts=draw("vcnl4040_noise_counts", rng, mode),
        vcnl_offset_counts=draw("vcnl4040_offset_counts", rng, mode),
        cloth_R1=draw("cloth_nir_reflectance_1layer", rng, mode),
        cloth_T1=draw("cloth_nir_transmittance_1layer", rng, mode),
        dark_R=draw("dark_pad_nir_reflectance", rng, mode),
        vl6180x_noise_mm=draw("vl6180x_noise_mm", rng, mode),
        tof_offset_residual_mm=draw("vl6180x_offset_residual_mm", rng, mode),
        tof_rate_noise_rel=draw("tof_rate_noise_rel", rng, mode),
        mlx_noise_uT=draw("mlx90393_noise_z_uT", rng, mode),
        magnet_remanence_T=draw("magnet_remanence_T", rng, mode),
        magnetic_gain=draw("magnetic_gain_spread", rng, mode),
        elastomer_repeatability_rel=draw("elastomer_repeatability_rel", rng, mode),
        elastomer_floor_mm=draw("elastomer_floor_mm", rng, mode),
        magnet_drift_rel=draw("magnet_drift_rel", rng, mode),
    )
    names = [f.name for f in fields(EpisodeParams)]
    assert list(values) == names, "EpisodeParams field order and the draw order must match"
    return EpisodeParams(**values)
