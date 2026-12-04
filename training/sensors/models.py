"""Simulated readings of each grasp-check option (decision 033).

Every model maps (GraspState, EpisodeParams) to the raw numbers its device
reports, drawing reading noise from a `ReadingStream`, and turns a reading and
the episode's tare reading (an empty close at episode start, taken by the
executor itself) into the features the check classifies. All of them read the
grasp through `pinch.settle`, so they agree on where the jaws stop.

Options (sensor_priors.json carries every number and its source):

- `ServoBaseline`  free: the STS3215 gripper servo's position (ticks) and load
  after a force-limited close. Its information is the jaw opening.
- `IrProximity`    VCNL4040 behind a window recessed in the upper (moving) pad,
  looking across the gap at a dark lower pad. Counts follow the application
  note's distance curve, scaled by the target's 940 nm reflectance relative to
  the 18 % reference card; cloth layers over the dark pad add up by the
  two-flux adding rule.
- `TofRanging`     VL6180X or VL53L4CD in the same window: range (mm) and the
  return signal rate (relative units; rate noise UNVERIFIED).
- `MagneticPad`    ReSkin/AnySkin style: a 2 x 1 mm N42 magnet in the lower pad
  above an MLX90393 at two depths, in the printed TPU pad ("magpad") or in a
  soft silicone skin ("anyskin"). Reads the pad's indentation.
  The MLX90393 is configured at GAIN_SEL 7, RES 2 on Z (0.968 uT/LSB, output
  range +-22000 LSB = +-21.3 mT, datasheet Tables 17 and 21), the highest gain
  (Figure 3's noise) with a range that holds the ~14 mT rest field. Readings
  beyond the range are clipped at it (the datasheet states no behaviour
  there; an assumption) and `railed` reports them.
- `MagneticGap`    the same parts as a gap gauge: the magnet in the lower jaw,
  the MLX90393 in the upper jaw. Reads the jaw opening at the fingertip.
- `Fused`          several options read together (the sensor arms of the
  paired comparison fuse each sensor with the free baseline).

Readings are float vectors in device units; each model draws a fixed number of
normals per reading from its own named stream, so a reading does not depend on
which other options were read for the same seed.
"""

from __future__ import annotations

import math
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from training.seeds import training_seed
from training.sensors import priors
from training.sensors.pinch import Pinch, settle
from training.sensors.priors import EpisodeParams
from training.sensors.state import GraspState, LayerProfile

PS_FULL_SCALE = 65535          # VCNL4040 16-bit proximity output (datasheet)
MIN_MAGNET_DISTANCE_MM = 0.2   # geometric floor for the magnet-to-sensor distance
TICK_ZERO = 2048               # arbitrary encoder origin (readings are used as differences)


class ReadingStream:
    """Per-check reading noise: one PCG64 stream per (training seed, option key)."""

    def __init__(self, seed: int):
        self.seed = training_seed(seed)
        self._gens: dict[str, np.random.Generator] = {}

    def normals(self, key: str, n: int) -> np.ndarray:
        g = self._gens.get(key)
        if g is None:
            ss = np.random.SeedSequence(self.seed, spawn_key=(zlib.crc32(key.encode()),))
            g = self._gens[key] = np.random.Generator(np.random.PCG64(ss))
        return g.standard_normal(n)


# ---------------------------------------------------------------- physics helpers

def axial_field_T(z_mm: float | np.ndarray, br_T: float, thickness_mm: float, diameter_mm: float) -> np.ndarray:
    """On-axis flux density of an axially magnetised cylinder at distance z from a pole face (supermagnete formula)."""
    z = np.asarray(z_mm, dtype=float)
    r = diameter_mm / 2.0
    d = thickness_mm
    return br_T / 2.0 * ((d + z) / np.sqrt(r * r + (d + z) ** 2) - z / np.sqrt(r * r + z * z))


def stack_reflectance(n_layers: int, r1: float, t1: float, backing: float) -> float:
    """Diffuse reflectance of n identical layers over a backing (two-flux adding rule)."""
    t1 = min(t1, 0.95 * (1.0 - r1))   # energy: R + T < 1
    r = backing
    for _ in range(int(n_layers)):
        r = r1 + t1 * t1 * r / (1.0 - r1 * r)
    return r


def vcnl_counts_at(distance_mm: float | np.ndarray) -> np.ndarray:
    """Application-note Fig. 14 (100 mA, 1T, 18 % card), log-log interpolated and clamped to the read range."""
    c = priors.nominal("vcnl4040_curve_100mA_1T")
    x = np.log(np.asarray(c["distance_mm"], dtype=float))
    y = np.log(np.asarray(c["counts"], dtype=float))
    d = np.clip(np.asarray(distance_mm, dtype=float), math.exp(x[0]), math.exp(x[-1]))
    return np.exp(np.interp(np.log(d), x, y))


def _pinch(state: GraspState, p: EpisodeParams, lower: str) -> Pinch:
    return settle(state.profile, p.compressed_layer_mm, p.pad_k_N_per_mm3("tpu"), p.pad_k_N_per_mm3(lower),
                  p.grip_force_N, state.jaw_opening_mm)


def _window_cells(state: GraspState, depth_mm: float) -> tuple[int, np.ndarray]:
    prof = state.profile
    return prof.strip_at(depth_mm), prof.centre_cells()


# ---------------------------------------------------------------- models

class SignalModel(ABC):
    key: str = ""
    label: str = ""
    raw_names: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    n_noise: int = 0
    lower_pad: str = "tpu"     # which pad sits on the lower (fixed) jaw

    @abstractmethod
    def read(self, state: GraspState, p: EpisodeParams, stream: ReadingStream) -> np.ndarray: ...

    @abstractmethod
    def features(self, reading: np.ndarray, tare: np.ndarray, p: EpisodeParams) -> np.ndarray: ...

    def tare(self, state: GraspState, p: EpisodeParams, stream: ReadingStream) -> np.ndarray:
        """The executor's empty close at episode start, with this grasp's kind and pad grid."""
        return self.read(state.emptied(), p, stream)

    can_rail: bool = False     # whether a reading can sit at the end of the device's output range

    def railed(self, reading: np.ndarray) -> bool:
        """Whether any value of a reading sits at the end of the device's output range."""
        return False


class ServoBaseline(SignalModel):
    key = "servo"
    label = "STS3215 position + load (free baseline)"
    raw_names = ("position_ticks", "load_fraction")
    feature_names = ("d_gap_mm", "d_load")
    n_noise = 2

    def __init__(self, lower_pad: str = "tpu"):
        # The pads are those of the gripper the servo closes: a sensor that replaces the
        # lower pad (the magnetic skin) changes where the jaws stop.
        self.lower_pad = lower_pad

    def read(self, state, p, stream):
        z = stream.normals(self.key, self.n_noise)
        pin = _pinch(state, p, self.lower_pad)
        g_empty = _pinch(state.emptied(), p, self.lower_pad).gap_mm
        ticks = TICK_ZERO + round((pin.gap_mm + p.stall_repeatability_mm * z[0]) / p.gap_mm_per_tick)
        quantum = float(priors.nominal("load_quantum"))
        load = p.load_level + p.load_per_mm_stack * max(pin.gap_mm - g_empty, 0.0) + p.load_noise_sigma * z[1]
        load = float(np.clip(round(load / quantum) * quantum, -1.0, 1.0))
        return np.array([float(ticks), load])

    def features(self, reading, tare, p):
        # The transmission (mm per tick) is a property of the built gripper, measured once.
        return np.array([(reading[0] - tare[0]) * p.gap_mm_per_tick, reading[1] - tare[1]])


def _optical_view(state: GraspState, p: EpisodeParams) -> tuple[np.ndarray, np.ndarray]:
    """(distance mm, target reflectance) for each window cell."""
    pin = _pinch(state, p, "tpu")
    recess = float(priors.nominal("optical_window_recess_mm"))
    strip, cols = _window_cells(state, float(priors.nominal("optical_window_depth_mm")))
    n = state.profile.counts[strip, cols]
    s = pin.stack_mm[strip, cols]
    dist = recess + np.maximum(0.0, pin.gap_mm - s)
    refl = np.array([stack_reflectance(int(k), p.cloth_R1, p.cloth_T1, p.dark_R) for k in n])
    return dist, refl


class IrProximity(SignalModel):
    key = "vcnl4040"
    label = "VCNL4040 IR proximity across the gap"
    raw_names = ("ps_counts",)
    feature_names = ("d_counts",)
    n_noise = 1

    def read(self, state, p, stream):
        z = stream.normals(self.key, self.n_noise)
        dist, refl = _optical_view(state, p)
        ref = float(priors.nominal("vcnl4040_reference_reflectance"))
        signal = float(np.mean(p.optical_gain * vcnl_counts_at(dist) * refl / ref))
        counts = round(p.vcnl_offset_counts + signal + p.vcnl_noise_counts * z[0])
        return np.array([float(np.clip(counts, 0, PS_FULL_SCALE))])

    can_rail = True

    def railed(self, reading):
        return bool(np.any(np.asarray(reading) >= PS_FULL_SCALE))

    def features(self, reading, tare, p):
        return np.array([reading[0] - tare[0]])


@dataclass(frozen=True)
class TofSpec:
    key: str
    label: str
    noise_param: str | None      # per-episode noise parameter, or None for a fixed sigma
    fixed_sigma_mm: float = 0.0


VL6180X = TofSpec("vl6180x", "VL6180X time of flight across the gap", "vl6180x_noise_mm")
VL53L4CD = TofSpec("vl53l4cd", "VL53L4CD time of flight across the gap", None,
                   fixed_sigma_mm=7.0 / 1.645)  # +-7 mm holds 90 % of readings (datasheet Table 17)


class TofRanging(SignalModel):
    raw_names = ("range_mm", "return_rate_rel")
    feature_names = ("d_range_mm", "log_rate_ratio")
    n_noise = 2

    def __init__(self, spec: TofSpec):
        self.spec = spec
        self.key = spec.key
        self.label = spec.label

    def read(self, state, p, stream):
        z = stream.normals(self.key, self.n_noise)
        dist, refl = _optical_view(state, p)
        recess = float(priors.nominal("optical_window_recess_mm"))
        sigma = p.vl6180x_noise_mm if self.spec.noise_param else self.spec.fixed_sigma_mm
        rng_mm = max(0.0, round(float(np.mean(dist)) + p.tof_offset_residual_mm + sigma * z[0]))
        rate = float(np.mean(p.optical_gain * refl * (recess / dist) ** 2)) * max(0.0, 1.0 + p.tof_rate_noise_rel * z[1])
        return np.array([float(rng_mm), rate])

    def features(self, reading, tare, p):
        return np.array([reading[0] - tare[0], math.log(max(reading[1], 1e-9) / max(tare[1], 1e-9))])


def mlx_range_uT() -> float:
    """The configured MLX90393 Z output range (uT): Table 21's LSB range times the configured resolution,
    and never above the 50 mT saturation onset."""
    lsb = float(priors.nominal("mlx90393_output_range_lsb")) * float(priors.nominal("mlx90393_resolution_uT"))
    return min(lsb, 1e3 * float(priors.nominal("mlx90393_saturation_mT")))


def _magnet_field_T(distance_mm, remanence_T: float) -> np.ndarray:
    return axial_field_T(np.maximum(distance_mm, MIN_MAGNET_DISTANCE_MM), remanence_T,
                         float(priors.nominal("magnet_thickness_mm")), float(priors.nominal("magnet_diameter_mm")))


def _field_uT(distance_mm: np.ndarray, p: EpisodeParams, z_drift: np.ndarray, z_noise: np.ndarray) -> np.ndarray:
    b = _magnet_field_T(distance_mm, p.magnet_remanence_T)
    b_uT = 1e6 * p.magnetic_gain * b * (1.0 + p.magnet_drift_rel * z_drift) + p.mlx_noise_uT * z_noise
    q = float(priors.nominal("mlx90393_resolution_uT"))
    lim = mlx_range_uT()
    return np.clip(np.round(b_uT / q) * q, -lim, lim)      # clipped at the configured output range


def _empty_close_gap_extreme_mm() -> float:
    """The jaw opening of an empty close at the strongest squeeze of the priors (most force, softest TPU pads)."""
    f_hi = float(max(priors.entry("grip_force_N")["range"]))
    e_lo = priors.gent_young_mpa(float(min(priors.entry("pad_shore_a")["range"])))
    k_lo = e_lo / float(max(priors.entry("pad_thickness_mm")["range"]))
    side = float(np.sqrt(priors.nominal("pad_area_mm2")))
    empty = LayerProfile.empty(1, 1, float(priors.nominal("pad_depth_mm")), side)
    return settle(empty, 1.0, k_lo, k_lo, f_hi).gap_mm


def rest_field_upper_uT(distance_mm: float) -> float:
    """Field at a magnet-to-sensor distance at the largest remanence and gain spread of the priors (uT)."""
    br_hi = float(max(priors.entry("magnet_remanence_T")["range"]))
    gain_hi = float(max(priors.entry("magnetic_gain_spread")["range"]))
    return float(1e6 * gain_hi * _magnet_field_T(np.asarray(distance_mm, dtype=float), br_hi))


def check_magnet_geometry(distance_mm: float, what: str) -> None:
    """Refuse a magnet geometry whose field at rest, at the priors' largest remanence and gain, is outside the range."""
    b = rest_field_upper_uT(distance_mm)
    if not b < mlx_range_uT():
        raise ValueError(f"{what}: the field at rest ({distance_mm:.2f} mm) can reach {b / 1e3:.1f} mT, outside "
                         f"the MLX90393's configured +-{mlx_range_uT() / 1e3:.1f} mT range")


class MagneticPad(SignalModel):
    """A magnet in the lower pad above an MLX90393 at each site; reads the pad's indentation.

    material "tpu": the magnet sits in a pocket of the printed C3 pad (Gent modulus, priced
    option "magpad"). material "skin": a soft magnetic skin as in ReSkin/AnySkin (modulus
    `skin_young_MPa`, UNVERIFIED; option "anyskin", whose kit price is UNVERIFIED).
    """

    def __init__(self, material: str = "tpu"):
        if material not in ("tpu", "skin"):
            raise ValueError("material must be 'tpu' or 'skin'")
        self.material = material
        self.lower_pad = material
        self.key = "magpad" if material == "tpu" else "anyskin"
        self.label = ("MLX90393 under a magnet in the printed lower pad, two sites" if material == "tpu"
                      else "MLX90393 under a magnet in a soft silicone skin (AnySkin style), two sites")
        self.sites_mm = tuple(float(x) for x in priors.nominal("magnetic_pad_sites_mm"))
        self.raw_names = tuple(f"bz_site{i}_uT" for i in range(len(self.sites_mm)))
        self.feature_names = tuple(f"log_bz_ratio_site{i}" for i in range(len(self.sites_mm)))
        self.n_noise = 4 * len(self.sites_mm)
        check_magnet_geometry(float(priors.nominal("magnet_pad_distance_mm")), self.key)

    can_rail = True

    def railed(self, reading):
        return bool(np.any(np.abs(np.asarray(reading)) >= mlx_range_uT()))

    def read(self, state, p, stream):
        z = stream.normals(self.key, self.n_noise).reshape(len(self.sites_mm), 4)
        pin = _pinch(state, p, self.material)
        ind = pin.indentation_mm(p.pad_k_N_per_mm3(self.material), state.profile.cell_area_mm2)
        d0 = float(priors.nominal("magnet_pad_distance_mm"))
        out = np.empty(len(self.sites_mm))
        for i, depth in enumerate(self.sites_mm):
            strip, cols = _window_cells(state, depth)
            delta = float(np.mean(ind[strip, cols]))
            delta = min(delta, p.pad_thickness_mm)                 # the soft pad bottoms out
            delta = delta * (1.0 + p.elastomer_repeatability_rel * z[i, 0]) + p.elastomer_floor_mm * z[i, 1]
            out[i] = _field_uT(np.array(d0 - delta), p, z[i, 2:3], z[i, 3:4])[0]
        return out

    def features(self, reading, tare, p):
        return np.log(np.maximum(np.abs(reading), 1e-3) / np.maximum(np.abs(tare), 1e-3))


class MagneticGap(SignalModel):
    key = "maggap"
    label = "MLX90393 across the jaw gap from a magnet in the lower jaw (gap gauge)"
    raw_names = ("bz_uT",)
    feature_names = ("log_bz_ratio",)
    n_noise = 3
    can_rail = True

    def __init__(self):
        # The field is largest with the jaws closed empty, the pads pressed into each other.
        check_magnet_geometry(float(priors.nominal("magnet_gap_distance_mm")) + _empty_close_gap_extreme_mm(), self.key)

    def railed(self, reading):
        return bool(np.any(np.abs(np.asarray(reading)) >= mlx_range_uT()))

    def read(self, state, p, stream):
        z = stream.normals(self.key, self.n_noise)
        pin = _pinch(state, p, "tpu")
        d = float(priors.nominal("magnet_gap_distance_mm")) + pin.gap_mm + p.elastomer_floor_mm * z[0]
        return _field_uT(np.array([d]), p, z[1:2], z[2:3])

    def features(self, reading, tare, p):
        return np.log(np.maximum(np.abs(reading), 1e-3) / np.maximum(np.abs(tare), 1e-3))


class Fused(SignalModel):
    """Several options read at the same check; features are concatenated."""

    def __init__(self, *parts: SignalModel):
        if len({m.key for m in parts}) != len(parts):
            raise ValueError("fused parts must be distinct options")
        self.parts = parts
        self.key = "+".join(m.key for m in parts)
        self.label = " + ".join(m.label for m in parts)
        self.raw_names = tuple(f"{m.key}.{n}" for m in parts for n in m.raw_names)
        self.feature_names = tuple(f"{m.key}.{n}" for m in parts for n in m.feature_names)
        self.n_noise = sum(m.n_noise for m in parts)
        pads = {m.lower_pad for m in parts}
        if len(pads) != 1:
            raise ValueError(f"fused parts must assume the same lower pad, got {sorted(pads)}")
        self.lower_pad = pads.pop()
        self.can_rail = any(m.can_rail for m in parts)

    def railed(self, reading):
        return any(m.railed(r) for m, r in zip(self.parts, self._split(reading, "raw_names")))

    def _split(self, v: np.ndarray, names: str) -> list[np.ndarray]:
        sizes = [len(getattr(m, names)) for m in self.parts]
        return np.split(np.asarray(v), np.cumsum(sizes)[:-1])

    def read(self, state, p, stream):
        return np.concatenate([m.read(state, p, stream) for m in self.parts])

    def features(self, reading, tare, p):
        r, t = self._split(reading, "raw_names"), self._split(tare, "raw_names")
        return np.concatenate([m.features(ri, ti, p) for m, ri, ti in zip(self.parts, r, t)])


def options() -> dict[str, SignalModel]:
    """Every candidate, the free baseline, and each sensor fused with the baseline (the paired comparison's arms)."""
    base = ServoBaseline()
    sensors = [IrProximity(), TofRanging(VL6180X), TofRanging(VL53L4CD), MagneticPad("tpu"), MagneticPad("skin"),
               MagneticGap()]
    out: dict[str, SignalModel] = {base.key: base}
    for s in sensors:
        out[s.key] = s
    for s in sensors:
        f = Fused(ServoBaseline(lower_pad=s.lower_pad), s)
        out[f.key] = f
    return out
