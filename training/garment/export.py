"""Garment mesh exporters: plain JSON and a MuJoCo MJCF 2-D flex, plus a settle check (decision 027).

JSON (`to_json`, format "bimanual-fold/garment-mesh" version 1)
---------------------------------------------------------------
Plain arrays for robot-sim and an XPBD fallback: rest `vertices` and
`initial_positions` (metres), `triangles` (outward), `vertex_panel`,
`triangle_panel`, `edges` with `rest_edge_lengths`, `seams`, `openings`,
`keypoints` ({name: {front, back}}), the shirt parameters and the seed record.
`read_json` reads it back into a GarmentMesh.

MJCF (`flex_mjcf`)
------------------
One `<flexcomp type="direct" dim="2">` whose points are the REST positions, so
MuJoCo's reference shape (edge rest lengths, elasticity) is the flat-laid
shirt. Append it at the END of `<worldbody>` (`insert_at_end_of_worldbody`):
its vertex bodies and their slide joints then come after every existing body,
joint, qpos and dof, so no existing index moves. The initial state (wrinkles,
tuck) is not in the XML: `set_initial_state` writes it into qpos after
`mj_resetData`, because points given in the XML would become the rest shape.

Material and contact values come from `FlexParams`. `default_flex_params()`
reads `models/cloth/material_priors.json` when it exists and has a top-level
"garment_mesh_flex" object (keys = FlexParams fields, a number or
{"value": x}); otherwise it returns `placeholder_flex_params()`, smoke-test
PLACEHOLDERS that are not priors and not tuned (with a UserWarning when the
file exists but has no such object). Phase B's tuning writes that
object; the material priors' own "simulators.mujoco_flex" block (decision 026)
maps priors to MuJoCo through a mesh-dependent factor and is not read here.

MuJoCo 3.7.0 limits found while building this (decision 027): at most 50
contacts per geom pair (mjmodel.h: mjMAXCONPAIR), and a flex against one geom,
against another flex, or against itself counts as ONE pair. One plane or one
box under a shirt of about 1,500 vertices supports only 50 contacts, and only
50 self-contacts can hold the front layer off the back. `table_tiles_mjcf`
builds the table from small static bodies so each tile is its own pair.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from training.garment import flat_shirt as fs
from training.garment.mesh import BACK, FRONT, PANEL_NAMES, GarmentMesh, MeshConfig, mesh_stats, unique_edges

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIAL_PRIORS_PATH = REPO_ROOT / "models" / "cloth" / "material_priors.json"
JSON_FORMAT = "bimanual-fold/garment-mesh"
JSON_VERSION = 1
MJ_MAXCONPAIR = 50  # mujoco/include/mujoco/mjmodel.h (3.7.0): "maximum number of contacts per geom pair"


@dataclass(frozen=True)
class FlexParams:
    """MJCF flexcomp settings (SI units). See the MuJoCo 3.7.0 XML reference, flex and flexcomp."""

    radius: float
    areal_density: float  # kg/m^2; flexcomp mass = areal_density x rest area of both panels
    young: float
    poisson: float
    thickness: float
    damping: float
    elastic2d: str = "both"
    edge_equality: str = "false"
    edge_damping: float = 0.0
    selfcollide: str = "auto"
    internal: bool = False
    condim: int = 3
    friction: tuple[float, float, float] | None = None
    margin: float = 0.0
    rgba: tuple[float, float, float, float] = (0.22, 0.45, 0.85, 1.0)
    status: str = ""

    def validate(self) -> None:
        if not (self.radius > 0 and self.areal_density > 0 and self.thickness > 0):
            raise ValueError("radius, areal_density and thickness must be positive")
        if not (self.young >= 0 and 0 <= self.poisson < 0.5 and self.damping >= 0 and self.edge_damping >= 0):
            raise ValueError("bad elasticity values")
        if self.elastic2d not in ("none", "bend", "stretch", "both"):
            raise ValueError(f"elastic2d {self.elastic2d!r}")
        if self.edge_equality not in ("false", "true", "vert", "strain"):
            raise ValueError(f"edge_equality {self.edge_equality!r}")
        if self.selfcollide not in ("none", "narrow", "bvh", "sap", "auto"):
            raise ValueError(f"selfcollide {self.selfcollide!r}")
        if self.margin < 0:
            raise ValueError("margin must be >= 0")


def placeholder_flex_params() -> FlexParams:
    """PLACEHOLDER values for the smoke test only: not priors, not tuned (decision 027).

    areal_density 0.180 kg/m^2 is the one cited number: the Gildan 5000B sheet
    (size_priors.json source gildan_5000B) prints "5.3-ounce, 100% U.S. cotton";
    read as 5.3 oz/yd^2 (the US convention for fabric weight; the sheet does not
    print the unit, UNVERIFIED reading) that is 0.1797 kg/m^2. Every other value
    is a placeholder chosen only because the 0.5 s settle runs without NaN at
    a 1 ms step.
    """
    oz_yd2 = 5.3 * 0.028349523125 / 0.83612736
    return FlexParams(
        radius=0.0015,
        areal_density=round(oz_yd2, 4),
        young=1.0e4,
        poisson=0.2,
        thickness=1.0e-3,
        damping=1.0e-3,
        elastic2d="both",
        status="PLACEHOLDER (decision 027): smoke-test values, not priors; areal_density from the Gildan 5000B '5.3-ounce' read as oz/yd^2 (UNVERIFIED unit)",
    )


FLEX_BLOCK = "garment_mesh_flex"


def default_flex_params(path: Path = MATERIAL_PRIORS_PATH) -> FlexParams:
    """models/cloth/material_priors.json's top-level "garment_mesh_flex" object if present, else the placeholders.

    No file: the placeholders, silently. A file without that object (for example
    decision 026's priors, whose "simulators.mujoco_flex" block is not read
    here): the placeholders with a UserWarning, so the fallback is not silent.
    """
    ph = placeholder_flex_params()
    if not path.exists():
        return ph
    data = json.loads(path.read_text())
    block = data.get(FLEX_BLOCK) if isinstance(data, dict) else None
    if not isinstance(block, dict):
        status = ph.status + f"; {path.name} has no top-level '{FLEX_BLOCK}' object"
        warnings.warn(f"{path.name} exists but has no top-level '{FLEX_BLOCK}' object: using the PLACEHOLDER flex values "
                      "(decision 027)", UserWarning, stacklevel=2)
        return replace(ph, status=status)
    names = {f.name for f in fields(FlexParams)} - {"status"}
    over = {}
    for k, v in block.items():
        if k not in names:
            raise ValueError(f"{path.name} {FLEX_BLOCK}: unknown field {k!r}")
        v = v["value"] if isinstance(v, dict) else v
        over[k] = tuple(v) if isinstance(v, list) else v
    fp = replace(ph, **over, status=f"from {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path.name} {FLEX_BLOCK}")
    fp.validate()
    return fp


def rest_area(mesh: GarmentMesh) -> float:
    a = mesh.rest[mesh.triangles[:, 1]] - mesh.rest[mesh.triangles[:, 0]]
    b = mesh.rest[mesh.triangles[:, 2]] - mesh.rest[mesh.triangles[:, 0]]
    return float(0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum())


def check_start_clearance(mesh: GarmentMesh, flex: FlexParams) -> None:
    """Raise ValueError unless the flat rest stack starts without contact for this flex radius."""
    c = mesh.config
    if not flex.radius + flex.margin < c.back_height:
        raise ValueError(f"radius + margin {flex.radius + flex.margin} must be below back_height {c.back_height}")
    if not 2 * flex.radius + flex.margin < c.layer_gap:
        raise ValueError(f"2 radius + margin {2 * flex.radius + flex.margin} must be below layer_gap {c.layer_gap}")


def _fmt(x: float) -> str:
    s = f"{x:.6f}"
    return "0.000000" if s == "-0.000000" else s


def flex_mjcf(mesh: GarmentMesh, flex: FlexParams | None = None, name: str = "shirt", indent: str = "    ",
              check_clearance: bool = True) -> str:
    """A `<flexcomp>` element (text) for the mesh's REST positions; append it at the end of <worldbody>.

    check_clearance=False skips check_start_clearance (only for tests that overlap layers on purpose).
    """
    flex = flex or default_flex_params()
    flex.validate()
    if check_clearance:
        check_start_clearance(mesh, flex)
    mass = flex.areal_density * rest_area(mesh)
    pts = " ".join(_fmt(v) for v in mesh.rest.ravel())
    el = " ".join(str(int(i)) for i in mesh.triangles.ravel())
    rgba = " ".join(f"{v:g}" for v in flex.rgba)
    contact = [
        f'selfcollide="{flex.selfcollide}"',
        f'internal="{"true" if flex.internal else "false"}"',
        f'condim="{flex.condim}"',
    ]
    if flex.friction is not None:
        contact.append('friction="' + " ".join(f"{v:g}" for v in flex.friction) + '"')
    if flex.margin:
        contact.append(f'margin="{flex.margin:g}"')
    lines = [
        f"{indent}<!-- bimanual-fold garment mesh (decision 027): {mesh.n_vertices} vertices, {len(mesh.triangles)} triangles;"
        f" points are the flat REST shape, the initial state goes in qpos. Material: {flex.status} -->",
        f'{indent}<flexcomp name="{name}" type="direct" dim="2" dof="full" radius="{flex.radius:g}" mass="{mass:.6g}" rgba="{rgba}"',
        f'{indent}          point="{pts}"',
        f'{indent}          element="{el}">',
        f'{indent}  <edge equality="{flex.edge_equality}" damping="{flex.edge_damping:g}"/>',
        f'{indent}  <elasticity young="{flex.young:g}" poisson="{flex.poisson:g}" thickness="{flex.thickness:g}"'
        f' damping="{flex.damping:g}" elastic2d="{flex.elastic2d}"/>',
        f"{indent}  <contact {' '.join(contact)}/>",
        f"{indent}</flexcomp>",
    ]
    return "\n".join(lines) + "\n"


def insert_at_end_of_worldbody(xml: str, snippet: str) -> str:
    """Insert `snippet` just before the LAST </worldbody>, so existing body/joint/qpos indices stay unchanged."""
    i = xml.rfind("</worldbody>")
    if i < 0:
        raise ValueError("no </worldbody> in the model XML")
    return xml[:i] + snippet + xml[i:]


def table_tiles_mjcf(xmin: float, xmax: float, ymin: float, ymax: float, tile: float = 0.04,
                     thickness: float = 0.02, top_z: float = 0.0, prefix: str = "table_tile", rgba: str = "0.82 0.82 0.8 1") -> str:
    """A table top made of static box bodies, one per tile, top face at top_z.

    Each tile is its own body, so a flex gets up to MJ_MAXCONPAIR contacts PER
    TILE; geoms that share a body (all of <worldbody>'s own geoms, for example)
    share one 50-contact budget against a flex (decision 027).
    """
    nx = max(1, math.ceil((xmax - xmin) / tile - 1e-9))
    ny = max(1, math.ceil((ymax - ymin) / tile - 1e-9))
    out = []
    for i in range(nx):
        for j in range(ny):
            x = xmin + (i + 0.5) * tile
            y = ymin + (j + 0.5) * tile
            out.append(
                f'    <body name="{prefix}_{i}_{j}" pos="{x:.4f} {y:.4f} {top_z - thickness / 2:.4f}">'
                f'<geom type="box" size="{tile / 2:g} {tile / 2:g} {thickness / 2:g}" rgba="{rgba}"/></body>'
            )
    return "\n".join(out) + "\n"


def smoke_model_xml(mesh: GarmentMesh, flex: FlexParams | None = None, table: str = "plane", tile: float = 0.04,
                    timestep: float = 0.001, name: str = "shirt") -> str:
    """A standalone scene: a table (one plane, or tiles under the shirt's footprint plus 10 cm) and the flex at the end.

    Solver settings are PLACEHOLDERS for the smoke test: implicitfast, CG.
    """
    if table == "plane":
        table_xml = '    <geom name="table" type="plane" size="1 1 0.01" rgba="0.82 0.82 0.8 1"/>\n'
    elif table == "tiles":
        lo = mesh.initial[:, :2].min(axis=0) - 0.10
        hi = mesh.initial[:, :2].max(axis=0) + 0.10
        table_xml = table_tiles_mjcf(lo[0], hi[0], lo[1], hi[1], tile=tile)
    else:
        raise ValueError("table must be 'plane' or 'tiles'")
    base = (
        "<mujoco model=\"garment-smoke\">\n"
        f'  <option timestep="{timestep:g}" integrator="implicitfast" solver="CG"/>\n'
        "  <worldbody>\n"
        f"{table_xml}"
        "  </worldbody>\n"
        "</mujoco>\n"
    )
    return insert_at_end_of_worldbody(base, flex_mjcf(mesh, flex, name=name))


def flex_qpos_addresses(model, name: str = "shirt") -> np.ndarray:
    """(nvert, 3) qpos addresses of each flex vertex's x, y, z slide joints (flexcomp dof="full", unpinned)."""
    import mujoco

    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    if fid < 0:
        raise ValueError(f"no flex named {name!r}")
    adr, num = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
    bodies = model.flex_vertbodyid[adr:adr + num]
    out = np.empty((num, 3), dtype=np.int64)
    for i, b in enumerate(bodies):
        j0, nj = int(model.body_jntadr[b]), int(model.body_jntnum[b])
        if nj != 3 or any(model.jnt_type[j0 + k] != mujoco.mjtJoint.mjJNT_SLIDE for k in range(3)):
            raise ValueError(f"flex vertex {i}: body {b} does not have 3 slide joints (pinned or not dof='full')")
        axes = model.jnt_axis[j0:j0 + 3]
        if not np.allclose(axes, np.eye(3)):
            raise ValueError(f"flex vertex {i}: slide axes are not world x, y, z")
        out[i] = model.jnt_qposadr[j0:j0 + 3]
    return out


def set_initial_state(model, data, mesh: GarmentMesh, name: str = "shirt") -> None:
    """Write mesh.initial into qpos (displacement from each vertex body's rest position) and run mj_forward."""
    import mujoco

    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    adr, num = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
    if num != mesh.n_vertices:
        raise ValueError(f"flex {name!r} has {num} vertices, mesh has {mesh.n_vertices}")
    bodies = model.flex_vertbodyid[adr:adr + num]
    qadr = flex_qpos_addresses(model, name)
    if not np.allclose(model.body_pos[bodies], mesh.rest, atol=1e-6):
        raise ValueError("flex vertex bodies are not at the mesh's rest positions (wrong mesh, or the flexcomp was moved)")
    data.qpos[qadr] = mesh.initial - model.body_pos[bodies]
    data.qvel[model.jnt_dofadr[model.body_jntadr[bodies]][:, None] + np.arange(3)] = 0.0
    mujoco.mj_forward(model, data)


def _pair_counts(data) -> dict[str, int]:
    """Largest number of contacts in one (geom or flex) pair, for flex-geom and flex-flex contacts."""
    n = data.ncon
    if n == 0:
        return {"flex_geom_max": 0, "flex_self_max": 0, "flex_geom_total": 0, "flex_self_total": 0}
    g = data.contact.geom[:n]
    f = data.contact.flex[:n]
    fg = (f >= 0).any(axis=1) & (g >= 0).any(axis=1)
    ff = (f >= 0).all(axis=1)
    out = {"flex_geom_total": int(fg.sum()), "flex_self_total": int(ff.sum())}
    out["flex_geom_max"] = int(np.unique(g[fg].max(axis=1), return_counts=True)[1].max()) if fg.any() else 0
    out["flex_self_max"] = int(np.unique(f[ff], axis=0, return_counts=True)[1].max()) if ff.any() else 0
    return out


def layer_order_violations(mesh: GarmentMesh, positions: np.ndarray, reference: np.ndarray | None = None) -> float:
    """Fraction of front-only vertices below their back twin (the back-only vertex nearest in the reference x, y).

    Only meaningful where nothing is tucked or folded (the reference default is
    mesh.rest): a flat-laid shirt should keep its front over its back.
    """
    from scipy.spatial import cKDTree

    ref = mesh.rest if reference is None else reference
    fi = np.where(mesh.vertex_panel == FRONT)[0]
    bi = np.where(mesh.vertex_panel == BACK)[0]
    _, j = cKDTree(ref[bi, :2]).query(ref[fi, :2])
    return float(np.mean(positions[fi, 2] < positions[bi[j], 2]))


def settle(mesh: GarmentMesh, flex: FlexParams | None = None, seconds: float = 0.5, table: str = "plane",
           tile: float = 0.04, timestep: float = 0.001) -> dict:
    """Compile the smoke scene, start from mesh.initial and step `seconds` with MuJoCo's auto-reset OFF.

    Returns finite (no NaN or Inf in qpos/qvel at any step), MuJoCo warning
    counts, the height range, edge strain at the end, per-pair contact maxima
    (whether any pair reached the 50-contact cap), the layer-order violation
    fraction and timing. A smoke check only: none of these is a Gate B number.
    """
    import mujoco

    flex = flex or default_flex_params()
    xml = smoke_model_xml(mesh, flex, table=table, tile=tile, timestep=timestep)
    t0 = time.perf_counter()
    model = mujoco.MjModel.from_xml_string(xml)
    compile_s = time.perf_counter() - t0
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    data = mujoco.MjData(model)
    set_initial_state(model, data, mesh)
    start_pairs = _pair_counts(data)
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "shirt")
    adr = int(model.flex_vertadr[fid])
    n_steps = int(round(seconds / model.opt.timestep))
    finite = True
    pair_max = {"flex_geom_max": 0, "flex_self_max": 0}
    t0 = time.perf_counter()
    steps = 0
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        steps += 1
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            finite = False
            break
        pc = _pair_counts(data)
        for k in pair_max:
            pair_max[k] = max(pair_max[k], pc[k])
    wall = time.perf_counter() - t0
    x = data.flexvert_xpos[adr:adr + mesh.n_vertices].copy()
    warnings = {mujoco.mjtWarning(k).name: int(data.warning[k].number) for k in range(len(data.warning)) if data.warning[k].number}
    e = unique_edges(mesh.triangles)
    rel = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.linalg.norm(mesh.rest[e[:, 0]] - mesh.rest[e[:, 1]], axis=1)
    return {
        "table": table,
        "tile_m": tile if table == "tiles" else None,
        "timestep_s": model.opt.timestep,
        "seconds": seconds,
        "steps": steps,
        "finite": finite,
        "warnings": warnings,
        "compile_s": round(compile_s, 3),
        "ms_per_step": round(wall / max(steps, 1) * 1e3, 3),
        "z_min_m": float(np.nanmin(x[:, 2])),
        "z_max_m": float(np.nanmax(x[:, 2])),
        "edge_ratio_min": float(np.nanmin(rel)),
        "edge_ratio_max": float(np.nanmax(rel)),
        "vertices_below_table_1cm": int((x[:, 2] < -0.01).sum()),
        "front_below_back_fraction": layer_order_violations(mesh, x),
        "contacts_at_start": start_pairs,
        "pair_contact_max": pair_max,
        "pair_cap_reached": bool(max(pair_max.values()) >= MJ_MAXCONPAIR),
        "max_speed_m_s": float(np.abs(data.qvel).max()) if finite else float("nan"),
        "flex": asdict(flex),
    }


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def to_json(mesh: GarmentMesh) -> dict:
    """The plain-JSON form of a mesh (see the module docstring)."""
    e = unique_edges(mesh.triangles)
    rest_len = np.linalg.norm(mesh.rest[e[:, 0]] - mesh.rest[e[:, 1]], axis=1)
    st = mesh_stats(mesh)
    return {
        "format": JSON_FORMAT,
        "version": JSON_VERSION,
        "decision": "docs/decisions/027-garment-mesh-generator.md",
        "units": "metres",
        "frame": "shirt frame (decision 005): origin at the body centre, +y toward the collar, +x the viewer's right seen from the hem, z up from the table; moved by GarmentMesh.placed() if meta.placement is set",
        "panel_names": list(PANEL_NAMES),
        "params": {k: (None if v is None else float(v)) for k, v in asdict(mesh.params).items()},
        "config": asdict(mesh.config),
        "edge_length_target": float(mesh.edge_length),
        "vertices": mesh.rest.tolist(),
        "initial_positions": mesh.initial.tolist(),
        "triangles": mesh.triangles.tolist(),
        "triangle_panel": mesh.triangle_panel.tolist(),
        "vertex_panel": mesh.vertex_panel.tolist(),
        "edges": e.tolist(),
        "rest_edge_lengths": rest_len.tolist(),
        "seams": mesh.seams,
        "openings": mesh.openings,
        "keypoints": mesh.keypoints,
        "fold_keypoints": list(fs.FOLD_KEYPOINTS),
        "meta": mesh.meta,
        "stats": {k: st[k] for k in ("n_vertices", "n_triangles", "n_edges", "euler_characteristic", "n_boundary_loops", "edge_length_m")},
    }


def write_json(mesh: GarmentMesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_json(mesh), separators=(",", ":")) + "\n")


def from_json(data: dict) -> GarmentMesh:
    if data.get("format") != JSON_FORMAT or data.get("version") != JSON_VERSION:
        raise ValueError(f"not a {JSON_FORMAT} v{JSON_VERSION} file")
    return GarmentMesh(
        params=fs.ShirtParams(**data["params"]),
        config=MeshConfig(**data["config"]),
        rest=np.array(data["vertices"], dtype=float),
        initial=np.array(data["initial_positions"], dtype=float),
        triangles=np.array(data["triangles"], dtype=np.int64),
        vertex_panel=np.array(data["vertex_panel"], dtype=np.int8),
        triangle_panel=np.array(data["triangle_panel"], dtype=np.int8),
        keypoints={k: {"front": v["front"], "back": v["back"]} for k, v in data["keypoints"].items()},
        seams={k: list(v) for k, v in data["seams"].items()},
        openings={k: list(v) for k, v in data["openings"].items()},
        edge_length=float(data["edge_length_target"]),
        meta=dict(data["meta"]),
    )


def read_json(path: Path) -> GarmentMesh:
    return from_json(json.loads(Path(path).read_text()))
