"""The Calibrate session's fits, one command per step (docs/hardware/calibration.md, decision 035).

Each step reads the files capture.py wrote and the previous step's output, writes its own JSON (and, where
offsets change, a NEW profile file; nothing is overwritten), prints a one-line verdict and exits 0 on pass,
1 on fail. No step moves an arm.

    python -m real.calibration.session grid   --arm left --touches left-grid.jsonl --profile left.profile.json --out DIR
    python -m real.calibration.session shared --touches-left left-board.jsonl --touches-right right-board.jsonl \
        --grid-left DIR/grid-left.json --grid-right DIR/grid-right.json --out DIR
    python -m real.calibration.session camera --intrinsics K.json --images R0.png R1.png R2.png R3.png R4.png \
        --shared DIR/shared.json --touches-left left-board.jsonl --touches-right right-board.jsonl --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import grid as g
from real.calibration import shared
from real.calibration.arm import ArmKinematics, TouchTool, offsets_to_zero_ticks
from real.calibration.capture import load_touches
from tools.arm_model import JOINTS

ARM_JOINTS = JOINTS[:6]
_TOOL: TouchTool | None = None  # set by --tool-point; None = the stock jaws' touch point (arm.stock_touch_tool)


def _kin(arm: str) -> ArmKinematics:
    return ArmKinematics(arm, _TOOL)


def set_tool_point(point_F: tuple[float, float, float] | None, name: str = "cli_tool_point") -> None:
    """Use another touch point (m, in the Fixed_Jaw frame F), e.g. Phase C's jaw tip from its build notes."""
    global _TOOL
    _TOOL = None if point_F is None else TouchTool(name, tuple(float(v) for v in point_F), "--tool-point")


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as fh:  # never overwrite a session record
        fh.write(json.dumps(obj, indent=1, default=float) + "\n")


def _profile_with_offsets(profile: dict, side: str, offsets: np.ndarray, note: str) -> dict:
    names = [f"{side}_{j}" for j in ARM_JOINTS]
    zero = offsets_to_zero_ticks(profile, names, offsets)
    out = json.loads(json.dumps(profile))
    for j in out["joints"]:
        if j["jointName"] in zero:
            j["zeroOffsetTicks"] = zero[j["jointName"]]
    out.setdefault("notes", [])
    if isinstance(out["notes"], list):
        out["notes"].append(note)
    return out


def grid_step(arm: str, touches: Path, out: Path, profile_path: Path | None = None) -> dict:
    t = load_touches(touches)
    missing = [lab for lab in g.GRID_LABELS if lab not in t["q"]]
    if missing:
        raise SystemExit(f"grid touches missing: {missing}")
    q = np.array([t["q"][lab] for lab in g.GRID_LABELS])
    kin = _kin(arm)
    zeroed = g.fit_grid(kin, q, fit_joints=())
    fit = g.fit_grid(kin, q)
    need = g.needs_offsets(zeroed)
    ident = g.identifiability(kin, q + fit.offsets_rad, fit.T_base_S)
    offsets = fit.offsets_rad if need else np.zeros(6)
    res = {"step": "grid", "arm": arm, "touches": touches.name, "touch_tool": {"name": kin.tool.name, "point_F": list(kin.tool.point_F)},
           "as_zeroed": {"errors_mm": (zeroed.errors_m * 1e3).tolist(),
           "max_mm": zeroed.max_error_m * 1e3}, "needs_offsets": need, "bar_mm": g.ERROR_BAR_M * 1e3,
           "fit": {"offsets_deg": dict(zip(ARM_JOINTS, np.degrees(fit.offsets_rad).tolist())),
                   "std_deg": dict(zip(ARM_JOINTS, np.degrees(fit.offsets_std_rad).tolist())),
                   "errors_mm": (fit.errors_m * 1e3).tolist(), "max_mm": fit.max_error_m * 1e3,
                   "sheet_pose_base": {"x_mm": fit.T_base_S[0, 3] * 1e3, "y_mm": fit.T_base_S[1, 3] * 1e3,
                                       "yaw_deg": math.degrees(fr.yaw_of(fit.T_base_S[:3, :3]))}},
           "applied_offsets_rad": offsets.tolist(),
           "identifiability": {k: v["class"] for k, v in ident["parameters"].items()},
           "pass": (not need) or fit.max_error_m <= g.ERROR_BAR_M}
    if profile_path is not None:
        prof = json.loads(profile_path.read_text())
        newp = _profile_with_offsets(prof, arm, offsets, f"E3 grid offsets {touches.name}")
        res["profile_out"] = f"{arm}.grid.profile.json"
        _write(out / res["profile_out"], newp)
    _write(out / f"grid-{arm}.json", res)
    return res


def _corrected_points(arm: str, touches: Path, labels, offsets: np.ndarray):
    t = load_touches(touches)
    missing = [lab for lab in labels if lab not in t["q"]]
    if missing:
        raise SystemExit(f"{arm}: touches missing: {missing}")
    q = np.array([t["q"][lab] for lab in labels]) + offsets
    return _kin(arm).points(q), q


def shared_step(touches: dict[str, Path], grids: dict[str, Path], out: Path) -> dict:
    off = {s: np.array(json.loads(grids[s].read_text())["applied_offsets_rad"]) for s in ("left", "right")}
    p = {s: _corrected_points(s, touches[s], ch.TOUCH_LABELS, off[s])[0] for s in ("left", "right")}
    reg = shared.base_to_base(p["left"], p["right"])
    t0 = {s: shared.arm_to_sheet(p[s]) for s in ("left", "right")}
    zone = shared.zone_frame(t0["left"].transform, t0["right"].transform)
    res = shared.check(reg, zone)
    pan = shared.pan_corrections(zone)
    doc = {"step": "shared", "check": res, "T_L_R": reg.transform.tolist(), "T_W_S0": zone["T_W_S0"].tolist(),
           "T_W_base": {s: zone["arms"][s]["T_W_base"].tolist() for s in zone["arms"]},
           "arm_to_sheet_rms_mm": {s: t0[s].rms * 1e3 for s in t0},
           "pan_correction_deg": {s: math.degrees(v) for s, v in pan.items()},
           "grid_offsets_rad": {s: off[s].tolist() for s in off},
           "offsets_rad": {s: (off[s] + np.r_[pan[s], np.zeros(5)]).tolist() for s in off}, "pass": res["pass"]}
    for s in ("left", "right"):  # the profile Simulo uses: grid offsets plus the pan correction
        grid_prof = grids[s].parent / f"{s}.grid.profile.json"
        if grid_prof.exists():
            prof = json.loads(grid_prof.read_text())
            name = f"{s}_{ARM_JOINTS[0]}"
            j = next(x for x in prof["joints"] if x["jointName"] == name)
            j["zeroOffsetTicks"] = offsets_to_zero_ticks(prof, [name], [pan[s]])[name]
            doc.setdefault("profiles_out", {})[s] = f"{s}.calibrated.profile.json"
            _write(out / f"{s}.calibrated.profile.json", prof)
    _write(out / "shared.json", doc)
    return doc


def camera_step(intrinsics: Path, images: list[Path], shared_json: Path, touches: dict[str, Path], out: Path) -> dict:
    import cv2

    kj = json.loads(intrinsics.read_text())
    k = np.array([[kj["fx"], 0.0, kj["cx"]], [0.0, kj["fy"], kj["cy"]], [0.0, 0.0, 1.0]])
    dets = [ch.detect(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in images]
    if any(len(d.ids) < 6 for d in dets):
        raise SystemExit(f"board not found in every image: corners {[len(d.ids) for d in dets]}")
    fit = ch.fit_camera(dets, k)
    sh = json.loads(shared_json.read_text())
    t_w_c = np.array(sh["T_W_S0"]) @ fit.T_S0_C
    d0 = dets[0]
    if any(c not in d0.ids for c in ch.CHECK_CORNERS):
        raise SystemExit("a check corner is not detected in the reference image")
    uv = np.array([d0.corners_px[list(d0.ids).index(c)] for c in ch.CHECK_CORNERS])
    res_all, per_arm = [], {}
    for s in ("left", "right"):
        # The measured base (shared step) with the grid's offsets: the frame the shared step measured it in.
        pts, _ = _corrected_points(s, touches[s], ch.CHECK_LABELS, np.array(sh["grid_offsets_rad"][s]))
        pts_w = fr.apply(np.array(sh["T_W_base"][s]), pts)
        r = ch.cross_check(uv, pts_w, k, t_w_c)
        per_arm[s] = (r * 1e3).tolist()
        res_all.append(r)
    summary = ch.cross_check_summary(np.concatenate(res_all))
    doc = {"step": "camera", "T_W_C": t_w_c.tolist(), "T_S0_C": fit.T_S0_C.tolist(), "reprojection_rms_px": fit.reproj_rms_px,
           "plane_residual_max_mm": fit.plane_max_m * 1e3, "corners_per_image": fit.n_corners,
           "cross_check_mm": per_arm, "cross_check": summary, "bar_mm": ch.RESIDUAL_BAR_M * 1e3, "pass": summary["pass"],
           "camera_height_m": float(t_w_c[2, 3])}
    _write(out / "camera.json", doc)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("grid")
    a1.add_argument("--arm", choices=("left", "right"), required=True)
    a1.add_argument("--touches", required=True)
    a1.add_argument("--profile")
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("shared")
    for s in ("left", "right"):
        a2.add_argument(f"--touches-{s}", required=True)
        a2.add_argument(f"--grid-{s}", required=True)
    a2.add_argument("--out", required=True)
    a3 = sub.add_parser("camera")
    a3.add_argument("--intrinsics", required=True, help="JSON {fx, fy, cx, cy} of the rectified left image")
    a3.add_argument("--images", nargs="+", required=True, help="R0 first (the placement both arms touched)")
    a3.add_argument("--shared", required=True)
    for s in ("left", "right"):
        a3.add_argument(f"--touches-{s}", required=True)
    a3.add_argument("--out", required=True)
    for p in (a1, a2, a3):
        p.add_argument("--tool-point", help="touch point x,y,z (m) in the Fixed_Jaw frame; default: the stock jaws' (model value)")
    a = ap.parse_args(argv)
    set_tool_point(tuple(float(v) for v in a.tool_point.split(",")) if a.tool_point else None)
    out = Path(a.out)
    if a.cmd == "grid":
        r = grid_step(a.arm, Path(a.touches), out, Path(a.profile) if a.profile else None)
        print(f"grid {a.arm}: as-zeroed max {r['as_zeroed']['max_mm']:.1f} mm, offsets {'fitted' if r['needs_offsets'] else 'not needed'}, "
              f"after {r['fit']['max_mm']:.1f} mm: {'PASS' if r['pass'] else 'FAIL'}")
    elif a.cmd == "shared":
        r = shared_step({"left": Path(a.touches_left), "right": Path(a.touches_right)},
                        {"left": Path(a.grid_left), "right": Path(a.grid_right)}, out)
        c = r["check"]
        print(f"shared: residual {c['rms_mm']:.2f} mm, separation {c['separation_error_mm']:+.1f} mm, pan corrections "
              f"{r['pan_correction_deg']['left']:+.2f} / {r['pan_correction_deg']['right']:+.2f} deg: {'PASS' if r['pass'] else 'FAIL'}")
    else:
        r = camera_step(Path(a.intrinsics), [Path(p) for p in a.images], Path(a.shared),
                        {"left": Path(a.touches_left), "right": Path(a.touches_right)}, out)
        print(f"camera: reprojection {r['reprojection_rms_px']:.2f} px, cross-check {r['cross_check']['rms_mm']:.2f} mm RMS "
              f"(max {r['cross_check']['max_mm']:.2f}): {'PASS' if r['pass'] else 'FAIL'}")
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
