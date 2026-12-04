"""The Calibrate session's fits, one command per step (docs/hardware/calibration.md, decision 035).

Each step reads the files capture.py wrote and the previous step's output, writes its own JSON (and, where
offsets change, a NEW profile file; nothing is overwritten), prints a one-line verdict and exits 0 on pass,
1 on fail. No step moves an arm.

    python -m real.calibration.session grid   --arm left --touches left-grid.jsonl --profile left.profile.json --out DIR
        [--offset-rule always|over_bar]
    python -m real.calibration.session shared --touches-left left-board.jsonl --touches-right right-board.jsonl \
        --grid-left DIR/grid-left.json --grid-right DIR/grid-right.json --out DIR
    python -m real.calibration.session camera --intrinsics K.json --images R0.png R1.png R2.png R3.png R4.png \
        --shared DIR/shared.json --touches-left left-board.jsonl left-R1.jsonl left-R3.jsonl \
        --touches-right right-board.jsonl right-R2.jsonl right-R4.jsonl --out DIR

Touch logs keep raw ticks. Every step after the grid decodes them with the profile the grid fit was made against
(recorded in grid-<arm>.json) and adds the grid's offsets once, so the logs may be captured through the wizard's
profile or through <arm>.grid.profile.json alike. A step that fails writes its JSON (with "pass": false) but no
profile, and the next step refuses that JSON; re-run the step into a new --out folder after re-touching (capture
with --labels and pass the new log after the old one). The grid step applies the fitted offsets by
grid.OFFSET_RULE ("always", decision 035), the rule the study's whole chain runs. Every step must run with the same
touch point (--tool-point, recorded in grid-<arm>.json and shared.json; a step run with another is refused).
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
from real.calibration.servo_log import mapping_from_profile
from tools.arm_model import JOINTS

ARM_JOINTS = JOINTS[:6]
_TOOL: TouchTool | None = None  # set by --tool-point; None = the stock jaws' touch point (arm.stock_touch_tool)


def _kin(arm: str) -> ArmKinematics:
    return ArmKinematics(arm, _TOOL)


TOOL_POINT_MAX_M = 0.3  # a touch point farther than this from the Fixed_Jaw origin is a value in millimetres


def set_tool_point(point_F: tuple[float, float, float] | None, name: str = "cli_tool_point") -> None:
    """Use another touch point (m, in the Fixed_Jaw frame F), e.g. Phase C's jaw tip from its build notes."""
    global _TOOL
    if point_F is not None:
        point_F = tuple(float(v) for v in point_F)
        if len(point_F) != 3 or any(abs(v) > TOOL_POINT_MAX_M for v in point_F):
            raise SystemExit(f"--tool-point {point_F}: give x,y,z in metres in the Fixed_Jaw frame "
                             f"(each within {TOOL_POINT_MAX_M} m; millimetres are refused)")
    _TOOL = None if point_F is None else TouchTool(name, point_F, "--tool-point")


def _tool_doc(side: str) -> dict:
    t = _kin(side).tool
    return {"name": t.name, "point_F": [float(v) for v in t.point_F]}


def _check_input(doc: dict, path: Path, step: str, side: str | None = None) -> None:
    """Refuse a previous step's JSON that is of another step or arm, did not pass, or used another touch point."""
    if doc.get("step") != step:
        raise SystemExit(f"{path.name} is not a {step} step's output (step {doc.get('step')!r})")
    if side is not None and doc.get("arm") != side:
        raise SystemExit(f"{path.name} is the {doc.get('arm')} arm's grid, given for the {side} arm")
    if not doc.get("pass"):
        raise SystemExit(f"{path.name} did not pass: fix that step first (see its JSON) and run this one on the new output")
    tools = {side: doc["touch_tool"]} if side is not None else doc.get("touch_tool", {})
    for s, t in tools.items():
        now = _tool_doc(s)
        if not np.allclose(t["point_F"], now["point_F"], atol=1e-9, rtol=0.0):
            raise SystemExit(f"{path.name} was fitted with the touch point {t['point_F']} m ({t['name']}), this step runs with "
                             f"{now['point_F']} m ({now['name']}): pass the same --tool-point to every session step")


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


def _arm_mapping(mapping: list[dict], side: str) -> dict[str, dict]:
    """The six arm joints' entries of a profile mapping, by joint name."""
    by = {m["jointName"]: m for m in mapping}
    return {f"{side}_{j}": by[f"{side}_{j}"] for j in ARM_JOINTS}


def _same_arm_mapping(a: list[dict], b: list[dict], side: str, *, zero: bool = True) -> bool:
    """Same servos, signs and scales on the six arm joints (and, with zero=True, the same zeroOffsetTicks)."""
    ma, mb = _arm_mapping(a, side), _arm_mapping(b, side)
    keys = ("servoId", "sign", "ticksPerRadian") + (("zeroOffsetTicks",) if zero else ())
    return all(ma[n][k] == mb[n][k] for n in ma for k in keys)


def grid_step(arm: str, touches: Path | list[Path], out: Path, profile_path: Path | None = None, *,
              offset_rule: str = g.OFFSET_RULE) -> dict:
    """touches: the grid touch log, or several (a re-touch log after the first overrides it per label); every log
    must be captured through the same profile, which is the one the fit is made against (and --profile, if given).
    offset_rule: grid.OFFSET_RULES; the default is the rule decision 035 chose and the study's chain runs."""
    logs = [Path(touches)] if isinstance(touches, (str, Path)) else [Path(x) for x in touches]
    head = load_touches(logs[0])["header"]
    if head["arm"] != arm:
        raise SystemExit(f"{logs[0].name} was captured with the {head['arm']} arm, not the {arm}")
    decode = head["profile"]["joints"]  # the grid fit is made against the profile the touches were decoded with
    prof = None
    if profile_path is not None:
        prof = json.loads(profile_path.read_text())
        if not _same_arm_mapping(mapping_from_profile(prof), decode, arm):
            raise SystemExit(f"{logs[0].name} was captured with another profile than {profile_path.name} "
                             "(different zeroOffsetTicks, servos or signs): pass the profile the grid touches were captured with")
    t = {"q": _readings(arm, logs, decode, {"wizard": decode})}
    touches = logs[0] if len(logs) == 1 else Path("+".join(x.name for x in logs))
    missing = [lab for lab in g.GRID_LABELS if lab not in t["q"]]
    if missing:
        raise SystemExit(f"grid touches missing: {missing}")
    q = np.array([t["q"][lab] for lab in g.GRID_LABELS])
    kin = _kin(arm)
    o = g.grid_outcome(kin, q, offset_rule)  # the one rule, shared with the study (decision 035)
    zeroed, fit, need, offsets = o.zeroed, o.fit, o.needs_offsets, o.offsets_rad
    ident = g.identifiability(kin, q + fit.offsets_rad, fit.T_base_S)
    res = {"step": "grid", "arm": arm, "touches": touches.name, "touch_tool": _tool_doc(arm),
           "as_zeroed": {"errors_mm": (zeroed.errors_m * 1e3).tolist(),
           "max_mm": zeroed.max_error_m * 1e3}, "needs_offsets": need, "bar_mm": g.ERROR_BAR_M * 1e3,
           "fit": {"offsets_deg": dict(zip(ARM_JOINTS, np.degrees(fit.offsets_rad).tolist())),
                   "std_deg": dict(zip(ARM_JOINTS, np.degrees(fit.offsets_std_rad).tolist())),
                   "errors_mm": (fit.errors_m * 1e3).tolist(), "max_mm": fit.max_error_m * 1e3,
                   "sheet_pose_base": {"x_mm": fit.T_base_S[0, 3] * 1e3, "y_mm": fit.T_base_S[1, 3] * 1e3,
                                       "yaw_deg": math.degrees(fr.yaw_of(fit.T_base_S[:3, :3]))}},
           "offset_rule": o.rule, "offsets_applied": o.applied, "applied_offsets_rad": offsets.tolist(),
           "after_max_mm": o.max_error_m * 1e3,  # the worst cross with the applied offsets: the step's bar
           "identifiability": {k: v["class"] for k, v in ident["parameters"].items()},
           "pass": o.passed}
    # Later steps decode raw ticks with this mapping and add applied_offsets_rad, whichever profile their touch
    # logs were captured with (the wizard's or <arm>.grid.profile.json): the offsets are applied exactly once.
    res["decode_mapping"] = decode
    res["known_mappings"] = {"wizard": decode}
    if prof is not None and o.passed:  # a failed grid writes no profile (and the shared step refuses its JSON)
        newp = _profile_with_offsets(prof, arm, offsets, f"E3 grid offsets {touches.name}")
        res["profile_out"] = f"{arm}.grid.profile.json"
        res["known_mappings"]["grid"] = mapping_from_profile(newp)
        _write(out / res["profile_out"], newp)
    _write(out / f"grid-{arm}.json", res)
    return res


def _readings(arm: str, logs, decode: list[dict], known: dict[str, list[dict]], *, retouched: set | None = None) -> dict[str, np.ndarray]:
    """{label: q (6,)} from touch logs (later logs override earlier ones per label), decoded with `decode`.

    retouched (optional): filled with the labels found in more than one log (touched again).

    Each log's header must name `arm` and a profile this session knows (`known`: the wizard's, the grid's, the
    calibrated one): the raw ticks are decoded with the grid fit's own mapping regardless, so a log captured
    through a profile that already holds the grid offsets is not corrected twice. An unknown profile means the
    zero calibration changed after the grid touches (for example the wizard was re-run): redo the grid step.
    """
    q: dict[str, np.ndarray] = {}
    for path in [logs] if isinstance(logs, (str, Path)) else logs:
        t = load_touches(path, mapping=decode)
        head = t["header"]
        if head["arm"] != arm:
            raise SystemExit(f"{Path(path).name} was captured with the {head['arm']} arm, not the {arm}")
        hm = head["profile"]["joints"]
        if not _same_arm_mapping(hm, decode, arm, zero=False):
            raise SystemExit(f"{Path(path).name}: its profile maps other servos, signs or scales than the grid fit's")
        if not any(_same_arm_mapping(hm, m, arm) for m in known.values()):
            raise SystemExit(f"{Path(path).name} was captured with a profile this session did not write "
                             f"(known: {', '.join(known)}): the zero calibration changed after the grid touches; redo the grid step")
        if retouched is not None:
            retouched.update(lab for lab in t["q"] if lab in q)
        q.update(t["q"])
    return q


def _corrected_points(arm: str, q_by_label: dict, labels, offsets: np.ndarray):
    missing = [lab for lab in labels if lab not in q_by_label]
    if missing:
        raise SystemExit(f"{arm}: touches missing: {missing}")
    q = np.array([q_by_label[lab] for lab in labels]) + offsets
    return _kin(arm).points(q), q


def shared_step(touches: dict[str, Path | list[Path]], grids: dict[str, Path], out: Path) -> dict:
    gd = {s: json.loads(grids[s].read_text()) for s in ("left", "right")}
    for s in gd:
        _check_input(gd[s], grids[s], "grid", s)
    off = {s: np.array(gd[s]["applied_offsets_rad"]) for s in gd}
    readings = {s: _readings(s, touches[s], gd[s]["decode_mapping"], gd[s]["known_mappings"]) for s in gd}
    p = {s: _corrected_points(s, readings[s], ch.TOUCH_LABELS, off[s])[0] for s in ("left", "right")}
    reg = shared.base_to_base(p["left"], p["right"])
    t0 = {s: shared.arm_to_sheet(p[s]) for s in ("left", "right")}
    zone = shared.zone_frame(t0["left"].transform, t0["right"].transform)
    res = shared.check(reg, zone)
    pan = shared.pan_corrections(zone)
    known = {s: dict(gd[s]["known_mappings"]) for s in gd}
    doc = {"step": "shared", "check": res, "T_L_R": reg.transform.tolist(), "T_W_S0": zone["T_W_S0"].tolist(),
           "T_W_base": {s: zone["arms"][s]["T_W_base"].tolist() for s in zone["arms"]},
           "arm_to_sheet_rms_mm": {s: t0[s].rms * 1e3 for s in t0},
           "pan_correction_deg": {s: math.degrees(v) for s, v in pan.items()},
           "grid_offsets_rad": {s: off[s].tolist() for s in off}, "touch_tool": {s: gd[s]["touch_tool"] for s in gd},
           "offsets_rad": {s: (off[s] + np.r_[pan[s], np.zeros(5)]).tolist() for s in off},
           "decode_mapping": {s: gd[s]["decode_mapping"] for s in gd}, "known_mappings": known, "pass": res["pass"]}
    # The profile Simulo uses (grid offsets plus the pan correction) is written only when the step passes: a
    # failed shared step leaves no profile that could be imported by mistake.
    for s in ("left", "right") if res["pass"] else ():
        grid_prof = grids[s].parent / f"{s}.grid.profile.json"
        if grid_prof.exists():
            prof = json.loads(grid_prof.read_text())
            name = f"{s}_{ARM_JOINTS[0]}"
            j = next(x for x in prof["joints"] if x["jointName"] == name)
            j["zeroOffsetTicks"] = offsets_to_zero_ticks(prof, [name], [pan[s]])[name]
            doc.setdefault("profiles_out", {})[s] = f"{s}.calibrated.profile.json"
            known[s]["calibrated"] = mapping_from_profile(prof)
            _write(out / f"{s}.calibrated.profile.json", prof)
    _write(out / "shared.json", doc)
    return doc


def camera_step(intrinsics: Path, images: list[Path], shared_json: Path, touches: dict[str, Path | list[Path]], out: Path,
                *, fit_hook=None) -> dict:
    """Camera extrinsics in W and spec E3's cross-check, at R0 (C1..C4, both arms) and away from it (R1..R4).

    touches: per arm, every touch log of the session's check touches (the step-2 board log and the logs taken
    at R1..R4; later logs override earlier ones per label). fit_hook (tests only) may replace the fitted camera.
    """
    import cv2

    if len(images) != len(ch.PLACEMENTS_W):
        raise SystemExit(f"need {len(ch.PLACEMENTS_W)} images, R0 first, then R1..R4; got {len(images)}")
    sh = json.loads(shared_json.read_text())
    _check_input(sh, shared_json, "shared")
    kj = json.loads(intrinsics.read_text())
    k = np.array([[kj["fx"], 0.0, kj["cx"]], [0.0, kj["fy"], kj["cy"]], [0.0, 0.0, 1.0]])
    dets = [ch.detect(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in images]
    if any(len(d.ids) < 6 for d in dets):
        raise SystemExit(f"board not found in every image: corners {[len(d.ids) for d in dets]}")
    fit = ch.fit_camera(dets, k)
    t_s0_c = fit.T_S0_C if fit_hook is None else fit_hook(fit.T_S0_C)
    t_w_c = np.array(sh["T_W_S0"]) @ t_s0_c
    again: dict[str, set] = {s: set() for s in ("left", "right")}
    readings = {s: _readings(s, touches[s], sh["decode_mapping"][s], sh["known_mappings"][s], retouched=again[s])
                for s in ("left", "right")}
    far_needed = [lab for kk in ch.FAR_CHECK_ARM for lab in ch.far_labels(kk)]
    missing = [lab for lab in far_needed if not any(lab in readings[s] for s in readings)]
    if missing:
        raise SystemExit(f"check touches away from R0 missing: {missing} (step 3: the nearer arm touches C1 and C4 at R1..R4)")
    per_arm, r0, far, names = {}, [], [], {"r0": [], "far": []}
    for s in ("left", "right"):
        labels = list(ch.CHECK_LABELS) + [lab for lab in far_needed if lab in readings[s]]
        # The measured base (shared step) with the grid's offsets: the frame the shared step measured it in.
        pts, _ = _corrected_points(s, readings[s], labels, np.array(sh["grid_offsets_rad"][s]))
        pts_w = fr.apply(np.array(sh["T_W_base"][s]), pts)
        try:
            uv = ch.check_pixels(dets, labels)
        except ValueError as e:
            raise SystemExit(str(e))
        r = ch.cross_check(uv, pts_w, k, t_w_c)
        per_arm[s] = dict(zip(labels, (r * 1e3).tolist()))
        for lab, v in zip(labels, r):
            part = "r0" if lab.startswith("C") else "far"
            (r0 if part == "r0" else far).append(v)
            names[part].append(f"{s} {lab}")
    idx = {part: [i for i, n in enumerate(names[part]) if n.split(" ", 1)[1] in again[n.split(" ", 1)[0]]] for part in names}
    check = ch.camera_check(np.array(r0), np.array(far), retouched_r0=idx["r0"], retouched_far=idx["far"])
    check["retouched_labels"] = {part: [names[part][i] for i in idx[part]] for part in idx}
    check["retouch_labels"] = [names["r0"][i] for i in check["r0"]["retouch"]] + [names["far"][i] for i in check["far"]["retouch"]]
    doc = {"step": "camera", "T_W_C": t_w_c.tolist(), "T_S0_C": t_s0_c.tolist(), "reprojection_rms_px": fit.reproj_rms_px,
           "plane_residual_max_mm": fit.plane_max_m * 1e3, "corners_per_image": fit.n_corners,
           "placements_S0": [[float(t[0, 3]), float(t[1, 3]), math.degrees(fr.yaw_of(t[:3, :3]))] for t in fit.placements_S0],
           "cross_check_mm": per_arm, "cross_check": check, "bar_mm": ch.RESIDUAL_BAR_M * 1e3, "retouch_mm": ch.RETOUCH_M * 1e3,
           "verdict": check["verdict"], "pass": check["pass"], "camera_height_m": float(t_w_c[2, 3])}
    _write(out / "camera.json", doc)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("grid")
    a1.add_argument("--arm", choices=("left", "right"), required=True)
    a1.add_argument("--touches", nargs="+", required=True, help="grid touch log(s); a later log (a re-touch) overrides an earlier one per label")
    a1.add_argument("--profile")
    a1.add_argument("--offset-rule", choices=g.OFFSET_RULES, default=g.OFFSET_RULE,
                    help="always: apply the fitted offsets (decision 035, the default); over_bar: only when a cross is over 5 mm as zeroed")
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("shared")
    for s in ("left", "right"):
        a2.add_argument(f"--touches-{s}", nargs="+", required=True,
                        help="board touch log(s) of this arm; a later log (a re-touch) overrides an earlier one per label")
        a2.add_argument(f"--grid-{s}", required=True)
    a2.add_argument("--out", required=True)
    a3 = sub.add_parser("camera")
    a3.add_argument("--intrinsics", required=True, help="JSON {fx, fy, cx, cy} of the rectified left image")
    a3.add_argument("--images", nargs="+", required=True, help="R0, R1, R2, R3, R4 in this order")
    a3.add_argument("--shared", required=True)
    for s in ("left", "right"):
        a3.add_argument(f"--touches-{s}", nargs="+", required=True,
                        help="this arm's check-touch logs: the step-2 board log and the logs taken at R1..R4 (and any re-touch)")
    a3.add_argument("--out", required=True)
    for p in (a1, a2, a3):
        p.add_argument("--tool-point", help="touch point x,y,z (m) in the Fixed_Jaw frame, written --tool-point=x,y,z (a leading minus "
                       "would read as an option); default: the stock jaws' (model value)")
    a = ap.parse_args(argv)
    if a.tool_point:
        try:
            tp = tuple(float(v) for v in a.tool_point.split(","))
        except ValueError:
            raise SystemExit(f"--tool-point {a.tool_point!r}: give x,y,z in metres") from None
    set_tool_point(tp if a.tool_point else None)
    out = Path(a.out)
    if a.cmd == "grid":
        r = grid_step(a.arm, [Path(x) for x in a.touches], out, Path(a.profile) if a.profile else None, offset_rule=a.offset_rule)
        print(f"grid {a.arm}: as-zeroed max {r['as_zeroed']['max_mm']:.1f} mm ({'over' if r['needs_offsets'] else 'within'} the 5 mm bar), "
              f"offsets {'applied' if r['offsets_applied'] else 'not applied'} ({r['offset_rule']}), "
              f"after {r['after_max_mm']:.1f} mm: " + ("PASS" if r["pass"] else "FAIL; no grid profile written"))
    elif a.cmd == "shared":
        r = shared_step({"left": [Path(x) for x in a.touches_left], "right": [Path(x) for x in a.touches_right]},
                        {"left": Path(a.grid_left), "right": Path(a.grid_right)}, out)
        c = r["check"]
        print(f"shared: residual {c['rms_mm']:.2f} mm, separation {c['separation_error_mm']:+.1f} mm, pan corrections "
              f"{r['pan_correction_deg']['left']:+.2f} / {r['pan_correction_deg']['right']:+.2f} deg: "
              + ("PASS" if r["pass"] else f"FAIL ({', '.join(c['failed'])}); no calibrated profile written"))
    else:
        r = camera_step(Path(a.intrinsics), [Path(p) for p in a.images], Path(a.shared),
                        {"left": [Path(x) for x in a.touches_left], "right": [Path(x) for x in a.touches_right]}, out)
        c = r["cross_check"]
        print(f"camera: reprojection {r['reprojection_rms_px']:.2f} px, cross-check at R0 {c['r0']['rms_mm']:.2f} mm RMS "
              f"(max {c['r0']['max_mm']:.2f}), away from R0 {c['far']['rms_mm']:.2f} mm RMS (max {c['far']['max_mm']:.2f}): "
              + (r["verdict"] if r["verdict"] != "RETOUCH" else f"RETOUCH {', '.join(c['retouch_labels'])}"))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
