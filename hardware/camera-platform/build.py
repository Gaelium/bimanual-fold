"""Rebuild everything of the camera stand (decision 032) from its parametric sources.

    .venv/bin/python hardware/camera-platform/build.py            # CAD exports, parts.json, renders, turntable, BOM
    .venv/bin/python hardware/camera-platform/build.py --no-media # skip the renders and the turntable clip

Writes (all under hardware/camera-platform/ unless noted):
- step/<printed part>.step (in place, zone frame, mm) and step/stand_assembly.step (every solid in place);
- stl/<printed part>.stl in print orientation (on the bed, z up, mm);
- results/parts.json: each printed part's volume, centroid, size, print box, filament estimate, the cut list;
- renders/*.png and media/clips/camera-platform-turntable.mp4 (Git LFS; the raw copy goes to
  .agent/media/camera-platform/);
- bom.csv.
Then run checks.py for the analyses and the registry line. Run both under .agent/bin/heavylock.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1]))  # the repo root: training.*, tools.*

import numpy as np  # noqa: E402

from stand import geometry as G  # noqa: E402
from stand import params as P  # noqa: E402
from stand import parts_dims as D  # noqa: E402

STEP_DIR, STL_DIR, RENDER_DIR, RESULTS_DIR = HERE / "step", HERE / "stl", HERE / "renders", HERE / "results"
BOM = HERE / "bom.csv"
TURNTABLE = P.REPO / "media" / "clips" / "camera-platform-turntable.mp4"
from tools.robot_sim import _main_checkout_root  # noqa: E402

MAIN_PARENT = (_main_checkout_root(P.REPO) or P.REPO).parent
RAW_MEDIA = MAIN_PARENT / ".agent" / "media" / "camera-platform"
RAW_ROOT = MAIN_PARENT / "bimanual-fold-raw"
STL_TOL_MM, STL_ANG = 0.05, 0.2

COLOURS = {"metal": (0.62, 0.64, 0.68, 1.0), "boom": (0.55, 0.57, 0.62, 1.0), "gusset": (0.30, 0.55, 0.80, 1.0),
           "saddle": (0.93, 0.55, 0.20, 1.0), "adapter": (0.35, 0.68, 0.50, 1.0), "cradle": (0.80, 0.35, 0.35, 1.0),
           "camera": (0.12, 0.12, 0.13, 1.0), "ball": (0.85, 0.85, 0.88, 1.0), "magnet": (0.55, 0.55, 0.58, 1.0),
           "key": (0.95, 0.80, 0.30, 1.0)}


def colour_of(name: str) -> tuple:
    for k in ("gusset", "saddle", "cradle", "camera", "magnet"):
        if k in name:
            return COLOURS[k]
    if name.startswith("adapter"):
        return COLOURS["adapter"]
    if name.startswith("ball"):
        return COLOURS["ball"]
    if name == "zed_mini":
        return COLOURS["camera"]
    if name == "boom":
        return COLOURS["boom"]
    if name == "slot_key":
        return COLOURS["key"]
    return COLOURS["metal"]


def cut_list(bought: dict) -> list[dict]:
    """Every metal piece: its length (the diagonals' longest edge after the saw cuts) and the stock it comes from."""
    out = []
    for m in G.members():
        if m.kind == "diagonal":
            v, _ = bought[m.name].tessellate(0.5, 0.5)
            pts = np.array([[p.X, p.Y, p.Z] for p in v]) / 1000.0
            ax = m.axes()[0]
            s = pts @ ax
            L = float(s.max() - s.min())
        else:
            L = m.length
        stock, src = P.STOCK[m.stock]
        cut = L < stock - 1e-6
        fits = (L <= stock - P.SAW_KERF_MARGIN) if cut else abs(L - stock) <= 1e-6
        out.append({"member": m.name, "profile": m.profile, "length_mm": round(L * 1000, 1), "stock": m.stock,
                    "stock_mm": round(stock * 1000), "cut": cut, "fits": bool(fits), "source": src})
    return out


def export_cad() -> dict:
    from build123d import Compound, export_step, export_stl

    from stand import parts as PT

    for d in (STEP_DIR, STL_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for old in list(STEP_DIR.glob("*.step")) + list(STL_DIR.glob("*.stl")):
        old.unlink()
    printed = PT.printed_parts()
    bought = PT.bought_solids()
    info: dict = {"printed": {}, "groups": {}}
    for p in printed:
        export_step(p.solid, str(STEP_DIR / f"{p.name}.step"))
        pr = PT.to_print(p)
        export_stl(pr, str(STL_DIR / f"{p.name}.stl"), tolerance=STL_TOL_MM, angular_tolerance=STL_ANG)
        bb, pb = p.solid.bounding_box(), pr.bounding_box()
        c = p.solid.center()
        vol = p.solid.volume * 1e-9
        info["printed"][p.name] = {
            "qty": p.qty, "volume_m3": vol, "centroid_m": [c.X / 1000, c.Y / 1000, c.Z / 1000],
            "size_m": [bb.size.X / 1000, bb.size.Y / 1000, bb.size.Z / 1000],
            "print_box_mm": [round(pb.size.X, 1), round(pb.size.Y, 1), round(pb.size.Z, 1)],
            "filament_g_each": round(vol * 1e6 * P.PETG_DENSITY_G_CM3 * _fill(), 1), "print_up_in_place": list(p.print_up),
            "print_transform": PT.print_transform(p).round(6).tolist(), "bridges_mm": [list(map(list, b)) for b in p.bridges],
            "note": p.note}
    for grp, names in (("adapter", ["adapter_plate", "adapter_cheek_left", "adapter_cheek_right"]), ("cradle", ["cradle"])):
        vols = [info["printed"][n]["volume_m3"] for n in names]
        cents = np.array([info["printed"][n]["centroid_m"] for n in names])
        lo = np.min([np.asarray(info["printed"][n]["centroid_m"]) - np.asarray(info["printed"][n]["size_m"]) / 2 for n in names], 0)
        hi = np.max([np.asarray(info["printed"][n]["centroid_m"]) + np.asarray(info["printed"][n]["size_m"]) / 2 for n in names], 0)
        V = float(sum(vols))
        info["groups"][grp] = {"volume_m3": V, "centroid_m": (np.asarray(vols) @ cents / V).tolist(), "size_m": (hi - lo).tolist()}
    allsolids = [p.solid for p in printed if p.name != "slot_key"] + list(bought.values())
    export_step(Compound(allsolids), str(STEP_DIR / "stand_assembly.step"))
    info["cut_list"] = cut_list(bought)
    info["fasteners"] = D.fastener_counts()
    info["fill_prior"] = _fill()
    # the stand as boxes (zone frame, m): a drop-in for decision 008's keep-out boxes, e.g. a rig variant's collision
    # geometry, without editing models/rig (diagonals uncut, conservative)
    boxes = [{"name": b.name, "centre_m": [round(float(v), 5) for v in b.centre], "half_size_m": [round(float(v), 5) for v in b.half],
              "R_world_from_box": [[round(float(v), 6) for v in r] for r in np.asarray(b.R)]} for b in G.all_boxes()]
    (RESULTS_DIR / "stand_boxes.json").write_text(json.dumps({"frame": "zone (decision 008)", "boxes": boxes}, indent=1) + "\n")
    # structure.py reads the two groups at the top level
    (RESULTS_DIR / "parts.json").write_text(json.dumps(_round({**info, **info["groups"]}), indent=1) + "\n")
    return {"printed": printed, "bought": bought, "info": info}


def _fill() -> float:
    from stand import structure as S

    return S.PRINT_FILL


def _round(x, nd: int = 6):
    if isinstance(x, float):
        return round(x, nd + 3) if abs(x) < 1e-3 else round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def renders(cad: dict) -> list[str]:
    from stand import render as R

    printed, bought = cad["printed"], cad["bought"]
    items = [R.mesh_of(p.solid, p.name, colour_of(p.name)) for p in printed if p.name != "slot_key"]
    items += [R.mesh_of(s, n, colour_of(n)) for n, s in bought.items()]
    out = []
    model = R.scene(items)
    views = {
        "stand_iso": (R.View(-130, -18, 2.3, (0.0, 0.42, 0.55)), "camera stand (decision 032): 2020 braced tower, 2040 boom, printed PETG joints"),
        "stand_side": (R.View(180, -2, 2.2, (0.0, 0.42, 0.55)), "side view: boom over the shirt, camera at 0.94 m"),
        "camera_end": (R.View(-140, -12, 0.42, (-0.005, 0.01, 1.0)), "camera end: adapter, three-groove kinematic mount, cradle, ZED Mini"),
        "tower_joints": (R.View(-60, -15, 0.75, (0.0, 0.71, 0.9)), "tower top: gussets, diagonals' upper ends, boom saddles"),
        "tower_base": (R.View(-50, -25, 0.75, (0.0, 0.71, 0.1)), "tower base: base rails on the table, corner gussets"),
    }
    for name, (v, cap) in views.items():
        R.save_png(R.render(model, v, (1280, 960)), RENDER_DIR / f"{name}.png", cap)
        out.append(name)
        MEDIA_CAPTIONS[f"{name}.png"] = ("native MuJoCo render, free camera", cap + " (1280x960 still)")
    # exploded camera end: cradle (+ camera, balls) down 40 mm, cheeks out
    ex = []
    lay_balls = {f"ball_{k}" for k in range(3)}
    for p in printed:
        if p.name in ("cradle",):
            ex.append(R.mesh_of(p.solid, p.name, colour_of(p.name), offset=(0, 0, -0.04)))
        elif p.name.startswith("adapter_cheek"):
            s = -1 if "left" in p.name else 1
            ex.append(R.mesh_of(p.solid, p.name, colour_of(p.name), offset=(s * 0.04, 0, 0.02)))
        elif p.name == "adapter_plate":
            ex.append(R.mesh_of(p.solid, p.name, colour_of(p.name), offset=(0, 0, 0.0)))
    for n, s in bought.items():
        if n == "zed_mini" or n in lay_balls:
            ex.append(R.mesh_of(s, n, colour_of(n), offset=(0, 0, -0.04)))
        elif n.startswith("ball_") or n.startswith("magnet_"):
            ex.append(R.mesh_of(s, n, colour_of(n), offset=(0, 0, -0.012 if n.startswith("ball_") else 0.015)))
        elif n == "boom":
            ex.append(R.mesh_of(s, n, colour_of(n), offset=(0, 0, 0.02)))
    m2 = R.scene(ex, floor=False)
    R.save_png(R.render(m2, R.View(-150, -14, 0.5, (-0.005, 0.02, 0.99)), (1280, 960)), RENDER_DIR / "camera_end_exploded.png",
               "exploded: cradle balls (bottom) seat in the vee pairs (middle); magnets above the vees; cheeks clamp the boom")
    out.append("camera_end_exploded")
    # vee face from below
    R.save_png(R.render(m2, R.View(-90, 60, 0.35, (-0.005, 0.0, 0.97)), (1280, 960)), RENDER_DIR / "camera_end_below.png",
               "from below: the cradle's three balls and the adapter's three vee pairs (Maxwell coupling)")
    out.append("camera_end_below")
    # the stand in the rig, arms parked
    try:
        m3, d3 = R.rig_scene(items)
        R.save_png(R.render(m3, R.View(55, -24, 2.7, (0.0, 0.3, 0.45)), (1280, 960), d3), RENDER_DIR / "stand_in_rig.png",
                   "the stand in the rig (models/rig/rig.xml, placeholder removed in memory), arms at their park poses")
        out.append("stand_in_rig")
    except Exception as exc:  # the rig scene is context only
        print("rig render skipped:", exc)
    # printed parts in print orientation, one sheet
    from stand import parts as PT

    sheet = []
    xoff = 0.0
    for p in printed:
        if p.name.startswith("gusset") and not p.name.endswith(("L_lo_top", "F_hi_top", "L_hi_bottom")):
            continue
        if p.name.startswith("saddle") and p.name != "saddle_front_left":
            continue
        if p.name == "adapter_cheek_right":
            continue
        pr = PT.to_print(p)
        bb = pr.bounding_box()
        sheet.append(R.mesh_of(pr, p.name, colour_of(p.name), offset=(xoff - bb.min.X / 1000, -bb.center().Y / 1000, 0.0)))
        xoff += bb.size.X / 1000 + 0.02
    for it in sheet:  # centre the row on the floor
        it.offset = (it.offset[0] - xoff / 2, it.offset[1], it.offset[2])
    m4 = R.scene(sheet, floor=True)
    R.save_png(R.render(m4, R.View(-90, -55, 0.25 + xoff * 0.75, (0.0, 0.0, 0.0)), (1600, 900)), RENDER_DIR / "print_sheet.png",
               "printed parts in print orientation (on the bed, z up): gussets, key, saddle, adapter plate, cheek, cradle")
    out.append("print_sheet")
    # turntable
    n = R.turntable(model, R.View(-130, -15, 2.4, (0.0, 0.42, 0.55)), TURNTABLE, frames=180, fps=30.0, size=(960, 720),
                    caption="camera stand (decision 032), CAD turntable")
    RAW_MEDIA.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TURNTABLE, RAW_MEDIA / TURNTABLE.name)
    out.append(f"turntable ({n} frames)")
    return out


MEDIA_CAPTIONS: dict[str, tuple[str, str]] = {
    "camera_end_exploded.png": ("native MuJoCo render, free camera", "exploded camera end: cradle balls, vee pairs, magnets, cheeks (1280x960 still)"),
    "camera_end_below.png": ("native MuJoCo render, from below", "the cradle's three balls and the adapter's three vee pairs (1280x960 still)"),
    "stand_in_rig.png": ("native MuJoCo render, rig model", "the stand in the rig with the placeholder removed in memory, arms parked (1280x960 still)"),
    "print_sheet.png": ("native MuJoCo render, free camera", "printed parts in print orientation (1600x900 still)"),
    "camera-platform-turntable.mp4": ("native MuJoCo render, turntable", "camera stand CAD turntable, 360 deg in 6 s (960x720, 30 fps, H.264)"),
}

BOM_HEADER = ["item", "kind", "qty", "unit", "vendor", "part_no", "link", "price", "currency", "price_per", "fetched",
              "cost", "filament_g", "notes"]


def _stock_note(src: dict) -> str:
    """The stock status the fetched vendor page gave, when it was not in stock."""
    return "; back order on the fetch date" if "back order" in src["values"] else ""


def sale_of(src: dict) -> tuple[float, str] | None:
    """(regular price, last day of the sale) when the fetched vendor page showed a sale price: WooCommerce's
    'Original price was: $X' and the offer data's end date, as recorded in the SOURCES values (review round 4)."""
    m = re.search(r"Original price was: \$(\d+\.\d{2})", src["values"])
    if not m:
        return None
    until = re.search(r"sale price valid through (\d{4}-\d{2}-\d{2})", src["values"])
    return float(m.group(1)), until.group(1) if until else "an unstated date"


def _sale_note(src: dict, qty: int, per: str) -> str:
    """The sale on the row's fetched page, its regular price and the row's cost at that price."""
    sale = sale_of(src)
    if sale is None:
        return ""
    regular, until = sale
    cost = f", {qty * regular:.2f} for {qty}" if qty > 1 else ""
    return f"; sale price on the fetch date, until {until} by the page's offer data (regular CAD {regular:.2f} {per}{cost})"


def bom_totals(rows: list[dict]) -> dict:
    """The priced total (checks.bom_check's rule: kind 'bought', priced, CAD) at the fetched prices and at the
    regular prices of the rows that were on sale on the fetch date."""
    by_url = {s["url"]: s for s in P.SOURCES.values() if "url" in s}
    fetched = regular = 0.0
    for r in rows:
        if r["kind"] != "bought" or r["price"] in ("", None) or r["currency"] != "CAD":
            continue
        fetched += float(r["cost"])
        sale = sale_of(by_url[r["link"]]) if r["link"] in by_url else None
        regular += r["qty"] * sale[0] if sale else float(r["cost"])
    return {"fetched_cad": round(fetched, 2), "regular_cad": round(regular, 2)}


def bom_rows(info: dict) -> list[list]:
    S = P.SOURCES
    cuts = info["cut_list"]
    need = {}
    for c in cuts:
        need[c["stock"]] = need.get(c["stock"], 0) + 1
    rows = []
    stock_rows = {"2020x1000": ("EXT-007", 17.10), "2020x330": ("EXT-006", 5.50), "2020x200": ("EXT-005", 5.25),
                  "2040x1060": ("EXT-104", 35.15)}
    for k, (sku, price) in stock_rows.items():
        src = S[P.STOCK[k][1]]
        pieces = [c for c in cuts if c["stock"] == k]
        note = "; ".join(f"{c['member']} {c['length_mm']} mm" + (" (cut)" if c["cut"] else "") for c in pieces)
        note += _stock_note(src) + _sale_note(src, need[k], "each")
        rows.append([src["what"].split(", ", 1)[1], "bought", need[k], "pcs", "BC Robotics", sku, src["url"], price, "CAD",
                     "each", src["fetched"], round(need[k] * price, 2), "", note])
    fc = info["fasteners"]
    n_set = max(math.ceil(fc["M3x10"] / 20), math.ceil(fc["M3x12"] / 20), math.ceil(fc["M3x16"] / 20))
    s = S["bc_m3_set"]
    spare = 20 * n_set - fc["M3x10"]
    set_sale = sale_of(s)
    one_more = "CAD 11.50" + (f" at the sale price, {set_sale[0]:.2f} regular" if set_sale else "")
    rows.append(["M3 Screw Set - 340 pieces (A2-70, 20 each of 5-20 mm, 160 nuts)", "bought", n_set, "sets", "BC Robotics",
                 "KIT-055", s["url"], 11.50, "CAD", "set", s["fetched"], round(n_set * 11.50, 2), "",
                 f"uses M3x10 x {fc['M3x10']} (gussets), M3x12 x {fc['M3x12']} (saddles, cheeks), M3x16 x {fc['M3x16']} "
                 f"(vee plate to cheeks); the 10 mm length sets the count and leaves {spare} spare M3x10"
                 + (f" (one more set, {one_more}, gives {spare + 20})" if spare < 20 else "")
                 + "; its nuts ('6mm diameter', across flats or corners not said) are not used in the printed pockets"
                 + _stock_note(s) + _sale_note(s, n_set, "a set")])
    s = S[P.M3_NUT_SOURCE]
    n_nut = math.ceil(fc["M3 nuts"] / 20)
    rows.append(["M3 Nut - 20 Pack", "bought", n_nut, "packs", "BC Robotics", "KIT-051", s["url"], 1.00, "CAD", "pack",
                 s["fetched"], round(n_nut * 1.00, 2), "",
                 f"{fc['M3 nuts']} nuts, one in each slot key ({fc['slot_keys']}) and cheek nut slot ({fc['M3x16']}); "
                 f"{20 * n_nut - fc['M3 nuts']} spare. Page: '5.5mm in diameter and 2.5mm thick', read as across flats "
                 f"(DIN 934's M3 spanner size); the pockets are sized for it ({P.KEY_NUT_POCKET_AF_MM:.1f} mm across flats, "
                 f"{P.KEY_NUT_POCKET_DEPTH_MM:.1f} mm deep; cheek slots {P.CHEEK_NUT_SLOT_W_MM:.1f} x "
                 f"{P.CHEEK_NUT_SLOT_H_MM:.1f} mm)" + _sale_note(s, n_nut, "a pack")])
    s = S["bc_m2_set"]
    rows.append(["M2 x 10mm Socket Cap Screw Set (10 screws + 10 nuts, stainless)", "bought", 1, "sets", "BC Robotics", "KIT-049",
                 s["url"], 1.95, "CAD", "set", s["fetched"], 1.95, "",
                 "2 hold the ZED Mini by its top-face M2 holes through the 8 mm cradle wall: 2.0 mm of thread in the camera "
                 "(datasheet max 2.3 mm)" + _sale_note(s, 1, "a set")])
    s = S["bc_magnet"]
    rows.append(["10mm x 5mm Neodymium Rare Earth Magnet (N52)", "bought", 3, "pcs", "BC Robotics", "MAG-001", s["url"], 3.95, "CAD",
                 "each", s["fetched"], 11.85, "", "preload of the kinematic mount, one above each vee; pull force not published (UNVERIFIED)"
                 + _stock_note(s) + _sale_note(s, 3, "each")])
    rows.append(["Chrome steel balls, 1/4 in (6.35 mm), grade 25 or better", "bought", 9, "pcs", "UNVERIFIED", "", "", "", "",
                 "", P.FETCHED, "", "", "3 in the cradle, 6 as the vee pairs; price UNVERIFIED: every vendor tried refused an automated "
                 "read or had no price (" + ", ".join(P.BALL_VENDORS_TRIED) + ")"])
    s = S["bc_ties"]
    rows.append(["4\" white cable ties, 100 pack", "bought", 1, "packs", "BC Robotics", "OTH-041", s["url"], 0.75, "CAD", "pack",
                 s["fetched"], 0.75, "", "USB strain relief at the cradle, service loop at the adapter, safety tether, cable along the boom"
                 + _sale_note(s, 1, "a pack")])
    rows.append(["Epoxy or cyanoacrylate glue, small tube", "bought or on hand", 1, "pcs", "UNVERIFIED", "", "", "", "", "",
                 P.FETCHED, "", "", "glues the nine balls into their sockets and the three magnets; price UNVERIFIED (not fetched)"])
    rows.append(["USB 3.0 Type-C to Type-A cable (4 m, in the ZED Mini box)", "included", 1, "pcs", "Stereolabs", "", S["zed_store"]["url"],
                 0, "USD", "", S["zed_store"]["fetched"], 0, "", "the store page lists a 4 m and a 1.5 m cable in the box; nothing to buy"])
    s = S["bc_feet"]
    rows.append(["Adhesive rubber feet (4)", "bought, only for the weighted-base fallback", 1, "packs", "BC Robotics", "ACC-004",
                 s["url"], 1.00, "CAD", "pack", s["fetched"], 1.00, "", "not needed when the base is clamped (the recommendation)" + _sale_note(s, 1, "a pack")])
    rows.append(["Clamps for the base (two, over the base side rails to the table edge)", "bought or borrowed", 2, "pcs", "UNVERIFIED",
                 "", "", "", "", "", P.FETCHED, "", "", "any F- or C-clamp reaching from the table edge over a 20 mm rail; one on each "
                 "base side rail between its two bottom gussets (y 0.65-0.765 m in the zone frame), not at the rails' front "
                 "ends, toward the arms (README, section 2); price UNVERIFIED (no fetchable vendor page); whether the table "
                 "edge is within reach is UNVERIFIED (real table size)"])
    for name, d in info["printed"].items():
        rows.append([name, "printed (PETG)", d["qty"], "pcs", "", "", "", "", "", "", "", "", round(d["filament_g_each"] * d["qty"], 1),
                     d["note"]])
    return rows


def write_bom(info: dict) -> Path:
    with BOM.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(BOM_HEADER)
        w.writerows(bom_rows(info))
    return BOM


def motions_check(workers: int, log) -> tuple[dict, list]:
    """Decision 006's exact distance code on every verified fold motion of the placement run (motions.py), with the
    stand's boxes as the platform boxes, both arms parked at models/rig/park_poses.json."""
    from stand import clearance as CL
    from training.studies.camera import motions as mo

    pl = json.loads((P.REPO / "models" / "rig" / "placement.json").read_text())
    park = json.loads((P.REPO / "models" / "rig" / "park_poses.json").read_text())
    park_q = {s: np.asarray(a["q_rad"], float) for s, a in park["arms"].items()}
    run_dir = None
    for d in (P.REPO / "runs" / pl["run_id"], RAW_ROOT / "runs" / pl["run_id"]):
        if (d / "verify_raw.json").exists():
            run_dir = d
            break
    if run_dir is None:
        raise SystemExit(f"runs/{pl['run_id']}/verify_raw.json not found in the checkout or in the raw folder")
    boxes = CL.motion_boxes()
    t = time.time()
    motions = mo.run(run_dir, pl, park_q, boxes, workers)
    out = mo.summarize(motions)
    out.update({"placement_run": pl["run_id"], "boxes": len(boxes), "workers": workers, "wall_s": round(time.time() - t, 1),
                "required_clearance_m": mo.PLATFORM_CLEARANCE_M,
                "min_platform_clearance_note": "exact below 0.05 m, a lower bound above it (motions.platform_distance)"})
    print(json.dumps({k: out[k] for k in ("motions", "clear", "platform_violations", "min_platform_clearance_m", "wall_s")}), file=log)
    return out, motions


def record(args, cad: dict, started, rec: dict, lock: dict, power_start, wall_s: float, result: dict, motions_raw, media) -> str:
    import datetime as dt  # noqa: F401
    import hashlib

    run_id = started.strftime("%Y%m%d-%H%M%S") + "-C-camera-platform"
    out = P.REPO / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "checks.json").write_text(json.dumps(result, indent=1) + "\n")
    if motions_raw is not None:
        (out / "motions.json").write_text(json.dumps(motions_raw, default=float) + "\n")
    cfg = {"params_sha256": hashlib.sha256((HERE / "stand" / "params.py").read_bytes()).hexdigest(),
           "geometry_sha256": hashlib.sha256((HERE / "stand" / "geometry.py").read_bytes()).hexdigest(),
           "parts_dims_sha256": hashlib.sha256((HERE / "stand" / "parts_dims.py").read_bytes()).hexdigest(),
           "structure_sha256": hashlib.sha256((HERE / "stand" / "structure.py").read_bytes()).hexdigest(),
           "frame_sha256": hashlib.sha256((HERE / "stand" / "frame.py").read_bytes()).hexdigest(),
           "camera_json_sha256": hashlib.sha256(P.CAMERA_JSON.read_bytes()).hexdigest(),
           "placement_json_sha256": hashlib.sha256((P.REPO / "models" / "rig" / "placement.json").read_bytes()).hexdigest(),
           "park_poses_sha256": hashlib.sha256((P.REPO / "models" / "rig" / "park_poses.json").read_bytes()).hexdigest(),
           "workers": args.workers, "motions": not args.skip_motions, "image_error_trials": 2000, "image_error_seed": 0,
           "build123d": __import__("build123d").__version__, "numpy": np.__version__}
    st = result["structure"]
    mo_ = result.get("motions") or {}
    metrics = {
        "first_mode_hz_rigid_joints": st["rigid_joints"]["modes_hz"][0],
        "first_mode_hz_k1000": st["k1000"]["modes_hz"][0],
        "first_mode_hz_k100": st["joint_sensitivity"][-1]["modes_hz"][0],
        "gravity_sag_mm": st["rigid_joints"]["gravity"]["camera_translation_mm"],
        "px_per_1ms2_x_rigid": st["rigid_joints"]["per_1ms2_table_accel"]["x"]["image_shift_max_px"],
        "px_per_1N_x_rigid": st["rigid_joints"]["per_1N_at_camera"]["x"]["image_shift_max_px"],
        "px_per_1N_x_k1000": st["k1000"]["per_1N_at_camera"]["x"]["image_shift_max_px"],
        "stiffness_x_n_per_mm_rigid": st["rigid_joints"]["per_1N_at_camera"]["x"]["stiffness_n_per_mm"],
        "joint_grid_rows": st["sway_range"]["all"]["rows"],
        "first_mode_hz_range_joint_grid": st["sway_range"]["all"]["first_mode_hz"],
        "px_per_1ms2_x_range_joint_grid": st["sway_range"]["all"]["accel_x_px"],
        "px_per_1N_x_range_joint_grid": st["sway_range"]["all"]["force_x_px"],
        "first_mode_hz_range_al_saddles": st["sway_range"]["al2020"]["first_mode_hz"],
        "h1_bar_hz": st["h1"]["bar_hz"],
        "joint_translation_estimate_n_per_m": st["joint_translation_estimate"]["k_n_per_m"],
        "back_saddles_tension_n": -st["boom_statics"]["back_rail_n"],
        "screening_post4040_first_mode_hz": next(r["modes_hz"][0] for r in result["screening"] if r["shape"] == "post4040"),
        "mass_kg": st["rigid_joints"]["total_mass_kg"],
        "tipping_safety_factor_unclamped": st["tipping"]["static_safety_factor"],
        "coupling_rank": result["mount"]["constraint"]["rank"],
        "coupling_condition": round(result["mount"]["constraint"]["condition"], 2),
        "repeat_px_p95_at_3p74um": round(result["mount"]["image_error"][1]["max_px_p95"], 3),
        "repeat_px_p95_at_10um": round(result["mount"]["image_error"][2]["max_px_p95"], 3),
        "envelope_worst_slack_beyond_30mm_m": result["envelope"]["worst_slack_beyond_margin_m"],
        "placeholder_boxes_outside": [o["box"] for o in result["placeholder_fit"]["outside"]],
        "motions": mo_.get("motions"), "motions_clear": mo_.get("clear"), "platform_violations": mo_.get("platform_violations"),
        "min_platform_clearance_m": mo_.get("min_platform_clearance_m"),
        "printable_all": result["printability"]["all_ok"],
        "largest_min_square_bed_mm": result["printability"]["largest_min_square_bed_mm"],
        "bom_total_priced_cad": result["bom"]["total_priced_cad"],
        "filament_g": result["bom"]["filament_g"],
    }
    line = {
        "run_id": run_id, "date": started.isoformat(timespec="seconds"), "kind": "study", "phase": "C", "gate": None,
        "bimanual_fold_commit": rec["bimanual_fold_commit"], "robot_sim_commit": lock["commit"],
        "robot_sim_matches_lock": rec["robot_sim_matches_lock"], "robot_sim_used": False, "dirty": rec["dirty"],
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg, "seeds": [0], "wall_time_s": round(wall_s, 1), "metrics": metrics,
        "logs": [f"runs/{run_id}/checks.json", f"runs/{run_id}/motions.json", f"../bimanual-fold-raw/runs/{run_id}/",
                 "hardware/camera-platform/results/checks.json"],
        "media": media,
        "power": {"start": power_start, "end": _power()},
        "notes": ("Phase C camera stand (decision 032): frame FE (modes, sag, image shift per stated disturbance, joint-"
                  "stiffness sensitivity: rotation and translation, PRIOR ranges, and the boom saddles), kinematic mount (rank, Hertz, repeatability to px), guaranteed-envelope and fold-"
                  "motion clearance with the stand's boxes, placeholder fit, printability, cut list, BOM. Nothing printed or "
                  f"bought. Uses no robot-sim code (the checkout's HEAD at run time was {rec['robot_sim_commit'][:7]})."),
    }
    if args.supersedes:
        line["supersedes"] = args.supersedes
    with (P.REPO / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    if media:
        rows = []
        day = started.date().isoformat()
        for rel in media:
            rows.append([rel, day, run_id, rec["bimanual_fold_commit"], lock["commit"], "camera stand CAD (decision 032)",
                         MEDIA_CAPTIONS.get(Path(rel).name, ("native", ""))[0], MEDIA_CAPTIONS.get(Path(rel).name, ("", rel))[1]])
        with (P.REPO / "media" / "manifest.csv").open("a", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows(rows)
        if TURNTABLE.exists():
            shutil.copy2(TURNTABLE, out / TURNTABLE.name)
    RAW_ROOT.joinpath("runs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(out, RAW_ROOT / "runs" / run_id)
    return run_id


def _power():
    from training.sensors.study import power_state

    return power_state()


def main(argv=None) -> None:
    import datetime as dt

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-media", action="store_true", help="skip the renders and the turntable clip")
    ap.add_argument("--checks", action="store_true", help="run the checks (results/checks.json)")
    ap.add_argument("--skip-motions", action="store_true", help="with --checks: skip the fold-motion clearance (~20 min)")
    ap.add_argument("--workers", type=int, default=8, help="processes for the fold-motion check (<= 9)")
    ap.add_argument("--record", action="store_true", help="with --checks: write runs/<run_id>/ and a registry line")
    ap.add_argument("--supersedes", metavar="RUN_ID")
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= 9:
        raise SystemExit("--workers must be 1..9 (at most 10 processes with the parent)")
    if a.record and not a.checks:
        raise SystemExit("--record needs --checks")
    started = dt.datetime.now()
    rec = lock = power_start = None
    if a.record:
        from tools.robot_sim import load_lock, run_record_fields

        rec = run_record_fields(P.REPO)
        lock = load_lock(P.REPO / "robot_sim.lock.json")
        power_start = _power()
    t0 = time.perf_counter()
    t = time.time()
    cad = export_cad()
    print(f"CAD exported in {time.time() - t:.1f} s", flush=True)
    write_bom(cad["info"])
    media = []
    if not a.no_media:
        t = time.time()
        print("renders:", renders(cad), f"{time.time() - t:.1f} s", flush=True)
        media = sorted(str(p.relative_to(P.REPO)) for p in RENDER_DIR.glob("*.png")) + [str(TURNTABLE.relative_to(P.REPO))]
    if not a.checks:
        return
    from stand import checks as K

    motions = motions_raw = None
    if not a.skip_motions:
        motions, motions_raw = motions_check(a.workers, sys.stdout)
    result = K.run_all(cad["info"]["cut_list"], BOM, motions)
    (RESULTS_DIR / "checks.json").write_text(json.dumps(result, indent=1) + "\n")
    print("checks written", flush=True)
    if a.record:
        run_id = record(a, cad, started, rec, lock, power_start, time.perf_counter() - t0, result, motions_raw, media)
        print(f"registry line {run_id}", flush=True)


if __name__ == "__main__":
    main()
