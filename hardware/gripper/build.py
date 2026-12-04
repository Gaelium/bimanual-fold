"""Rebuild everything of the cloth gripper (decision 031) from its parametric sources.

    python -m hardware.gripper.build            # CAD exports, renders, turntable, arm variants, BOM
    python -m hardware.gripper.build --no-media # skip the renders and the turntable clip

Writes:
- hardware/gripper/step/*.step, hardware/gripper/stl/*.stl: every part in F (mm), at gap 0;
- hardware/gripper/renders/*.png: each part, the assembly (closed, half, open, side), the exploded
  view and the six assembly steps, all rendered from the exported STL;
- media/clips/gripper-turntable.mp4 (Git LFS): the CAD turntable;
- models/am-arm200-{left,right}-cloth/, models/profiles/am-arm200-{left,right}-cloth.profile.json,
  models/rig-cloth/rig.json and rig.xml (hardware/gripper/model.py);
- hardware/gripper/bom.csv.
Run it under .agent/bin/heavylock (about 10 s on the M5 Pro, renders and turntable included).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from .cad import params as P
from .cad import parts as G

GRIPPER_DIR = Path(__file__).resolve().parent
REPO = GRIPPER_DIR.parents[1]
BOM = GRIPPER_DIR / "bom.csv"
TURNTABLE = REPO / "media" / "clips" / "gripper-turntable.mp4"
BOM_HEADER = ["item", "kind", "qty_per_gripper", "qty_two_grippers", "unit", "vendor", "part_no", "link",
              "price_usd", "price_per", "fetched", "cost_two_grippers_usd", "filament_g_per_gripper", "notes"]


def bom_rows(masses: dict | None = None) -> list[list]:
    """Bought parts with fetched prices; printed parts with filament mass (print estimate, hardware/gripper/checks.py)."""
    rows = []
    for key, f in P.FASTENERS.items():
        need = 2 * f["per_gripper"]
        packs = -(-need // f["pack"])
        rows.append([f["item"], "bought", f["per_gripper"], need, "pcs", "Pololu", f["url"].rsplit("/", 1)[-1], f["url"],
                     f["price_usd"], f"pack of {f['pack']}", P.FETCHED, round(packs * f["price_usd"], 2), "",
                     f"{packs} pack(s) cover both grippers"])
    masses = masses or {}
    for sp in G.PARTS:
        if sp.optional:
            continue
        note = sp.print_note
        if sp.name == "base":
            note = "upstream AM-ARM200 gripper body (OB_F_J7_Gripper.stp) cut at z = 35 mm; print as upstream prints it"
        rows.append([sp.name, f"printed ({sp.material})", sp.qty, 2 * sp.qty, "pcs", "", "", "", "", "", "", "",
                     masses.get(sp.name, ""), note])
    rows.append([P.TOF_BOARD["what"], "optional sensor (decision 033)", 1, 2, "pcs", "Pololu", "2490", P.TOF_BOARD["url"],
                 P.TOF_BOARD["price_usd"], "each", P.TOF_BOARD["fetched"], round(2 * P.TOF_BOARD["price_usd"], 2), "",
                 "only if decision 033 recommends the ToF option; lower-finger pocket"])
    rows.append([P.MAG_BOARD["what"], "optional sensor (decision 033)", 1, 2, "pcs", "Adafruit", "4022", P.MAG_BOARD["url"],
                 P.MAG_BOARD["price_usd"], "each", P.MAG_BOARD["fetched"], round(2 * P.MAG_BOARD["price_usd"], 2), "",
                 "only if decision 033 recommends the magnetic pad; fits carrier_sensor (board size UNVERIFIED)"])
    sp = G.spec("carrier_sensor")
    rows.append([sp.name, f"printed ({sp.material}), optional", 1, 2, "pcs", "", "", "", "", "", "", "",
                 masses.get(sp.name, ""), sp.print_note])
    return rows


def write_bom(masses: dict | None = None) -> Path:
    with BOM.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(BOM_HEADER)
        w.writerows(bom_rows(masses))
    return BOM


def filament_masses() -> dict[str, float]:
    """Filament per part (g): the print-estimate model of checks.print_volume_equiv_cm3 at the README settings."""
    from . import checks as C

    out = {}
    for sp in G.PARTS:
        rho = P.PETG_DENSITY_G_CM3 if sp.material == "PETG" else P.TPU_DENSITY_G_CM3
        out[sp.name] = round(C.print_volume_equiv_cm3(C.tris_mm(sp.name))["equiv_cm3"] * rho, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    from . import model as M
    from .cad import export as E

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-media", action="store_true", help="skip the renders and the turntable clip")
    args = ap.parse_args(argv)
    t = time.time()
    E.export_parts()
    print(f"exported STEP/STL ({time.time() - t:.0f} s)")
    if not args.no_media:
        E.render_all()
        TURNTABLE.parent.mkdir(parents=True, exist_ok=True)
        E.turntable_clip(TURNTABLE)
        print(f"rendered ({time.time() - t:.0f} s)")
    inertials = M.link_inertials()
    for side in M.SIDES:
        M.write_variant(side, inertials)
    M.write_rig_variant()
    print(f"arm variants and rig-cloth written ({time.time() - t:.0f} s)")
    write_bom(filament_masses())
    print(f"bom written ({time.time() - t:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
