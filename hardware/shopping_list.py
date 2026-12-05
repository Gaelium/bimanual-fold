"""The hardware kit's consolidated shopping list (spec section 11), read from the source BOMs.

    python -m hardware.shopping_list            # rewrite the generated part of docs/hardware/shopping-list.md
    python -m hardware.shopping_list --check    # exit 1 if the committed file differs

Sources (each is the record of its own item; this module only reads them):

- hardware/gripper/bom.csv          the cloth gripper, decision 031 (USD, Pololu, fetched 2026-12-04)
- hardware/camera-platform/bom.csv  the camera platform, decision 032 (CAD, BC Robotics, fetched 2026-12-04)
- hardware/sensors/cost-table.csv   the sensor candidates, decision 033 (USD, fetched 2026-12-04; Proposed, optional)
- hardware/second-arm/bom.csv       the second arm's follower parts from upstream AM-ARM's bom.md (fetched 2026-12-05)

Nothing is converted between currencies: no exchange rate was fetched. Nothing here was bought.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "hardware" / "shopping-list.md"
BEGIN = "<!-- BEGIN GENERATED: python -m hardware.shopping_list (do not edit by hand) -->"
END = "<!-- END GENERATED -->"

GRIPPER = "hardware/gripper/bom.csv"
PLATFORM = "hardware/camera-platform/bom.csv"
SENSORS = "hardware/sensors/cost-table.csv"
ARM = "hardware/second-arm/bom.csv"
SOURCES = (GRIPPER, PLATFORM, SENSORS, ARM)

# Item groups, in the order the list shows them.
GROUPS = {
    "gripper": "Cloth grippers, both arms (decision 031)",
    "platform": "Camera platform (decision 032)",
    "arm": "Second AM-ARM200 arm, if its parts are not on hand",
    "sensors": "Gripper sensors, optional (decision 033, Proposed: nothing recommended)",
}

# Statuses: what a row counts toward.
REQUIRED = "required"
OPTIONAL = "optional"
FALLBACK = "fallback only"
INCLUDED = "included"
OWNED = "already owned"

SALE_RE = re.compile(r"regular CAD (\d+\.\d\d) (each|a set|a pack)")
SALE_END = "2026-12-10"


@dataclass(frozen=True)
class Row:
    group: str
    status: str
    item: str
    vendor: str
    part_no: str
    link: str
    fetched: str
    unit_price: float | None
    currency: str
    price_per: str
    buy_qty: int
    buy_unit: str
    line_total: float | None
    price_source: str
    source: str  # repo path of the source BOM
    option: str = ""  # sensors: the candidate option
    regular_unit: float | None = None  # CAD rows on sale on the fetch date: the regular price
    flag: str = ""  # sale, stock or back order on the fetch date, as the source BOM records it

    @property
    def priced(self) -> bool:
        return self.unit_price is not None


@dataclass(frozen=True)
class Printed:
    group: str
    part: str
    qty: int
    material: str
    filament_g: float | None  # all of this row's parts together, from the source BOM
    note: str
    source: str


def read_csv(rel: str) -> list[dict]:
    with open(REPO / rel, newline="") as fh:
        return list(csv.DictReader(fh))


def _f(x: str) -> float | None:
    return None if x in ("", None) else float(x)


def gripper_rows() -> tuple[list[Row], list[Printed]]:
    rows, printed = [], []
    for r in read_csv(GRIPPER):
        kind = r["kind"]
        if kind.startswith("printed"):
            mat = "TPU" if "TPU" in kind else "PETG"
            opt = "optional" in kind
            per = _f(r["filament_g_per_gripper"])  # the gripper BOM gives grams per gripper (one part per gripper)
            n = int(r["qty_two_grippers"])
            printed.append(Printed("gripper", r["item"], n, mat + (" (optional)" if opt else ""),
                                   None if per is None else round(per * n / int(r["qty_per_gripper"]), 1), r["notes"],
                                   GRIPPER))
            continue
        price = _f(r["price_usd"])
        cost = _f(r["cost_two_grippers_usd"])
        packs = round(cost / price) if price and cost else int(r["qty_two_grippers"])
        status = REQUIRED if kind == "bought" else OPTIONAL if kind.startswith("optional") else None
        if status is None:  # a new kind (say 'bought or on hand') must be placed, not dropped from the required total
            raise ValueError(f"{GRIPPER}: unknown kind {kind!r}")
        per = r["price_per"]
        unit = "packs" if per.startswith("pack") else "pcs"
        rows.append(Row("gripper", status, r["item"], r["vendor"], r["part_no"], r["link"], r["fetched"], price, "USD",
                        per, packs, unit, cost, "vendor page", GRIPPER))
    return rows, printed


def platform_rows() -> tuple[list[Row], list[Printed]]:
    rows, printed = [], []
    for r in read_csv(PLATFORM):
        kind = r["kind"]
        if kind.startswith("printed"):
            printed.append(Printed("platform", r["item"], int(r["qty"]), "PETG", _f(r["filament_g"]), r["notes"],
                                   PLATFORM))  # the platform BOM gives grams for the whole row
            continue
        status = {"bought": REQUIRED, "bought or on hand": REQUIRED, "bought or borrowed": REQUIRED,
                  "included": INCLUDED}.get(kind, FALLBACK if "fallback" in kind else None)
        if status is None:
            raise ValueError(f"{PLATFORM}: unknown kind {kind!r}")
        price = _f(r["price"])
        m = SALE_RE.search(r["notes"])
        regular = float(m.group(1)) if m else None
        currency = r["currency"] or ("CAD" if r["vendor"] == "BC Robotics" else "")
        src = "vendor page" if price is not None else "UNVERIFIED"
        flags = []
        if regular is not None:
            flags.append(f"sale until {SALE_END} (regular CAD {regular:.2f} {m.group(2)})")
        if "back order" in r["notes"]:
            flags.append("back order on the fetch date")
        rows.append(Row("platform", status, r["item"], r["vendor"], r["part_no"], r["link"], r["fetched"], price,
                        currency, r["price_per"], int(r["qty"]), r["unit"], _f(r["cost"]), src, PLATFORM,
                        regular_unit=regular, flag="; ".join(flags)))
    return rows, printed


def sensor_rows() -> list[Row]:
    rows = []
    for r in read_csv(SENSORS):
        price = _f(r["unit_usd"])
        qty = int(r["qty"])
        status = OWNED if r["option"] == "servo" else OPTIONAL
        src = "vendor page" if price is not None else "UNVERIFIED"
        pack = "pack of" in r["item"]  # the cost table prices a pack (for example 50 magnets) as one unit
        rows.append(Row("sensors", status, r["item"], r["vendor"], r["part"], r["url"], r["fetched"], price, "USD",
                        "pack" if pack else "each", qty, "packs" if pack else "pcs",
                        None if price is None else round(price * qty, 2), src, SENSORS, option=r["option"],
                        flag=r["stock"]))
    return rows


def arm_rows() -> tuple[list[Row], list[Printed]]:
    rows, printed = [], []
    for r in read_csv(ARM):
        kind = r["kind"]
        if kind.startswith("printed"):
            printed.append(Printed("arm", r["item"], int(r["qty"]), kind.split("(", 1)[1].rstrip(")"), None, r["notes"], ARM))
            continue
        status = {"bought": REQUIRED, "optional": OPTIONAL}.get(kind)
        if status is None:
            raise ValueError(f"{ARM}: unknown kind {kind!r}")
        rows.append(Row("arm", status, r["item"], r["vendor"], r["part_no"], r["link"], r["fetched"], _f(r["price"]),
                        r["currency"], r["price_per"], int(r["qty"]), r["unit"], _f(r["cost"]), r["price_source"], ARM))
    return rows, printed


def all_rows() -> tuple[list[Row], list[Printed]]:
    g, gp = gripper_rows()
    p, pp = platform_rows()
    a, ap = arm_rows()
    return g + p + a + sensor_rows(), gp + pp + ap


def _money(x: float | None) -> str:
    return "" if x is None else f"{x:.2f}"


def group_totals(rows: list[Row]) -> list[dict]:
    """Per group and currency: required rows priced from a vendor page, required rows priced from upstream's listing,
    optional and fallback rows, and the required total at regular prices (rows on sale on their fetch date). Rows
    without a price are listed by unpriced_required, not counted here."""
    out = []
    for g in GROUPS:
        if g == "sensors":
            continue
        gr = [r for r in rows if r.group == g and r.priced and r.status in (REQUIRED, OPTIONAL, FALLBACK)]
        for cur in sorted({r.currency for r in gr}):
            req = [r for r in gr if r.status == REQUIRED and r.currency == cur]
            vend = sum(r.line_total for r in req if r.price_source == "vendor page")
            upst = sum(r.line_total for r in req if r.price_source.startswith("upstream"))
            opt = sum(r.line_total for r in gr if r.status in (OPTIONAL, FALLBACK) and r.currency == cur)
            regular = sum((r.buy_qty * r.regular_unit if r.regular_unit is not None else r.line_total) for r in req)
            out.append({"group": g, "currency": cur, "vendor": round(vend, 2), "upstream": round(upst, 2),
                        "required": round(vend + upst, 2), "regular": round(regular, 2), "optional": round(opt, 2)})
    return out


def unpriced_required(rows: list[Row], group: str) -> list[Row]:
    return [r for r in rows if r.group == group and r.status == REQUIRED and not r.priced]


def sensor_options(rows: list[Row]) -> list[dict]:
    out = []
    for opt in dict.fromkeys(r.option for r in rows if r.group == "sensors"):
        rs = [r for r in rows if r.group == "sensors" and r.option == opt]
        priced = all(r.priced for r in rs)
        out.append({"option": opt, "lines": len(rs), "total": round(sum(r.line_total for r in rs), 2) if priced else None})
    return out


def currency_totals(rows: list[Row]) -> dict[str, dict]:
    tot: dict[str, dict] = {}
    for t in group_totals(rows):
        d = tot.setdefault(t["currency"], {"required": 0.0, "regular": 0.0, "without_arm": 0.0})
        d["required"] = round(d["required"] + t["required"], 2)
        d["regular"] = round(d["regular"] + t["regular"], 2)
        if t["group"] != "arm":
            d["without_arm"] = round(d["without_arm"] + t["required"], 2)
    return tot


def filament(printed: list[Printed]) -> list[dict]:
    out = []
    for g in GROUPS:
        ps = [p for p in printed if p.group == g]
        if not ps:
            continue
        for mat in dict.fromkeys(p.material for p in ps):
            pm = [p for p in ps if p.material == mat]
            known = [p for p in pm if p.filament_g is not None]
            out.append({"group": g, "material": mat, "parts": sum(p.qty for p in pm),
                        "grams": round(sum(p.filament_g for p in known), 1) if known else None})
    return out


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _link(url: str) -> str:
    return f"[link]({url})" if url else ""


def render() -> str:
    rows, printed = all_rows()
    L = [BEGIN, ""]
    L.append("Columns: the status says what a row counts toward (required, optional, fallback only, included, already "
             "owned). Qty is what to buy (packs or sets where the vendor sells them so). Unit price is per the vendor's "
             "unit (Per). The price source says where the price comes from: a vendor page fetched on the date given, or "
             "the listed cost in upstream AM-ARM's bom.md (not a vendor page; the vendor price is UNVERIFIED, and "
             "Fetched gives the date bom.md was read), or UNVERIFIED. Every row names its source BOM; "
             "`tests/test_hardware_kit.py` checks each row and every total against it.")
    L.append("")
    for g, title in GROUPS.items():
        gr = [r for r in rows if r.group == g]
        L.append(f"### {title}")
        L.append("")
        src = sorted({r.source for r in gr})
        L.append("Source: " + ", ".join(f"`{s}`" for s in src) + ".")
        L.append("")
        hdr = ["Status", "Item", "Vendor", "Part", "Link", "Fetched", "Unit price", "Currency", "Per", "Qty",
               "Line total", "Price source", "Sale or stock (fetch date)", "Source"]
        if g == "sensors":
            hdr.insert(0, "Option")
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + " --- |" * len(hdr))
        for r in gr:
            cells = [r.status, _cell(r.item), _cell(r.vendor), _cell(r.part_no), _link(r.link), r.fetched,
                     _money(r.unit_price) or "UNVERIFIED", r.currency, _cell(r.price_per),
                     f"{r.buy_qty} {r.buy_unit}", _money(r.line_total) or "UNVERIFIED", _cell(r.price_source),
                     _cell(r.flag), f"`{r.source}`"]
            if g == "sensors":
                cells.insert(0, f"`{r.option}`")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
        if g == "sensors":
            L.append("Each option is an alternative for both grippers; the totals are not added together.")
            L.append("")
            L.append("| Option | Lines | Total for both grippers (USD) |")
            L.append("| --- | --- | --- |")
            for o in sensor_options(rows):
                L.append(f"| `{o['option']}` | {o['lines']} | {_money(o['total']) or 'UNVERIFIED'} |")
            L.append("")
    L.append("### Printed parts (filament, not bought by the part)")
    L.append("")
    L.append("| Group | Part | Qty | Material | Filament, all of them (g) | Source |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for p in printed:
        grams = "UNVERIFIED" if p.filament_g is None else format(p.filament_g, ".1f")
        L.append(f"| {p.group} | {_cell(p.part)} | {p.qty} | {_cell(p.material)} | {grams} | `{p.source}` |")
    L.append("")
    L.append("| Group | Material | Parts | Filament (g, the sources' print estimates) |")
    L.append("| --- | --- | --- | --- |")
    for f in filament(printed):
        grams = "UNVERIFIED" if f["grams"] is None else format(f["grams"], ".1f")
        L.append(f"| {f['group']} | {_cell(f['material'])} | {f['parts']} | {grams} |")
    L.append("")
    L.append("### Totals")
    L.append("")
    L.append("Per item group and currency, at the prices the source BOMs record: vendor pages fetched on each row's "
             "date, and upstream bom.md's listed costs, which are not fetched vendor prices (taxes and shipping not "
             "included, not fetched). Required = vendor-page rows + upstream-listed rows; regular = the required rows "
             "at their regular prices where a row was on sale on its fetch date.")
    L.append("")
    L.append("| Group | Currency | Required, vendor pages | Required, upstream-listed | Required | Required at regular prices | Optional and fallback rows |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for t in group_totals(rows):
        L.append(f"| {t['group']} | {t['currency']} | {_money(t['vendor'])} | {_money(t['upstream'])} | "
                 f"{_money(t['required'])} | {_money(t['regular'])} | {_money(t['optional'])} |")
    L.append("")
    L.append("Required rows without a price (in no total):")
    L.append("")
    for g in GROUPS:
        for r in unpriced_required(rows, g):
            L.append(f"- {g}: {_cell(r.item)} ({r.buy_qty} {r.buy_unit}; `{r.source}`)")
    L.append("")
    L.append("| Currency | Required, all groups | At regular prices | Without the second arm |")
    L.append("| --- | --- | --- | --- |")
    for cur, d in currency_totals(rows).items():
        L.append(f"| {cur} | {_money(d['required'])} | {_money(d['regular'])} | {_money(d['without_arm'])} |")
    L.append("")
    L.append(END)
    return "\n".join(L) + "\n"


def splice(text: str, generated: str) -> str:
    a, b = text.index(BEGIN), text.index(END) + len(END) + 1
    return text[:a] + generated + text[b:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/hardware/shopping-list.md is out of date")
    a = ap.parse_args(argv)
    text = DOC.read_text()
    new = splice(text, render())
    if a.check:
        if new != text:
            print("docs/hardware/shopping-list.md is out of date: run python -m hardware.shopping_list", file=sys.stderr)
            return 1
        return 0
    DOC.write_text(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
