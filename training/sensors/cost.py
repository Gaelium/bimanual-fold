"""Totals of `hardware/sensors/cost-table.csv` (two grippers, fetched prices, before shipping and tax).

Each row is one line of one option: item, vendor, part, link, fetch date,
unit price in USD, quantity for both grippers, stock as the page showed it.
An empty unit price means the price could not be fetched (UNVERIFIED); an
option with such a line has no total and cannot pass the $200 rule.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COST_TABLE = REPO_ROOT / "hardware" / "sensors" / "cost-table.csv"
COLUMNS = ("option", "item", "vendor", "part", "url", "fetched", "unit_usd", "qty", "stock", "notes")
BUDGET_USD = Decimal("200.00")
USB_2M_EXTRA_USD = Decimal("8.00")    # Adafruit 6029 ($17.95) instead of 4199 ($9.95), per cable


@dataclass(frozen=True)
class Line:
    option: str
    item: str
    vendor: str
    part: str
    url: str
    fetched: str
    unit_usd: Decimal | None
    qty: int
    stock: str
    notes: str

    @property
    def total(self) -> Decimal | None:
        return None if self.unit_usd is None else self.unit_usd * self.qty


def lines(path: Path = COST_TABLE) -> list[Line]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if tuple(r.keys()) != COLUMNS:
            raise ValueError(f"{path.name}: columns must be {COLUMNS}, got {tuple(r.keys())}")
        unit = r["unit_usd"].strip()
        out.append(Line(r["option"], r["item"], r["vendor"], r["part"], r["url"], r["fetched"],
                        Decimal(unit) if unit else None, int(r["qty"]), r["stock"], r["notes"]))
    return out


def totals(path: Path = COST_TABLE) -> dict[str, Decimal | None]:
    """Per option: the sum over its lines, or None if any line's price is UNVERIFIED."""
    out: dict[str, Decimal | None] = {}
    for ln in lines(path):
        prev = out.get(ln.option, Decimal("0"))
        out[ln.option] = None if (prev is None or ln.total is None) else prev + ln.total
    return out


def usb_cables(option: str, path: Path = COST_TABLE) -> int:
    return sum(ln.qty for ln in lines(path) if ln.option == option and ln.part == "4199")


def within_budget(option: str, path: Path = COST_TABLE, usb_2m: bool = False) -> bool | None:
    """True/False against $200 for both grippers; None when the total is UNVERIFIED."""
    t = totals(path)[option]
    if t is None:
        return None
    if usb_2m:
        t += USB_2M_EXTRA_USD * usb_cables(option, path)
    return t <= BUDGET_USD
