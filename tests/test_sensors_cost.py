"""hardware/sensors/cost-table.csv: every line sourced, totals for two grippers against $200 (decision 033)."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

import pytest

from training.sensors import cost, models

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "servo": Decimal("0.00"),
    "vcnl4040": Decimal("52.20"),
    "vl6180x": Decimal("70.20"),
    "vl53l4cd": Decimal("72.20"),
    "magpad": Decimal("89.85"),
    "maggap": Decimal("68.05"),
    "anyskin": None,
}


def test_every_line_has_link_vendor_date_and_quantity():
    for ln in cost.lines():
        assert ln.url.startswith("https://"), ln
        assert ln.vendor.strip() and ln.item.strip(), ln
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", ln.fetched), ln
        assert ln.qty > 0, ln
        if ln.unit_usd is None:
            assert "UNVERIFIED" in ln.stock and "UNVERIFIED" in ln.notes, ln
        else:
            assert ln.unit_usd >= 0


def test_totals_for_two_grippers():
    assert cost.totals() == EXPECTED


@pytest.mark.parametrize("usb_2m", [False, True])
def test_priced_options_are_within_200_dollars(usb_2m):
    for option, total in EXPECTED.items():
        got = cost.within_budget(option, usb_2m=usb_2m)
        assert got is (None if total is None else True), option


def test_every_option_is_costed():
    keys = {k for k in models.options() if "+" not in k}
    assert keys == set(EXPECTED)


def test_readme_shows_the_same_totals():
    text = (ROOT / "hardware" / "sensors" / "README.md").read_text()
    for option, total in EXPECTED.items():
        if total is not None:
            assert f"${total}" in text, option


def test_no_absolute_local_paths():
    for p in [cost.COST_TABLE, ROOT / "hardware" / "sensors" / "README.md"]:
        t = p.read_text()
        assert "/Users/" not in t and "/private/" not in t
