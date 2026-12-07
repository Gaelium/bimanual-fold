"""figures/flex_parity.py's states figure labels (decisions 040 and 044; PR #31's post-approval review)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _fig():
    spec = importlib.util.spec_from_file_location("flex_parity_fig", REPO / "figures" / "flex_parity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_states_label_of_a_fail_just_under_the_bar_does_not_read_as_the_bar() -> None:
    """Decision 044's gate run, seed 2104129476: Simulo fails at IoU 0.6989997 (the recorded value). Two decimals
    printed "fails, IoU 0.70" beside spec 1's IoU >= 0.70; three print 0.699."""
    fig = _fig()
    assert fig.outcome_label("Simulo", {"success": False, "iou": 0.6989997246948702}) == "Simulo\nfails, IoU 0.699"
    assert fig.outcome_label("native", {"success": True, "iou": 0.7344472382188336}) == "native\nfolds, IoU 0.734"
    assert fig.outcome_label("native", {}) == "native\nfails"


@pytest.mark.parametrize("iou,text", [(0.69951, "0.6995"), (0.6999999, "0.6999999"), (0.70, "0.700"),
                                      (0.70049, "0.700"), (0.49001908643428094, "0.490"), (1.0, "1.000")])
def test_iou_text_never_rounds_across_the_bar(iou: float, text: str) -> None:
    """Three decimals, and more only where three would put the value on the other side of 0.70."""
    fig = _fig()
    assert fig.iou_text(iou) == text
    assert (float(fig.iou_text(iou)) >= fig.IOU_BAR) == (iou >= fig.IOU_BAR)
