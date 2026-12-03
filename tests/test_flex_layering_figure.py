"""The layering attempts' table (figures/flex_layering.py, decision 028 addendum): pass rule and stability per episode."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _fig():
    spec = importlib.util.spec_from_file_location("flex_layering_fig", REPO / "figures" / "flex_layering.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ep(seed, lay=(0.001, 0.002, 0.005), success=True, rest=1.05, ok=True, warnings=None):
    return {"seed": seed, "ok": ok, "finite": True, "exploded": not ok, "warnings": warnings or {}, "error": None,
            "metric": {"success": success}, "rest_stretch": 1.01, "final_rest_stretch": rest, "rtf": 0.3, "task_wall_s": 40.0,
            "steps": [{"layering": {"fraction": v}, "rest_stretch": rest, "cap_steps": 10, "physics_steps": 100} for v in lay]}


def test_a_configuration_passes_only_under_1pct_after_every_fold_with_every_episode_stable():
    fig = _fig()
    good = [_ep(s) for s in range(50)]
    assert fig.stats(good)["passes_layering"]
    assert not fig.stats(good[:49])["passes_layering"]  # fewer than 50 episodes
    hem_high = [_ep(s, lay=(0.001, 0.002, 0.012)) for s in range(50)]
    assert not fig.stats(hem_high)["passes_layering"]
    one_unstable = good[:49] + [_ep(49, ok=False)]
    assert fig.stats(one_unstable)["stable"] == 49 and not fig.stats(one_unstable)["passes_layering"]
    stretched = good[:49] + [_ep(49, rest=1.31)]
    assert not fig.stats(stretched)["passes_layering"]
    warned = good[:49] + [_ep(49, warnings={"mjWARN_CONTACTFULL": 1})]
    assert not fig.stats(warned)["passes_layering"]


def test_table_pairs_each_candidate_with_the_two_references_seed_by_seed():
    fig = _fig()
    ref = {"elliptic_margin": [_ep(s, success=s % 2 == 0) for s in range(4)],
           "elliptic_margin_flexself": [_ep(s, success=False) for s in range(4)]}
    data = {"emp32": [_ep(s, success=True) for s in range(4)]}
    t = fig.table(data, ["emp32"], {"emp32": "`x`"}, ref)
    row = next(l for l in t.splitlines() if l.startswith("| `emp32` |"))
    assert "+2 / −0" in row and "+4 / −0" in row
    assert "4/4 (" in row and "| 4/4 |" in row
    assert row.rstrip().endswith("| 10% |")  # hem steps at the cap
    assert "| 0.50%–0.50% |" in row  # every hem fold at 0.5%: the bootstrap interval is the point


def test_hem_interval_is_a_reproducible_bootstrap_of_the_episode_mean():
    fig = _fig()
    v = [0.0] * 25 + [0.02] * 25
    lo, hi = fig.mean_ci(v)
    assert (lo, hi) == fig.mean_ci(v)  # fixed generator seed
    assert lo < 0.01 < hi and hi - lo < 0.01
    assert fig.mean_ci([float("nan"), 0.004, 0.004]) == (0.004, 0.004)


def test_rest_stretch_columns_split_the_start_settle_from_the_folds_and_stability_counts_both():
    """The tables' 'start / after folds' figures: the start settle, then each fold's settle and the final settle only (as
    the registry's rest_stretch_folded_max). Gate B's stability takes the worst of all of them."""
    fig = _fig()
    ep = _ep(0, rest=1.10)
    ep["rest_stretch"] = 1.25  # the start settle is this episode's worst
    assert fig.folded_rest(ep) == 1.10
    assert fig.rest_worst(ep) == 1.25 and fig.stable(ep)
    s = fig.stats([ep])
    assert (s["rest_start_max"], s["rest_folded_max"]) == (1.25, 1.10)
    ref = {"elliptic_margin": [_ep(0)]}
    row = next(l for l in fig.table({"x": [ep]}, ["x"], {}, ref).splitlines() if l.startswith("| `x` |"))
    assert "| 1.250 / 1.100 |" in row
    ep["rest_stretch"] = 1.31  # over Gate B's 1.3 at the start settle only: unstable
    assert fig.folded_rest(ep) == 1.10 and not fig.stable(ep)
    ep["rest_stretch"] = float("nan")  # an episode that stopped in its start settle
    assert fig.folded_rest(ep) == 1.10 and fig.rest_worst(ep) == 1.10


def test_hem_cap_share_keeps_a_decimal_below_10pct_so_a_rare_cap_is_not_printed_as_0pct():
    """Review round 2: on 50 seeds `emp256`'s hem folds average 0.49% of steps at the cap, which a whole percent printed
    as 0%. Below 10% the column keeps one decimal; exactly zero prints 0.0%; from 10% up whole percents."""
    fig = _fig()
    ref = {"elliptic_margin": [_ep(0)]}

    def row(eps):
        return next(l for l in fig.table({"x": eps}, ["x"], {}, ref).splitlines() if l.startswith("| `x` |")).rstrip()

    eps = [_ep(s) for s in range(50)]
    for e in eps:
        for st in e["steps"]:
            st["cap_steps"] = 0
    assert row(eps).endswith("| 0.0% |")
    eps[0]["steps"][2]["cap_steps"] = 25  # one hem fold of 50 at the cap in 25% of its steps: mean 0.5%
    assert row(eps).endswith("| 0.5% |")
    eps[0]["steps"][1]["cap_steps"] = 100  # fold 2's steps do not count
    assert row(eps).endswith("| 0.5% |")
    assert fig._share(None) == "—"
    assert (fig._share(0.0738), fig._share(0.0996), fig._share(0.1), fig._share(0.938)) == ("7.4%", "10%", "10%", "94%")
    assert (fig._share(0.70521), fig._share(0.37453)) == ("71%", "37%")  # rounded once, from the raw share
