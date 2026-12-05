"""The hardware kit (spec section 11, docs/hardware/): what it names exists, what it quotes matches its source.

- every repo file, folder, Python module and relative link the kit's pages name exists (and every `robot-sim:` file at
  the commit the pages say they read, when that checkout is present; every `AM-ARM:` path and follower STL name in
  upstream's file list recorded at the cited commit, offline);
- Build keeps spec 7's rule (print a gripper only after Gate C's sim checks pass) and counts its print-changing questions;
- every session file carries the README's every-session checklist verbatim;
- every shopping-list row matches its source BOM, row by row, and every total adds up, recomputed here from the CSVs
  without `hardware.shopping_list`'s own arithmetic; the generated tables are fresh; an unknown BOM kind is refused;
  a second-arm price not from a vendor page says so in its Fetched and price-source cells, and the report and journal
  split the USD total by price source;
- the expected values the session pages quote (CAD masses, the gripper's encoder budget, the garment model's flat
  dimensions and mass, the material priors, the cloth gripper's touch point) match their sources;
- Measure's capture script, as printed in 02-measure.md, runs against a fake ZED Mini through the documented command.

Heavy only in the last test (a camera service on a fake WVGA device); run the file under .agent/bin/heavylock.
"""

from __future__ import annotations

import builtins
import csv
import getpass
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "docs" / "hardware"
SESSIONS = ("01-build.md", "02-measure.md", "03-calibrate.md", "04-refit.md", "05-trials.md")
PAGES = ("README.md", *SESSIONS, "shopping-list.md")
EXTRA_PAGES = (REPO / "hardware" / "second-arm" / "README.md",)
TOP_DIRS = {"hardware", "models", "docs", "training", "real", "experiments", "tests", "tools", "figures", "media"}
PY_PACKAGES = {"hardware", "real", "training", "tools"}
ROBOT_SIM_READ_AT = "de51b86"  # the robot-sim commit the pages say they read (feat/bimanual-fold, 5 Dec 2026)
BEGIN_CHECK = "<!-- every-session checklist"
END_CHECK = "<!-- end every-session checklist -->"


# Deliverables the spec names that a later item writes (spec 9 Gate E, spec 10); the trials page names them ahead.
FUTURE = {"docs/sim-to-real-gap.md", "docs/verification.md"}


def _text(name: str) -> str:
    return (KIT / name).read_text()


def _flat(name: str) -> str:
    """The page with every run of whitespace made one space, for phrases that wrap across lines."""
    return " ".join(_text(name).split())


def _all_pages() -> list[Path]:
    return [KIT / p for p in PAGES] + list(EXTRA_PAGES)


def _code_spans(text: str) -> list[str]:
    """Inline code spans and the lines of fenced blocks' commands are both scanned; fenced blocks are dropped here."""
    no_fences = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.findall(r"`([^`\n]+)`", no_fences)


def _repo_paths(text: str) -> set[str]:
    out = set()
    for span in _code_spans(text):
        s = span.strip()
        if any(c in s for c in "<>{} ") or s.startswith(("robot-sim:", "AM-ARM:", "../", "./")):
            continue
        if "/" in s and s.split("/", 1)[0] in TOP_DIRS:
            out.add(s)
    return out


# --- what the kit names exists ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("page", [p.name if p.parent == KIT else str(p.relative_to(REPO)) for p in _all_pages()])
def test_every_repo_path_the_kit_names_exists(page: str) -> None:
    path = KIT / page if (KIT / page).exists() else REPO / page
    missing = []
    for rel in sorted(_repo_paths(path.read_text())):
        if rel in FUTURE:
            assert rel in (REPO / "docs" / "SPEC.md").read_text(), rel
            continue
        if "*" in rel:
            if not list(REPO.glob(rel)):
                missing.append(rel)
        elif not (REPO / rel).exists():
            missing.append(rel)
    assert not missing, f"{page} names files that do not exist: {missing}"


@pytest.mark.parametrize("page", [p.name if p.parent == KIT else str(p.relative_to(REPO)) for p in _all_pages()])
def test_every_relative_link_resolves(page: str) -> None:
    path = KIT / page if (KIT / page).exists() else REPO / page
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        if not (path.parent / target.split("#", 1)[0]).exists():
            bad.append(target)
    assert not bad, f"{page}: broken links {bad}"


def _module_file(parts: list[str]) -> tuple[Path, list[str]] | None:
    """The longest prefix of a dotted name that is a module of this repo, and the attributes after it."""
    for k in range(len(parts), 0, -1):
        base = REPO.joinpath(*parts[:k])
        for f in (base.with_suffix(".py"), base / "__init__.py", base / "__main__.py"):
            if f.is_file():
                return f, parts[k:]
    return None


def test_every_python_module_and_attribute_the_kit_names_exists() -> None:
    names = set()
    for page in _all_pages():
        text = page.read_text()
        names |= {s for s in _code_spans(text) if re.fullmatch(r"[a-z_]+(\.[A-Za-z_]\w*)+", s)
                  and s.split(".", 1)[0] in PY_PACKAGES}
        names |= {m for m in re.findall(r"python -m ([\w.]+)", text) if m.split(".", 1)[0] in PY_PACKAGES}
    assert "hardware.shopping_list" in names and "real.camera" in names  # the scan sees the pages' commands
    bad = []
    for name in sorted(names):
        found = _module_file(name.split("."))
        if found is None:
            bad.append(name)
            continue
        f, attrs = found
        if attrs and not re.search(rf"^(def|class)\s+{attrs[0]}\b|^{attrs[0]}\s*[:=]|^\s+def\s+{attrs[0]}\b",
                                   f.read_text(), flags=re.M):
            bad.append(name)
    assert not bad, f"modules or attributes not found: {bad}"


def test_every_robot_sim_file_the_kit_names_exists_at_the_commit_it_was_read_at(robot_sim_dir: Path) -> None:
    have = subprocess.run(["git", "-C", str(robot_sim_dir), "cat-file", "-e", f"{ROBOT_SIM_READ_AT}^{{commit}}"],
                          capture_output=True)
    if have.returncode != 0:
        pytest.skip(f"robot-sim checkout lacks {ROBOT_SIM_READ_AT}")
    paths = set()
    for page in _all_pages():
        paths |= {s[len("robot-sim:"):] for s in _code_spans(page.read_text()) if s.startswith("robot-sim:")}
    assert len(paths) >= 6
    missing = [p for p in sorted(paths) if subprocess.run(
        ["git", "-C", str(robot_sim_dir), "cat-file", "-e", f"{ROBOT_SIM_READ_AT}:{p}"], capture_output=True
    ).returncode != 0]
    assert not missing, f"robot-sim files not at {ROBOT_SIM_READ_AT}: {missing}"


def test_every_session_file_carries_the_checklist_verbatim() -> None:
    readme = _text("README.md")
    block = readme[readme.index(BEGIN_CHECK):readme.index(END_CHECK)]
    for item in ("power switch within reach", "clear workspace", "speed caps active",
                 "Nothing moves until Connor starts it", "phone recording"):  # spec 11's five rules
        assert item in block, item
    for name in SESSIONS:
        assert block in _text(name), f"{name} lacks the every-session checklist"
        assert _text(name).index(BEGIN_CHECK) < _text(name).index("\n## "), f"{name}: the checklist is not at the top"


def test_the_session_pages_are_in_spec_order_in_the_index() -> None:
    readme = _text("README.md")
    at = [readme.index(f"]({s})") for s in SESSIONS]
    assert at == sorted(at)


UPSTREAM_TREE = REPO / "hardware" / "second-arm" / "upstream-tree-5b03af1.txt"
UPSTREAM_SHA = "5b03af1ef6c80595bd988e0137cf8e7c35811eb6"


def test_every_am_arm_path_the_kit_names_is_in_upstreams_tree() -> None:
    """`AM-ARM:` paths and the follower STL names, against upstream's file list recorded at the cited commit (offline)."""
    head, *rest = UPSTREAM_TREE.read_text().splitlines()
    assert UPSTREAM_SHA in head
    files = {line for line in rest if line and not line.startswith("#")}
    assert "am-arm200/bom.md" in files and len(files) > 100
    for page in _all_pages():
        text = page.read_text()
        if "`AM-ARM:`" in text:  # the page's own legend for the prefix names the commit the paths were read at
            assert UPSTREAM_SHA in text, page.name
    named, stls = set(), set()
    for page in _all_pages():
        spans = _code_spans(page.read_text())
        named |= {s[len("AM-ARM:"):] for s in spans if s.startswith("AM-ARM:") and len(s) > len("AM-ARM:")}
        stls |= {s for s in spans if re.fullmatch(r"OB?_F_\w+\.stl", s)}
    assert len(named) >= 3 and len(stls) >= 5
    missing = [p for p in sorted(named) if not (p in files if not p.endswith("/") else any(f.startswith(p) for f in files))]
    missing += [s for s in sorted(stls) if f"am-arm200/stl/follower/{s}" not in files]
    assert not missing, f"not in upstream AM-ARM at {UPSTREAM_SHA[:7]}: {missing}"
    # the follower STL count the build notes give
    follower = [f for f in files if f.startswith("am-arm200/stl/follower/")]
    assert f"Of the {len(follower)} follower STLs" in _flat("01-build.md")


def _build_section(title: str) -> str:
    text = _text("01-build.md")
    start = text.index(f"\n## {title}")
    end = text.find("\n## ", start + 1)
    return text[start:end if end > 0 else None]


def test_build_holds_printing_until_gate_cs_sim_rows_pass() -> None:
    """Spec 7's rule for the grippers stands in the index's Build row and in Build's checks before printing."""
    rule = "Print only a design that has passed the sim checks in Gate C."
    assert rule in (REPO / "docs" / "SPEC.md").read_text()
    rows = " ".join(line for line in _text("README.md").splitlines() if line.startswith("| 1 | Build |"))
    waits_on = rows.split(" | ")[-1]
    assert "Gate C's sim rows passed (sim grasps, top layer, tilted pinch, servo load" in waits_on
    before = " ".join(_build_section("1. Before printing").split())
    assert rule in before
    assert "- [ ] **Gate C's sim rows passed** (sim grasps, top layer, tilted pinch, servo load)" in before
    assert "print no gripper part" in before


def test_build_counts_the_questions_that_change_a_print_file() -> None:
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    rows = [line for line in _build_section("1. Before printing").splitlines() if re.match(r"\| \d \| ", line)]
    assert [int(r.split(" | ")[0].strip("| ")) for r in rows] == [1, 2, 3, 4, 5, 6]
    changing = [int(r.split(" | ")[0].strip("| ")) for r in rows if "`hardware/gripper/stl/" in r.split(" | ")[3]]
    listed = ", ".join(str(q) for q in changing[:-1]) + f" and {changing[-1]}"
    assert f"{words[len(changing)]} can change a print file (questions {listed}" in _flat("01-build.md")
    assert f"{words[len(changing)].capitalize()} of them (questions {listed}) can change a print file" in _flat("README.md")


# --- the shopping list against its sources ---------------------------------------------------------------------------

def _csv(rel: str) -> list[dict]:
    with open(REPO / rel, newline="") as fh:
        return list(csv.DictReader(fh))


def _md_tables(section_title: str) -> list[list[str]]:
    """Data rows of the first table under a '### <title>' heading of the shopping list."""
    text = _text("shopping-list.md")
    start = text.index(f"### {section_title}")
    rows = []
    for line in text[start:].splitlines()[1:]:
        if line.startswith("### "):
            break
        if line.startswith("|") and not line.startswith("| ---"):
            rows.append([c.strip() for c in line.strip().strip("|").split(" | ")])
        elif rows and not line.startswith("|"):
            break
    return rows[1:]  # drop the header


def _money(cell: str) -> float | None:
    return None if cell == "UNVERIFIED" else float(cell)


def _link(cell: str) -> str:
    m = re.fullmatch(r"\[link\]\((.*)\)", cell)
    return m.group(1) if m else ""


def _close(a: float | None, b: float | None) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 0.005)


def test_gripper_rows_match_the_gripper_bom() -> None:
    src = [r for r in _csv("hardware/gripper/bom.csv") if not r["kind"].startswith("printed")]
    rows = _md_tables("Cloth grippers, both arms (decision 031)")
    assert len(rows) == len(src)
    for md, r in zip(rows, src):
        status, item, vendor, part, link, fetched, unit, cur, per, qty, line = md[:11]
        assert item == r["item"] and vendor == r["vendor"] and part == r["part_no"] and _link(link) == r["link"]
        assert fetched == r["fetched"] and cur == "USD" and per == r["price_per"]
        assert _close(_money(unit), float(r["price_usd"])) and _close(_money(line), float(r["cost_two_grippers_usd"]))
        n = int(qty.split()[0])
        assert _close(n * float(r["price_usd"]), float(r["cost_two_grippers_usd"]))  # packs x pack price
        if r["price_per"].startswith("pack of"):  # the packs cover both grippers' screws
            assert n * int(r["price_per"].split()[-1]) >= int(r["qty_two_grippers"])
        assert status == ("required" if r["kind"] == "bought" else "optional")
        assert md[-1] == "`hardware/gripper/bom.csv`"


def test_platform_rows_match_the_platform_bom() -> None:
    src = [r for r in _csv("hardware/camera-platform/bom.csv") if not r["kind"].startswith("printed")]
    rows = _md_tables("Camera platform (decision 032)")
    assert len(rows) == len(src)
    for md, r in zip(rows, src):
        status, item, vendor, part, link, fetched, unit, cur, per, qty, line = md[:11]
        assert item == r["item"] and vendor == r["vendor"] and part == r["part_no"] and _link(link) == r["link"]
        assert fetched == r["fetched"] and per == r["price_per"] and qty == f"{r['qty']} {r['unit']}"
        price = float(r["price"]) if r["price"] else None
        assert _close(_money(unit), price) and _close(_money(line), float(r["cost"]) if r["cost"] else None)
        if price is not None:
            assert cur == (r["currency"] or "CAD") and _close(price * int(r["qty"]), float(r["cost"]))
        if "until 2026-12-10" in r["notes"]:
            assert "sale until 2026-12-10" in md[12]
        if "back order" in r["notes"]:
            assert "back order" in md[12]


def test_second_arm_rows_match_the_second_arm_bom_and_upstreams_total() -> None:
    src = [r for r in _csv("hardware/second-arm/bom.csv") if not r["kind"].startswith("printed")]
    rows = _md_tables("Second AM-ARM200 arm, if its parts are not on hand")
    assert len(rows) == len(src)
    for md, r in zip(rows, src):
        status, item, vendor, part, link, fetched, unit, cur, per, qty, line, price_source = md[:12]
        assert item == r["item"] and vendor == r["vendor"] and _link(link) == r["link"] and fetched == r["fetched"]
        assert price_source == r["price_source"] and qty == f"{r['qty']} {r['unit']}"
        price = float(r["price"]) if r["price"] else None
        assert _close(_money(unit), price) and _close(_money(line), float(r["cost"]) if r["cost"] else None)
        if price is not None:
            assert cur == r["currency"] and _close(price * int(r["qty"]), float(r["cost"]))
        if r["price_source"].startswith("upstream"):  # an upstream-listed price is upstream's US column, unchanged
            assert _close(price, float(r["upstream_usd"]))
    # upstream bom.md's "Follower Total: $243.33" is the US column over the required rows (hardware/second-arm/README.md)
    req = [r for r in src if r["kind"] == "bought" and r["upstream_usd"]]
    assert round(sum(int(r["qty"]) * float(r["upstream_usd"]) for r in req), 2) == 243.33


def test_a_row_not_priced_from_a_vendor_page_does_not_read_as_fetched() -> None:
    """The second arm's rows: a fetched vendor page gets a bare date in Fetched; an upstream-listed or unpriced row says
    when upstream's bom.md was read, and that the vendor's own price is UNVERIFIED."""
    for r in _csv("hardware/second-arm/bom.csv"):
        if r["kind"].startswith("printed"):
            continue
        if r["price_source"] == "vendor page":
            assert re.fullmatch(r"\d{4}-\d\d-\d\d", r["fetched"]), r["item"]
        else:
            assert re.fullmatch(r"bom\.md read \d{4}-\d\d-\d\d", r["fetched"]), r["item"]
            assert "UNVERIFIED" in r["price_source"], r["item"]  # the vendor's own price is not known


@pytest.mark.parametrize("group", ["gripper", "platform", "arm"])
def test_an_unknown_bom_kind_is_refused_not_dropped(group: str, monkeypatch) -> None:
    from hardware import shopping_list as sl

    src = {"gripper": sl.GRIPPER, "platform": sl.PLATFORM, "arm": sl.ARM}[group]
    real = sl.read_csv

    def patched(rel: str) -> list[dict]:
        rows = real(rel)
        if rel == src:
            i = next(k for k, r in enumerate(rows) if not r["kind"].startswith("printed"))
            rows[i] = {**rows[i], "kind": "bought from a new source"}
        return rows

    monkeypatch.setattr(sl, "read_csv", patched)
    with pytest.raises(ValueError, match="unknown kind"):
        {"gripper": sl.gripper_rows, "platform": sl.platform_rows, "arm": sl.arm_rows}[group]()


def test_the_report_and_journal_split_the_usd_total_by_price_source() -> None:
    """USD 270.09 mixes fetched vendor prices with upstream's listed costs; the records say which is which."""
    from hardware import shopping_list as sl

    rows, _ = sl.all_rows()
    t = {x["group"]: x for x in sl.group_totals(rows)}
    vendor = t["gripper"]["vendor"] + t["arm"]["vendor"]
    upstream = t["arm"]["upstream"]
    total = vendor + upstream
    report = " ".join((REPO / "docs" / "report.md").read_text().split())
    assert (f"USD {total:.2f} ({vendor:.2f} at fetched vendor prices: gripper {t['gripper']['vendor']:.2f} + DFRobot "
            f"{t['arm']['vendor']:.2f}; {upstream:.2f} at upstream `bom.md`'s listed costs, not vendor pages)") in report
    journal = (REPO / "docs" / "journal" / "2026-12-05.md").read_text()
    assert f"| At vendor prices fetched by the source BOMs | {vendor:.2f} (gripper {t['gripper']['vendor']:.2f}" in journal
    assert f"| At upstream `bom.md`'s listed costs (not vendor pages) | {upstream:.2f} " in journal
    assert f"Required, at fetched prices | {total:.2f}" not in journal  # the wording review round 1 corrected


def test_sensor_rows_match_the_cost_table_and_decision_033s_option_totals() -> None:
    src = _csv("hardware/sensors/cost-table.csv")
    rows = _md_tables("Gripper sensors, optional (decision 033, Proposed: nothing recommended)")
    assert len(rows) == len(src)
    for md, r in zip(rows, src):
        option, status, item, vendor, part, link, fetched, unit, cur, per, qty, line = md[:12]
        assert option == f"`{r['option']}`" and item == r["item"] and vendor == r["vendor"] and part == r["part"]
        assert _link(link) == r["url"] and fetched == r["fetched"] and int(qty.split()[0]) == int(r["qty"])
        price = float(r["unit_usd"]) if r["unit_usd"] else None
        assert _close(_money(unit), price)
        assert _close(_money(line), None if price is None else price * int(r["qty"]))
    totals = {}
    for r in src:
        totals.setdefault(r["option"], 0.0)
        totals[r["option"]] = None if (totals[r["option"]] is None or not r["unit_usd"]) else \
            totals[r["option"]] + float(r["unit_usd"]) * int(r["qty"])
    # decision 033's cost table: $0.00, $52.20, $70.20, $72.20, $89.85, $68.05, AnySkin UNVERIFIED
    expected = {"servo": 0.0, "vcnl4040": 52.20, "vl6180x": 70.20, "vl53l4cd": 72.20, "magpad": 89.85,
                "maggap": 68.05, "anyskin": None}
    assert set(totals) == set(expected)
    for k, v in expected.items():
        assert _close(None if totals[k] is None else round(totals[k], 2), v), k
    text = _text("shopping-list.md")
    for k, v in expected.items():
        assert f"| `{k}` |" in text and (f"| {v:.2f} |" if v is not None else "| UNVERIFIED |") in text


def _regular_unit(notes: str) -> float | None:
    m = re.search(r"regular CAD (\d+\.\d\d) (each|a set|a pack)", notes)
    return float(m.group(1)) if m else None


def test_the_totals_add_up_from_the_source_boms() -> None:
    """Every number of the Totals tables, recomputed from the CSVs alone."""
    g = [r for r in _csv("hardware/gripper/bom.csv") if not r["kind"].startswith("printed")]
    p = [r for r in _csv("hardware/camera-platform/bom.csv") if not r["kind"].startswith("printed")]
    a = [r for r in _csv("hardware/second-arm/bom.csv") if not r["kind"].startswith("printed")]
    grip_req = sum(float(r["cost_two_grippers_usd"]) for r in g if r["kind"] == "bought")
    grip_opt = sum(float(r["cost_two_grippers_usd"]) for r in g if r["kind"] != "bought")
    preq = [r for r in p if r["kind"] in ("bought", "bought or on hand", "bought or borrowed") and r["cost"]]
    plat_req = sum(float(r["cost"]) for r in preq)
    plat_reg = sum(int(r["qty"]) * (_regular_unit(r["notes"]) or float(r["price"])) for r in preq)
    plat_opt = sum(float(r["cost"]) for r in p if "fallback" in r["kind"] and r["cost"])
    areq = [r for r in a if r["kind"] == "bought" and r["cost"]]
    arm_vendor = sum(float(r["cost"]) for r in areq if r["price_source"] == "vendor page")
    arm_up = sum(float(r["cost"]) for r in areq if r["price_source"].startswith("upstream"))
    arm_opt = sum(float(r["cost"]) for r in a if r["kind"] == "optional" and r["cost"])
    assert len(areq) == sum(1 for r in areq if r["price_source"] == "vendor page" or
                            r["price_source"].startswith("upstream"))
    # the source READMEs' own figures
    assert round(grip_req, 2) == 11.04  # hardware/gripper/bom.csv, under spec 2's $25 for other gripper parts
    assert round(plat_req, 2) == 281.50 and round(plat_reg, 2) == 311.40  # hardware/camera-platform/README.md

    rows = {(r[0], r[1]): r[2:] for r in _md_tables("Totals")}
    want = {("gripper", "USD"): (grip_req, 0.0, grip_req, grip_req, grip_opt),
            ("platform", "CAD"): (plat_req, 0.0, plat_req, plat_reg, plat_opt),
            ("arm", "USD"): (arm_vendor, arm_up, arm_vendor + arm_up, arm_vendor + arm_up, arm_opt)}
    assert set(rows) == set(want)
    for key, vals in want.items():
        assert [float(c) for c in rows[key]] == [round(v, 2) for v in vals], key

    text = _text("shopping-list.md")
    cur = text[text.index("| Currency | Required, all groups"):]
    usd = re.search(r"\| USD \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", cur).groups()
    cad = re.search(r"\| CAD \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", cur).groups()
    assert [float(x) for x in usd] == [round(grip_req + arm_vendor + arm_up, 2)] * 2 + [round(grip_req, 2)]
    assert [float(x) for x in cad] == [round(plat_req, 2), round(plat_reg, 2), round(plat_req, 2)]
    # every required row without a price is listed by name, in no total
    for r in [*p, *a]:
        if r["kind"] in ("bought", "bought or on hand", "bought or borrowed") and not r["cost"]:
            assert f": {r['item']} (" in text, r["item"]
    # the hand-written notes quote the same totals
    head = text[:text.index("<!-- BEGIN GENERATED")]
    assert f"USD {grip_req:.2f}" in head and f"CAD {plat_req:.2f}" in head and f"CAD {plat_reg:.2f}" in head
    assert f"USD {arm_vendor + arm_up:.2f}" in head and f"USD {arm_vendor:.2f}" in head and f"USD {arm_up:.2f}" in head
    foot = text[text.index("<!-- END GENERATED -->"):]
    assert f"CAD {plat_reg:.2f} instead of {plat_req:.2f}" in foot and f"+{plat_reg - plat_req:.2f}" in foot


def test_filament_rows_match_the_source_boms() -> None:
    rows = _md_tables("Printed parts (filament, not bought by the part)")
    g = [r for r in _csv("hardware/gripper/bom.csv") if r["kind"].startswith("printed")]
    p = [r for r in _csv("hardware/camera-platform/bom.csv") if r["kind"].startswith("printed")]
    assert [r[1] for r in rows[:len(g)]] == [r["item"] for r in g]
    for md, r in zip(rows, g):
        assert float(md[4]) == round(float(r["filament_g_per_gripper"]) * int(r["qty_two_grippers"]), 1)
    for md, r in zip(rows[len(g):], p):
        assert md[1] == r["item"] and int(md[2]) == int(r["qty"]) and float(md[4]) == float(r["filament_g"])


def test_the_generated_tables_are_fresh() -> None:
    from hardware import shopping_list as sl

    assert sl.splice(sl.DOC.read_text(), sl.render()) == sl.DOC.read_text(), "run python -m hardware.shopping_list"


# --- expected values quoted from their sources -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def c5() -> dict:
    from hardware.gripper import checks

    return checks.c5_mass(with_print_estimate=True)


def test_build_quotes_the_cads_masses(c5: dict) -> None:
    text, flat = _text("01-build.md"), _flat("01-build.md")
    bom = {r["item"]: r for r in _csv("hardware/gripper/bom.csv")}
    rows = re.findall(r"^\| [^|]+ \| `hardware/gripper/stl/(\w+)\.stl` \|.*\| ([\d.—-]+) \| ([\d.]+) \|$", text, re.M)
    assert len(rows) == 10
    solid = {r["part"]: r["solid_g"] for r in c5["new_parts"]}
    for part, solid_g, print_g in rows:
        assert float(print_g) == float(bom[part]["filament_g_per_gripper"]), part
        if part in solid:
            assert float(solid_g) == solid[part], part
        else:
            assert part == "carrier_sensor" and solid_g == "—"
    assert set(solid) <= {r[0] for r in rows}
    assert f"**{c5['solid']['new_g']:.2f} g** solid" in flat and f"**{c5['print']['new_g']:.2f} g** on the print" in flat
    assert f"{c5['solid']['stock_g']:.2f} g solid for the stock jaws" in flat
    assert f"({c5['new_hardware_g']:.1f} g at a steel prior)" in flat


def test_build_quotes_the_grippers_encoder_budget() -> None:
    prof = json.loads((REPO / "models/profiles/am-arm200-left-cloth.profile.json").read_text())
    j = next(x for x in prof["joints"] if x["jointName"] == "left_gripper")
    q_close = j["simJointRange"][1]  # the closing command, m
    ticks = round(q_close * j["ticksPerRadian"])  # ticksPerRadian holds ticks per metre on the slide (decision 031)
    full = 4096  # robot-sim: 4096 ticks per turn of the 12-bit encoder; Simulo clamps targets to [minTick, maxTick]
    top = full - 1  # the encoder's last reading: a 12-bit count runs 0..4095
    assert (j["minTick"], j["maxTick"]) == (0, full)
    reach_from_2048 = (full - j["zeroOffsetTicks"]) / j["ticksPerRadian"]
    text = _flat("01-build.md")
    assert f"**{ticks} ticks**" in text and f"at least {ticks}" in text
    assert f"**at most {top - ticks} if the reading rises as the jaw closes ({top - ticks} + {ticks} = {top})" in text
    assert f"{q_close * 1e3:.0f} mm" in text and f"{q_close / 0.0125:.2f} rad" in text
    assert f"{reach_from_2048 * 1e3:.1f} mm of travel" in text
    assert f"stop {48 - reach_from_2048 * 1e3:.1f} mm open" in text
    assert f"placeholder zero, {j['zeroOffsetTicks']}" in text
    assert f"{j['ticksPerRadian']:.0f} ticks/m" in text


def test_calibrate_quotes_the_cloth_grippers_touch_point() -> None:
    from hardware.gripper.model import TIP_POINT_F_M

    m = re.search(r"--tool-point=([-\d.]+),([-\d.]+),([-\d.]+)", _text("03-calibrate.md"))
    assert m and tuple(float(v) for v in m.groups()) == pytest.approx(TIP_POINT_F_M, abs=1e-12)


def _tier1_params() -> dict:
    return json.loads((REPO / "models/task/tier1_fold.json").read_text())["garment"]["params_m"]


def test_measure_quotes_the_garment_models_dimensions_and_mass() -> None:
    from training.garment import flat_shirt as F

    text, flat = _text("02-measure.md"), _flat("02-measure.md")
    p = _tier1_params()
    names = {"Body width": "body_width", "Body length": "body_length", "Shoulder width": "shoulder_width",
             "Sleeve length": "sleeve_length", "Sleeve opening": "sleeve_opening", "Armhole depth": "armhole_depth",
             "Collar width": "collar_width", "Front neck drop": "collar_depth", "Back neck drop": "back_collar_depth"}

    def cm(x: float) -> str:
        return f"{round(x * 100 + 1e-9, 1):.1f}"

    for label, key in names.items():
        row = next(line for line in text.splitlines() if line.startswith(f"| {label}:"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[1] == cm(p[key]), label
        assert cells[2] == f"{cm(p[key] * 0.9)} – {cm(p[key] * 1.1)}", label
    sp = F.ShirtParams(**p)
    w, length = F.flat_span(sp)
    assert f"{cm(w)} × {cm(length)}" in text
    lo, hi = F.flat_span(sp.scaled(0.9)), F.flat_span(sp.scaled(1.1))
    assert f"{cm(lo[0])} × {cm(lo[1])} – {cm(hi[0])} × {cm(hi[1])}" in text

    def shoelace(o: np.ndarray) -> float:
        x, y = o[:, 0], o[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))

    area = shoelace(F.outline(sp, "front")) + shoelace(F.outline(sp, "footprint"))  # front + back (the footprint)
    priors = json.loads((REPO / "models/cloth/material_priors.json").read_text())["parameters"]
    rho = priors["areal_density"]
    lo_rho, hi_rho = rho["range"]
    assert f"{area:.4f} m²" in flat
    assert f"{rho['value']:.3f} kg/m²" in flat and f"range {lo_rho:.4f}–{hi_rho:.3f}" in flat
    assert f"**{area * rho['value'] * 1e3:.1f} g ({area * lo_rho * 1e3:.1f}–{area * hi_rho * 1e3:.1f} g)**" in flat
    assert f"{area * 0.81 * lo_rho * 1e3:.1f}–{area * 1.21 * hi_rho * 1e3:.1f} g" in flat
    tw, tl = F.target_rect(sp).width, F.target_rect(sp).height
    assert f"{tw * 100:.1f} × {tl * 100:.1f} cm" in flat


def test_measure_quotes_the_material_priors() -> None:
    text = _flat("02-measure.md")
    P = json.loads((REPO / "models/cloth/material_priors.json").read_text())["parameters"]
    c = P["bending_length"]
    assert f"c = **{c['range'][0] * 100:.2f}–{c['range'][1] * 100:.2f} cm, nominal {c['value'] * 100:.2f} cm**" in text
    assert (f"l = 2c of **{2 * c['range'][0] * 100:.2f}–{2 * c['range'][1] * 100:.2f} cm "
            f"(nominal {2 * c['value'] * 100:.2f} cm)**") in text
    h = P["hang_elongation"]
    assert f"**{h['range'][0] * 100:.2f}–{h['range'][1] * 100:.2f}%, nominal {h['value'] * 100:.1f}%**" in text
    body = _tier1_params()["body_length"] * 100
    assert (f"**{body * h['range'][0]:.2f}–{body * h['range'][1]:.2f} cm, nominal {body * h['value']:.2f} cm**"
            in text)
    for key in ("friction_cloth_surface", "friction_cloth_cloth"):
        mu = P[key]
        lo, hi = mu["range"]
        ang = [math.degrees(math.atan(v)) for v in (lo, hi, mu["value"])]
        assert (f"**{lo:.3f}–{hi:.3f} ({ang[0]:.1f}°–{ang[1]:.1f}°), nominal {mu['value']:.3f} ({ang[2]:.1f}°)**"
                in text), key


# --- Measure's capture script, run against a fake ZED Mini --------------------------------------------------------------

def _fenced(text: str, lang: str, after: str) -> str:
    i = text.index(after)
    m = re.compile(rf"```{lang}\n(.*?)```", re.S).search(text, i)
    assert m, f"no {lang} block after {after!r}"
    return m.group(1)


def test_measures_capture_script_runs_against_a_fake_camera(tmp_path: Path, monkeypatch) -> None:
    import functools

    from real.camera import __main__ as cli
    from real.camera import service as svc
    from real.camera import synthetic as sy
    from real.camera.sources import UVCSource
    from real.depth.calibration import to_conf_text
    from test_camera_sources import FakeCapture

    text = _text("02-measure.md")
    serve = _fenced(text, "sh", "**Start the service**").replace("\\\n", " ").split()
    assert serve[:3] == ["python", "-m", "real.camera"]
    empty, calib, _ = sy.stereo_frame(sy.Scene(seed=5), "WVGA", None)
    conf = tmp_path / "SN12345.conf"
    conf.write_text(to_conf_text([calib], synthetic_ideal=True))
    root = tmp_path / "captures"
    args = [{"<index>": "1", "<session>/SN<serial>.conf": str(conf), "<session>/captures": str(root)}.get(a, a)
            for a in serve[3:]]
    assert not [a for a in args if "<" in a], args
    import cv2

    img = cv2.cvtColor(empty.sbs, cv2.COLOR_RGB2BGR)
    monkeypatch.setattr(cli, "UVCSource", functools.partial(
        UVCSource, capture_factory=lambda index: FakeCapture(True, lambda: (True, img.copy()))))
    service = cli.build(cli.make_parser().parse_args([*args, "--mode", "WVGA", "--fps", "15"]))  # WVGA: a small frame

    script = _fenced(text, "python", "**The captures**")
    scenes = re.search(r"SCENES = (\[.*?\])\n\n", script, re.S).group(1)
    assert "ws://127.0.0.1:5310" in script and svc.DEFAULT_PORT == 5310
    prompts = []
    monkeypatch.setattr(builtins, "input", lambda msg="": prompts.append(msg) or "")
    monkeypatch.setattr(getpass, "getpass", lambda msg="": service.pairing_token)
    with svc.ServiceThread(service) as st:
        exec(compile(script.replace("ws://127.0.0.1:5310", st.url), "02-measure.md", "exec"), {"__name__": "kit"})
    names = eval(scenes, {})  # the script's own list: empty-surface, board-R0, ten re-mounts, the step, four shirts
    assert len(names) == 17 and len(prompts) == 1 + len(names)
    for name in names:
        frames = (root / name / "frames.jsonl").read_text().splitlines()
        assert len(frames) == 3, name
        assert all(json.loads(f)["op"] == "observe" for f in frames)
        assert (root / name / "background.png").is_file()  # the empty surface, kept with every capture
