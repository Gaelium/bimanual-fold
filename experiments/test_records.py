"""Integrity of the append-only records (registry and media manifest).

Union merges keep parallel appends conflict-free on a local rebase, but they can
silently duplicate lines; these checks catch that before a merge.
"""

import csv
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "experiments" / "registry.jsonl"
MANIFEST = ROOT / "media" / "manifest.csv"
MANIFEST_HEADER = ["file", "date", "run_id", "bimanual_fold_commit", "robot_sim_commit", "scene", "camera", "caption"]
REQUIRED_REGISTRY_KEYS = {"run_id", "date", "kind", "phase", "bimanual_fold_commit", "robot_sim_commit", "dirty", "metrics"}


def test_registry_lines_are_unique_json_objects() -> None:
    text = REGISTRY.read_text()
    assert text == "" or text.endswith("\n"), "registry.jsonl must end with a newline"
    run_ids: list[str] = []
    for n, line in enumerate(text.splitlines(), start=1):
        assert line.strip(), f"registry.jsonl line {n} is blank"
        obj = json.loads(line)
        assert isinstance(obj, dict), f"registry.jsonl line {n} is not an object"
        missing = REQUIRED_REGISTRY_KEYS - obj.keys()
        assert not missing, f"registry.jsonl line {n} ({obj.get('run_id')}) misses {sorted(missing)}"
        run_ids.append(obj["run_id"])
    dupes = {r for r in run_ids if run_ids.count(r) > 1}
    assert not dupes, f"duplicate run_ids: {sorted(dupes)}"


def check_manifest(text: str) -> None:
    """Raise AssertionError unless ``text`` is a well-formed manifest."""
    assert text.endswith("\n"), "manifest.csv must end with a newline"
    rows = list(csv.reader(text.splitlines()))
    assert rows[0] == MANIFEST_HEADER, "manifest header changed"
    assert rows[1:].count(MANIFEST_HEADER) == 0, "manifest header duplicated"
    first = MANIFEST_HEADER[0]
    stray = [n for n, r in enumerate(rows[1:], start=2) if r and r[0] == first]
    assert not stray, f"a header row reappears as a data row at manifest.csv line(s) {stray}"
    files = []
    for n, row in enumerate(rows[1:], start=2):
        assert len(row) == len(MANIFEST_HEADER), f"manifest.csv line {n} has {len(row)} columns"
        files.append(row[0])
    dupes = {f for f in files if files.count(f) > 1}
    assert not dupes, f"duplicate manifest files: {sorted(dupes)}"


def test_manifest_header_once_and_rows_well_formed() -> None:
    check_manifest(MANIFEST.read_text())


def _manifest_text(rows: list[list[str]]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


_ROW_A = ["media/clips/a.png", "2026-12-02", "", "0" * 40, "0" * 40, "scene", "camera", "caption a"]
_ROW_B = ["media/clips/b.png", "2026-12-02", "", "0" * 40, "0" * 40, "scene", "camera", "caption b"]
# A header row a union merge could leave among the data rows: the current
# header, or an older header that survived a rename of one of its columns.
_OLD_HEADER = MANIFEST_HEADER[:-1] + ["note"]


def test_manifest_check_accepts_a_well_formed_manifest() -> None:
    check_manifest(_manifest_text([MANIFEST_HEADER, _ROW_A, _ROW_B]))


@pytest.mark.parametrize("stray_header", [MANIFEST_HEADER, _OLD_HEADER], ids=["same-header", "renamed-header"])
def test_manifest_check_rejects_a_header_row_among_the_data_rows(stray_header: list[str]) -> None:
    text = _manifest_text([MANIFEST_HEADER, _ROW_A, stray_header, _ROW_B])
    with pytest.raises(AssertionError, match="header"):
        check_manifest(text)


# Appended before the rule was enforced here; its line is append-only and its dirty flag is disclosed in
# docs/studies/placement.md section 4 (superseded by 20261202-100023-A-arm-placement, then 20261202-112528).
DIRTY_GATE_LEGACY = {"20261202-090309-A-arm-placement"}


def test_dirty_runs_decide_no_gate() -> None:
    """experiments/README.md: dirty runs never decide a gate, so a dirty line's gate is null."""
    bad = []
    for line in REGISTRY.read_text().splitlines():
        obj = json.loads(line)
        if obj.get("dirty") and obj.get("gate") is not None and obj["run_id"] not in DIRTY_GATE_LEGACY:
            bad.append(obj["run_id"])
    assert not bad, f"dirty registry lines with a gate: {bad}"
