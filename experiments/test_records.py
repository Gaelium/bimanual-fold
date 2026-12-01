"""Integrity of the append-only records (registry and media manifest).

Union merges keep parallel appends conflict-free on a local rebase, but they can
silently duplicate lines; these checks catch that before a merge.
"""

import csv
import json
from pathlib import Path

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


def test_manifest_header_once_and_rows_well_formed() -> None:
    text = MANIFEST.read_text()
    assert text.endswith("\n"), "manifest.csv must end with a newline"
    rows = list(csv.reader(text.splitlines()))
    assert rows[0] == MANIFEST_HEADER, "manifest header changed"
    assert rows[1:].count(MANIFEST_HEADER) == 0, "manifest header duplicated"
    files = []
    for n, row in enumerate(rows[1:], start=2):
        assert len(row) == len(MANIFEST_HEADER), f"manifest.csv line {n} has {len(row)} columns"
        files.append(row[0])
    dupes = {f for f in files if files.count(f) > 1}
    assert not dupes, f"duplicate manifest files: {sorted(dupes)}"
