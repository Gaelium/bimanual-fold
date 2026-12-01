"""pyproject.toml pins equal the installed versions (decision 004)."""

from __future__ import annotations

import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pins() -> dict[str, str]:
    d = tomllib.loads(PYPROJECT.read_text())["project"]
    reqs = list(d["dependencies"]) + [r for extra in d["optional-dependencies"].values() for r in extra]
    out = {}
    for r in reqs:
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([0-9][^\s;]*)", r.strip())
        assert m, f"not an exact pin: {r!r}"
        out[m.group(1)] = m.group(2)
    return out


def test_every_dependency_is_pinned_and_commented() -> None:
    text = PYPROJECT.read_text()
    for name in _pins():
        # each pin is preceded by a one-line reason
        assert re.search(rf"#[^\n]+\n\s*\"{re.escape(name)}==", text), name


def test_installed_versions_match_pins() -> None:
    for name, ver in _pins().items():
        assert metadata.version(name) == ver, name


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 12)
