"""The submission zip holds the code and the model, and nothing in it refers to repo-only files.

The zip is self-contained: a reader of ``code_<team>.zip`` never meets internal record IDs,
release nicknames or paths into the team workspace (``docs/``, ``tools/``, ``CLAUDE.md``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]

GHOSTS = re.compile(
    r"\b(?:ADR|EXP|TC|SG|PLAN)-\d{3}\b"  # decision, experiment, test-case, guide, plan records
    r"|\bREQ-[A-Z]?\d+\b"  # requirement IDs
    r"|\bT-\d{3}\b"  # tasks
    r"|\bS0\d{2}\b"  # sessions (S001...; ruff's S1xx-S7xx rule codes do not match)
    r"|(?<![A-Za-z0-9])[Rr][1-7](?![A-Za-z0-9])"  # release nicknames, also in snake_case names
    r"|\bpipe[1-7]\b|Gate-C"
    r"|\bE\d{1,2} —"  # experiment-stage prefixes
    r"|docs/(?:ws|lld|decisions|experiments|reports|sessions)\b"
    r"|CLAUDE\.md|\btools/"
    r"|\b[A-Z]:\\|/home/\w|/Users/\w"  # absolute local paths (e.g. in notebook outputs)
)
PATHS_ALLOWED = {"src/robust_har/config.py", "pyproject.toml"}
"""Tool configuration: these name the report folders and dev tools they drive, by path."""
BINARY = {".pkl", ".pdf", ".png", ".lock"}
REQUIRED = {"readme.md", "requirements.txt", "infer.py", "models/model.pkl", "Dockerfile"}


def _packager() -> ModuleType:
    path = ROOT / "tools" / "package_submission.py"
    spec = importlib.util.spec_from_file_location("package_submission", path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _items() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = _packager().collect()
    return items


def test_zip_holds_the_deliverables_and_nothing_internal() -> None:
    names = {arc for _, arc in _items()}
    assert names >= REQUIRED, f"missing: {REQUIRED - names}"
    assert any(n.startswith("src/robust_har/") for n in names)
    internal = sorted(n for n in names if n.split("/")[0] in {"docs", "tools", "data", "CLAUDE.md"})
    assert internal == []


def test_nothing_shipped_refers_to_internal_records() -> None:
    hits = []
    for src, arc in _items():
        if src.suffix in BINARY:
            continue
        for i, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
            for m in GHOSTS.finditer(line):
                if arc in PATHS_ALLOWED and m.group().startswith(("docs/", "tools/")):
                    continue
                hits.append(f"{arc}:{i}: {m.group()!r} in {line.strip()[:90]}")
    assert hits == [], "internal references in shipped files:\n" + "\n".join(hits)
