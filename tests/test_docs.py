"""Docs stay navigable (ADR-021): no broken relative link outside docs/archive."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_broken_relative_links() -> None:
    spec = importlib.util.spec_from_file_location(
        "check_doc_links", ROOT / "tools" / "check_doc_links.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    broken, _archived = mod.broken_links(ROOT)
    assert broken == [], "broken links:\n" + "\n".join(broken)
