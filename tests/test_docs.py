"""Docs stay navigable and the design/report stay self-contained.

- no broken relative Markdown link;
- docs/ holds only the agreed top level (two PDFs, the given source of truth, ws/);
- docs/ws/design and docs/ws/report never cite internal log IDs (decisions, experiments, tasks,
  acceptance tests, requirements, sessions): their reasoning must be written out in full.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TOP_LEVEL = {"README.md", "Report.pdf", "Design.pdf", "source-of-truth", "ws"}
INTERNAL_ID = re.compile(r"\b(ADR|EXP|TC|REQ|SG)-\d+|\bT-0\d\d\b|\bS0\d\d\b")


def test_no_broken_relative_links() -> None:
    spec = importlib.util.spec_from_file_location(
        "check_doc_links", ROOT / "tools" / "check_doc_links.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    broken = mod.broken_links(ROOT)
    assert broken == [], "broken links:\n" + "\n".join(broken)


def test_docs_top_level_is_fixed() -> None:
    extra = sorted(p.name for p in DOCS.iterdir() if p.name not in TOP_LEVEL)
    assert extra == [], f"unexpected entries in docs/: {extra} (put them under docs/ws/)"


def test_design_and_report_do_not_cite_internal_ids() -> None:
    offenders: list[str] = []
    for folder in (DOCS / "ws" / "design", DOCS / "ws" / "report"):
        for tex in sorted(folder.rglob("*.tex")):
            if "generated" in tex.parts:
                continue
            for n, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
                if INTERNAL_ID.search(line):
                    offenders.append(f"{tex.relative_to(ROOT).as_posix()}:{n}: {line.strip()[:80]}")
    assert offenders == [], "internal IDs in deliverables:\n" + "\n".join(offenders)
