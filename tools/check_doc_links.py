"""Fail if a relative Markdown link in the repo points at a file that does not exist.

    uv run python tools/check_doc_links.py

Checked: every ``*.md`` outside ``.venv``/``dist``; links of the form ``[text](path)`` that are
not URLs or pure anchors. ``docs/archive/`` is history: its links are reported but never fail.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", "venv", "node_modules", ".git", "dist", ".pytest_cache", ".mypy_cache"}
LINK = re.compile(r"\]\(([^)\s]+?)(?:#[^)\s]*)?\)")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def broken_links(root: Path = ROOT) -> tuple[list[str], list[str]]:
    """(broken links that fail, broken links inside docs/archive) as ``file: target`` strings."""
    fail: list[str] = []
    archived: list[str] = []
    for md in sorted(root.rglob("*.md")):
        if SKIP & set(md.relative_to(root).parts):
            continue
        text = CODE.sub("", md.read_text(encoding="utf-8"))
        for target in LINK.findall(text):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            if not (md.parent / target).exists():
                where = md.relative_to(root).as_posix()
                (archived if where.startswith("docs/archive/") else fail).append(
                    f"{where}: {target}"
                )
    return fail, archived


def main() -> int:
    fail, archived = broken_links()
    for line in fail:
        print("BROKEN", line)
    print(f"{len(fail)} broken link(s); {len(archived)} more inside docs/archive (not checked)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
