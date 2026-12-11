"""Fail if a relative Markdown link in the repo points at a file that does not exist.

    uv run python tools/check_doc_links.py

Checked: every ``*.md`` outside ``.venv``/``dist``; links of the form ``[text](path)`` that are
not URLs or pure anchors. Links inside code spans and fences are ignored.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", "venv", "node_modules", ".git", "dist", ".pytest_cache", ".mypy_cache"}
LINK = re.compile(r"\]\(([^)\s]+?)(?:#[^)\s]*)?\)")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def broken_links(root: Path = ROOT) -> list[str]:
    """Broken relative links as ``file: target`` strings."""
    fail: list[str] = []
    for md in sorted(root.rglob("*.md")):
        if SKIP & set(md.relative_to(root).parts):
            continue
        text = CODE.sub("", md.read_text(encoding="utf-8"))
        for target in LINK.findall(text):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            if not (md.parent / target).exists():
                fail.append(f"{md.relative_to(root).as_posix()}: {target}")
    return fail


def main() -> int:
    fail = broken_links()
    for line in fail:
        print("BROKEN", line)
    print(f"{len(fail)} broken link(s)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
