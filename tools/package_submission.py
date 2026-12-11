"""Build ``dist/code_<team>.zip``: the code and the trained model, nothing internal.

``uv run poe package`` (team number from ``HAR_TEAM`` env var or ``--team``). The zip holds
what the brief asks for (source, ``readme.md``, ``requirements.txt``, ``infer.py``,
``models/model.pkl``, ``Dockerfile``) plus the pipeline notebook, the demo app, the tests and
the report PDF. It never includes ``data/``, the team workspace (``docs/``), ``tools/`` or
``CLAUDE.md``; ``tests/test_submission.py`` checks that nothing shipped refers to them.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_FILES = [
    "infer.py",
    "requirements.txt",
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "models/model.pkl",
    "notebooks/robust_har_pipeline.ipynb",
]
RENAMED = {"README.md": "readme.md", "docs/Report.pdf": "Report.pdf"}
INCLUDE_DIRS = ["src", "tests", "app"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
EXCLUDE_FILES = {
    "tests/test_docs.py",  # checks the team workspace (docs/), which is not shipped
    "tests/test_submission.py",  # checks this packager (tools/), which is not shipped
}


def collect() -> list[tuple[Path, str]]:
    """Every (source path, path inside the zip) pair, in zip order."""
    items = [(ROOT / src, arc) for src, arc in RENAMED.items() if (ROOT / src).exists()]
    items += [(ROOT / f, f) for f in INCLUDE_FILES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            arc = p.relative_to(ROOT).as_posix()
            if p.is_file() and not EXCLUDE_PARTS & set(p.parts) and arc not in EXCLUDE_FILES:
                items.append((p, arc))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", default=os.environ.get("HAR_TEAM", "TEAM_NN"))
    args = parser.parse_args(argv)
    out = ROOT / "dist" / f"code_{args.team}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    items = collect()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src, arc in items:
            z.write(src, arc)
    print(f"wrote {out} ({len(items)} files, {out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
