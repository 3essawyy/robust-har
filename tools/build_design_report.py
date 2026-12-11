"""Build docs/Design.pdf (HLD + LLD) from docs/ws/design/main.tex, or docs/Report.pdf with --report.

    uv run poe design          # = uv run python tools/build_design_report.py

Sources: ``docs/ws/design/main.tex`` plus the chapter files in ``hld/`` and ``lld/``; diagrams
are the PNG exports of ``docs/ws/design/diagrams/*.drawio``. Output: ``docs/ws/design/main.pdf``,
copied to ``docs/Design.pdf``.

Needs Docker (image ``pandoc/latex``, which ships pdflatex), so no local LaTeX install is required.
Report mode adds a bibtex pass (needs the IEEEtran class in the image; use --image to override).
Two passes resolve the table of contents and references.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "ws" / "design"
OUT = ROOT / "docs" / "Design.pdf"
IMAGE = "pandoc/latex:latest"


REPORT = ROOT / "docs" / "ws" / "report"
REPORT_OUT = ROOT / "docs" / "Report.pdf"
PDFLATEX = "pdflatex -interaction=nonstopmode -halt-on-error main.tex"


def build(image: str, folder: Path = DESIGN, bib: bool = False) -> None:
    bib_pass = f"(bibtex main >/dev/null || true) && {PDFLATEX} >/dev/null && " if bib else ""
    script = f"{PDFLATEX} >/dev/null && {bib_pass}{PDFLATEX}"
    cmd = ["docker", "run", "--rm", "-v", f"{folder}:/data", "-w", "/data"]
    cmd += ["--entrypoint", "sh", image, "-c", script]
    subprocess.run(cmd, check=True)  # noqa: S603 (fixed image, our own files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--report", action="store_true", help="build docs/Report.pdf instead of docs/Design.pdf"
    )
    ap.add_argument(
        "--image", default=IMAGE, help="Docker image with pdflatex (default: %(default)s)"
    )
    args = ap.parse_args(argv)
    folder, target = (REPORT, REPORT_OUT) if args.report else (DESIGN, OUT)
    build(args.image, folder, bib=args.report)
    for ext in ("aux", "toc", "log", "out", "bbl", "blg"):
        (folder / f"main.{ext}").unlink(missing_ok=True)
    shutil.copyfile(folder / "main.pdf", target)
    print("wrote", target.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
