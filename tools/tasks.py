"""Repository chores (not shipped): ``python tools/tasks.py <task>`` or ``uv run poe <task>``.

* ``package``: build ``dist/code_<team>.zip`` (team from ``HAR_TEAM`` or ``--team``): the code and
  the trained model plus the pipeline notebook, demo app, tests and report PDF; never ``data/``,
  the team workspace (``docs/``), this folder or ``CLAUDE.md``.
* ``design`` / ``report``: compile ``docs/ws/design`` or ``docs/ws/report`` (LaTeX) into
  ``docs/Design.pdf`` / ``docs/Report.pdf`` with Docker (image ``pandoc/latex``).
* ``links``: fail on a relative Markdown link that points at a missing file.
* ``space``: assemble the Hugging Face Space folder in ``dist/hf_space/``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------------ package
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


def package(team: str) -> Path:
    out = ROOT / "dist" / f"code_{team}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    items = collect()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src, arc in items:
            z.write(src, arc)
    print(f"wrote {out} ({len(items)} files, {out.stat().st_size / 1e6:.1f} MB)")
    return out


# ----------------------------------------------------------------------------- design/report
IMAGE = "pandoc/latex:latest"
PDFLATEX = "pdflatex -interaction=nonstopmode -halt-on-error main.tex"
TEX_PACKAGES = "ieeetran cleveref subcaption times courier helvetic psnfss"
"""Missing from the slim pandoc/latex image; the report's IEEE class and fonts need them."""


def build_pdf(report: bool, image: str = IMAGE) -> Path:
    """Two pdflatex passes (+ bibtex for the report) in Docker, then copy main.pdf to docs/."""
    folder = ROOT / "docs" / "ws" / ("report" if report else "design")
    target = ROOT / "docs" / ("Report.pdf" if report else "Design.pdf")
    bib = f"(bibtex main >/dev/null || true) && {PDFLATEX} >/dev/null && " if report else ""
    cmd = ["docker", "run", "--rm", "-v", f"{folder}:/data", "-w", "/data"]
    setup = f"(tlmgr install {TEX_PACKAGES} && updmap-sys) >/dev/null 2>&1; " if report else ""
    script = f"{setup}{PDFLATEX} >/dev/null && {bib}{PDFLATEX}"
    cmd += ["--entrypoint", "sh", image, "-c", script]
    subprocess.run(cmd, check=True)  # noqa: S603 (fixed image, our own files)
    for ext in ("aux", "toc", "log", "out", "bbl", "blg"):
        (folder / f"main.{ext}").unlink(missing_ok=True)
    shutil.copyfile(folder / "main.pdf", target)
    print("wrote", target.relative_to(ROOT))
    return target


# -------------------------------------------------------------------------------------- links
SKIP = {".venv", "venv", "node_modules", ".git", "dist", ".pytest_cache", ".mypy_cache"}
LINK = re.compile(r"\]\(([^)\s]+?)(?:#[^)\s]*)?\)")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def broken_links(root: Path = ROOT) -> list[str]:
    """Broken relative Markdown links as ``file: target`` (code spans and URLs ignored)."""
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


# -------------------------------------------------------------------------------------- space
def space() -> Path:
    out = ROOT / "dist" / "hf_space"
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    shutil.copy2(ROOT / "app" / "app.py", out / "app.py")
    shutil.copy2(ROOT / "app" / "README.md", out / "README.md")
    shutil.copy2(ROOT / "models" / "model.pkl", out / "models" / "model.pkl")
    shutil.copytree(
        ROOT / "src" / "robust_har",
        out / "src" / "robust_har",
        ignore=shutil.ignore_patterns("__pycache__", "evaluate.py"),
    )
    # The Space installs gradio itself (sdk); we add the pinned runtime deps.
    req = [
        ln
        for ln in (ROOT / "requirements.txt").read_text().splitlines()
        if ln and not ln.startswith(("#", " "))
    ]
    (out / "requirements.txt").write_text("\n".join(req) + "\n")
    # Container hosts (Railway) build this; a gradio-SDK Space ignores it.
    shutil.copy2(ROOT / "app" / "Dockerfile.railway", out / "Dockerfile")
    print(f"Space assembled in {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=["package", "design", "report", "links", "space"])
    ap.add_argument("--team", default=os.environ.get("HAR_TEAM", "TEAM_NN"))
    ap.add_argument("--image", default=IMAGE, help="Docker image with pdflatex")
    args = ap.parse_args(argv)
    if args.task == "package":
        package(args.team)
    elif args.task in ("design", "report"):
        build_pdf(args.task == "report", args.image)
    elif args.task == "space":
        space()
    else:
        fail = broken_links()
        for line in fail:
            print("BROKEN", line)
        print(f"{len(fail)} broken link(s)")
        return 1 if fail else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
