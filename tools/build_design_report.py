"""Compile the HLD and the LLD into one LaTeX report (ADR-021).

    uv run poe design          # = uv run python tools/build_design_report.py

Source: ``docs/hld.md`` and ``docs/lld/*.md`` (the Markdown is the only source; never edit the
outputs). Output, in ``docs/reports/design/``: ``design.tex``, ``design.pdf`` and
``figures/diagram-NN.pdf`` (one per Mermaid block).

Needs Docker; uses the ``pandoc/latex`` (pandoc + XeLaTeX) and ``minlag/mermaid-cli`` images, so
no local LaTeX install is required. Relative links become links to the file on GitHub.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "reports" / "design"
REPO_URL = "https://github.com/3essawyy/robust-har/blob/main"
PANDOC_IMAGE = "pandoc/latex:latest"
MERMAID_IMAGE = "minlag/mermaid-cli:latest"

LLD_ORDER = [
    "data",
    "preprocessing",
    "features",
    "models",
    "evaluation",
    "inference",
    "experiments",
    "deploy",
    "report",
]

# Latin Modern has no glyphs for these in text: math outside code, ASCII inside code.
SYMBOLS = {
    "→": (r"$\rightarrow$", "->"),
    "←": (r"$\leftarrow$", "<-"),
    "↔": (r"$\leftrightarrow$", "<->"),
    "≈": (r"$\approx$", "~"),
    "≥": (r"$\geq$", ">="),
    "≤": (r"$\leq$", "<="),
    "×": (r"$\times$", "x"),
    "±": (r"$\pm$", "+/-"),
    "γ": (r"$\gamma$", "gamma"),
    "σ": (r"$\sigma$", "sigma"),
    "μ": (r"$\mu$", "mu"),
    "Δ": (r"$\Delta$", "Delta"),
    "≠": (r"$\neq$", "!="),
    "∈": (r"$\in$", "in"),
    "√": (r"$\surd$", "sqrt"),
}
LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
CODE_SPLIT = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)
MERMAID = re.compile(r"```mermaid\n(.*?)```", re.S)


def fix_links(text: str, src: Path) -> str:
    def repl(m: re.Match[str]) -> str:
        label, target = m.group(1), m.group(2)
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
            return m.group(0)
        path, _, anchor = target.partition("#")
        rel = posixpath.normpath(posixpath.join(src.parent.relative_to(ROOT).as_posix(), path))
        if rel.startswith(".."):
            return label
        return f"[{label}]({REPO_URL}/{rel}{'#' + anchor if anchor else ''})"

    return LINK.sub(repl, text)


TEX_ESCAPE = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "#": r"\#",
    "%": r"\%",
    "&": r"\&",
    "$": r"\$",
    "^": r"\^{}",
    "~": r"\textasciitilde{}",
}


def breakable_code(code: str) -> str:
    """Inline code as raw LaTeX that may wrap after / _ . , = (plain texttt never wraps)."""
    out = "".join(TEX_ESCAPE.get(c, c) + (r"\allowbreak{}" if c in "/_.,=" else "") for c in code)
    return r"\texttt{" + out + "}"


def fix_symbols(text: str) -> str:
    parts = CODE_SPLIT.split(text)
    for i, part in enumerate(parts):
        code = i % 2 == 1
        for ch, (tex, ascii_) in SYMBOLS.items():
            part = part.replace(ch, ascii_ if code else tex)
        if code and not part.startswith("```") and "|" not in part:
            part = breakable_code(part[1:-1])
        parts[i] = part
    return "".join(parts)


def docker(image: str, args: list[str], mount: Path, entry: str | None = None) -> None:
    cmd = ["docker", "run", "--rm", "-v", f"{mount}:/data", "-w", "/data"]
    if entry:
        cmd += ["--entrypoint", entry]
    subprocess.run([*cmd, image, *args], check=True)  # noqa: S603 (fixed images and our own files)


def fit(pdf: Path) -> str:
    """Size one dimension only (both distorts): tall diagrams by height, others by width."""
    box = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", pdf.read_bytes()
    )
    if box is None:
        return "width=95%"
    x0, y0, x1, y1 = (float(v) for v in box.groups())
    # A4, 2 cm margins: text block about 17 x 25.7 cm; cap a diagram at 45 % of the height
    return "height=45%" if (y1 - y0) / (x1 - x0) > 0.45 * 25.7 / (0.95 * 17) else "width=95%"


def render_mermaid(text: str, figs: Path) -> str:
    figs.mkdir(parents=True, exist_ok=True)
    n = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal n
        n += 1
        name = f"diagram-{n:02d}"
        (figs / f"{name}.mmd").write_text(m.group(1), encoding="utf-8")
        docker(MERMAID_IMAGE, ["-i", f"/data/{name}.mmd", "-o", f"/data/{name}.pdf"], figs)
        (figs / f"{name}.mmd").unlink()
        image = f"![](figures/{name}.pdf){{ {fit(figs / f'{name}.pdf')} }}"
        begin = "```{=latex}\n\\begin{center}\n```"
        end = "```{=latex}\n\\end{center}\n```"
        return f"\n{begin}\n\n{image}\n\n{end}\n"

    return MERMAID.sub(repl, text)


def section(path: Path, top_title: str | None = None) -> str:
    text = path.read_text(encoding="utf-8")
    if top_title is not None:  # replace the file's H1 by a chapter title
        text = re.sub(r"\A# [^\n]*\n", f"# {top_title}\n", text)
    text = re.sub(r"^(#{2,} )\d+\.\s+", r"\1", text, flags=re.M)  # LaTeX numbers sections itself
    return fix_symbols(fix_links(text, path))


def assemble() -> str:
    head = f"""---
title: "Robust HAR: High-Level and Low-Level Design"
subtitle: "Release R7 (Team 4, Pattern Recognition and Neural Networks, Cairo University)"
author: "Yousef Elnaqieb, Ahmed Moselhi, Mohamed Karamallah"
date: "{date.today().isoformat()}"
documentclass: report
classoption: [a4paper, 10pt]
geometry: [margin=2cm]
toc: true
toc-depth: 2
colorlinks: true
linkcolor: blue
urlcolor: blue
header-includes:
  - \\usepackage{{float}}
  - \\floatplacement{{figure}}{{H}}
  - \\renewcommand{{\\arraystretch}}{{1.25}}
---

> Generated from `docs/hld.md` and `docs/lld/*.md` by `tools/build_design_report.py`.
> Edit the Markdown, not this document.

"""
    parts = [
        head,
        "```{=latex}\n\\part{High-Level Design}\n```\n\n",
        section(DOCS / "hld.md", "High-Level Design"),
    ]
    parts += [
        "\n\n```{=latex}\n\\part{Low-Level Design}\n```\n\n",
        section(DOCS / "lld" / "README.md", "Module index and ownership"),
    ]
    for m in LLD_ORDER:
        parts += ["\n\n", section(DOCS / "lld" / f"{m}.md")]
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex-only", action="store_true", help="write design.tex, skip the PDF")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    md = render_mermaid(assemble(), OUT / "figures")
    leftovers = sorted(
        {
            c
            for c in md
            if ord(c) > 0x24F and c not in "\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u00b7\u2022"
        }
    )
    if leftovers:
        print("warning: characters without a glyph mapping:", " ".join(leftovers), file=sys.stderr)
    (OUT / "design.md").write_text(md, encoding="utf-8", newline="\n")
    common = [
        "design.md",
        "--from",
        "markdown",
        "--top-level-division=chapter",
        "--number-sections",
        "--columns=100",
        "--pdf-engine=xelatex",
    ]
    docker(PANDOC_IMAGE, [*common, "-s", "-o", "design.tex"], OUT)
    if not args.tex_only:
        docker(PANDOC_IMAGE, [*common, "-o", "design.pdf"], OUT)
    (OUT / "design.md").unlink()
    print("wrote", os.path.relpath(OUT / ("design.tex" if args.tex_only else "design.pdf"), ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
