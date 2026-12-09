"""Extract the course dataset into ``data/`` (never committed; ADR-015).

The TA re-release (2026-11-28) is shared as a Drive folder, so there is no stable direct link:
download ``Student_Release_v2-*.zip`` by hand (SG-001), then run
``uv run har-download --archive path/to/Student_Release_v2-....zip``.
It extracts to ``data/Student_Release_v2/Device_A|Device_B``. ``.7z`` archives also work
(needs the ``research`` extra for ``py7zr``).
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

from robust_har.config import DATA_DIR, TRAIN_DIR

log = logging.getLogger(__name__)


def extract(archive: Path, out_dir: Path) -> None:
    """Extract a ``.zip`` (standard library) or ``.7z`` (optional ``py7zr``) archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
        return
    try:
        import py7zr
    except ImportError as exc:  # pragma: no cover - depends on the env
        raise SystemExit("py7zr missing: run `uv sync --extra research`") from exc
    with py7zr.SevenZipFile(archive, mode="r") as z:
        z.extractall(path=out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="the downloaded .zip (or .7z)")
    parser.add_argument("--force", action="store_true", help="re-extract even if data exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if TRAIN_DIR.exists() and not args.force:
        log.info("dataset already present at %s (use --force to re-extract)", TRAIN_DIR)
        return 0
    if args.archive is None:
        log.error("no archive given: download the TA's Student_Release_v2 zip (see SG-001), then")
        log.error("  uv run har-download --archive path/to/Student_Release_v2-....zip")
        return 1
    log.info("extracting %s -> %s", args.archive, DATA_DIR)
    extract(args.archive, DATA_DIR)
    if not TRAIN_DIR.is_dir():
        log.error("expected %s after extraction; check the archive layout", TRAIN_DIR)
        return 1
    log.info("done: %s", TRAIN_DIR)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
