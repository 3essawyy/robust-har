"""Package clean submission archive code_[team_number].zip."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

INCLUDE_FILES = [
    "infer.py",
    "requirements.txt",
    "Dockerfile",
    "readme.md",
    "artifacts/model.pkl",
]

INCLUDE_DIRS = [
    "src",
]


def build_submission_zip(team_number: str, out_dir: Path = ROOT_DIR) -> Path:
    zip_path = out_dir / f"code_{team_number}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            src_file = ROOT_DIR / rel
            if not src_file.is_file():
                raise FileNotFoundError(f"Missing required submission file: {src_file}")
            zf.write(src_file, arcname=rel)

        for d in INCLUDE_DIRS:
            dir_path = ROOT_DIR / d
            for f in sorted(dir_path.rglob("*.py")):
                if "__pycache__" in f.parts:
                    continue
                zf.write(f, arcname=f.relative_to(ROOT_DIR).as_posix())

    print(f"Created clean submission archive: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build code_[team_number].zip.")
    parser.add_argument("--team", type=str, required=True, help="Team number/identifier.")
    args = parser.parse_args()
    build_submission_zip(args.team)


if __name__ == "__main__":
    main()
