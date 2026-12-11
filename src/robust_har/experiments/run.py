"""Run the experiment suite: ``uv run poe experiments [--only eda compare …] [--quick]``.

Needs the dataset (SG-001) and the ``research`` extra. Writes
``docs/ws/report/results/*.json``, ``docs/ws/report/figures/*.{pdf,png}`` and
``docs/ws/report/generated/*.tex``.
``final`` uses the committed ``models/model.pkl`` (run ``uv run poe train`` first).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

from robust_har.experiments import (
    ablation,
    assessment,
    compare,
    eda,
    fakephones,
    final,
    robustness,
    smalln,
    stress,
    tuning,
)
from robust_har.experiments.common import Data, load_data

STAGES: dict[str, Callable[[Data, bool], dict[str, Any]]] = {
    "eda": eda.run,
    "compare": compare.run,
    "ablation": ablation.run,
    "tuning": tuning.run,
    "robustness": robustness.run,
    "smalln": smalln.run,
    "stress": stress.run,
    "fakephones": fakephones.run,
    "final": final.run,
    # EXP-011, opt-in (long; needs the `assessment` extra = torch): `--only assessment`
    "assessment": assessment.run,
}
DEFAULT_STAGES = [s for s in STAGES if s != "assessment"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(STAGES), default=DEFAULT_STAGES)
    parser.add_argument("--quick", action="store_true", help="fewer folds (smoke run)")
    args = parser.parse_args(argv)
    data = load_data()
    for name in args.only:
        t = time.perf_counter()
        print(f"[{name}]")
        STAGES[name](data, args.quick)
        print(f"[{name}] done in {time.perf_counter() - t:.1f}s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
