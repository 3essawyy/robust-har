"""Train the shipped model on every labelled record of both devices -> ``models/model.pkl``.

``python -m robust_har.train --train-dir … --out …`` (``src`` on ``PYTHONPATH``).
Accuracy is estimated elsewhere
(``robust_har.evaluate``) on rows the scored model never saw.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from robust_har.config import MODEL_PATH, TRAIN_DIR
from robust_har.data import load_training
from robust_har.model import LeanEnsemble, save

log = logging.getLogger(__name__)


def train(train_dir: Path = TRAIN_DIR) -> LeanEnsemble:
    ts = load_training(train_dir)
    log.info("training on %d records from devices %s", ts.X.shape[0], ts.device_names)
    return LeanEnsemble().fit(ts.X, ts.y, ts.devices)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.perf_counter()
    model = train(args.train_dir)
    seconds = time.perf_counter() - t0
    save(model, args.out, {"train_seconds": round(seconds, 2)})
    log.info("saved %s (%.2f MB) in %.1fs", args.out, args.out.stat().st_size / 1e6, seconds)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
