"""Three-Gate evaluation suite (LODO, 5-Fold Pooled CV, Device-C Stress, Latency)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.models import build_baseline_svm_pipeline, load_device_csv

ROOT_DIR = Path(__file__).resolve().parent.parent


def make_stress_attacks(seed: int = 42) -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Return the 5 synthetic Device-C unseen-shift attack transforms."""

    def atk_offset_pos(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 300:400] += 12.5
        return out

    def atk_offset_neg(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 400:521] -= 8.0
        return out

    def atk_noise_15_64(X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed + 1)
        out = X.copy()
        out[:, 15:65] += rng.normal(0.0, 3.0, size=(len(out), 50))
        return out

    def atk_combo(X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed + 2)
        out = X.copy()
        out[:, 300:380] += 12.5
        out[:, 450:530] += rng.normal(0.0, 2.5, size=(len(out), 80))
        return out

    def atk_scale_up(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 300:400] *= 1.5
        return out

    def atk_scale_down(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 300:400] *= 0.7
        return out

    return [
        ("offset_+12.5_300_399", atk_offset_pos),
        ("offset_-8.0_400_520", atk_offset_neg),
        ("noise_sigma3.0_15_64", atk_noise_15_64),
        ("combo_off+12.5_noise2.5", atk_combo),
        ("scale_1.5x_300_399", atk_scale_up),
        ("scale_0.7x_300_399", atk_scale_down),
    ]


def eval_gate_a_lodo(
    builder_fn: Callable[[], BaseEstimator],
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
) -> tuple[dict[str, float], BaseEstimator, BaseEstimator]:
    """Gate A: 2-Fold Leave-One-Device-Out (A->B and B->A)."""
    m_ab = builder_fn().fit(Xa, ya)
    pred_ab = m_ab.predict(Xb)
    acc_ab = float(accuracy_score(yb, pred_ab))
    f1_ab = float(f1_score(yb, pred_ab, average="macro"))

    m_ba = builder_fn().fit(Xb, yb)
    pred_ba = m_ba.predict(Xa)
    acc_ba = float(accuracy_score(ya, pred_ba))
    f1_ba = float(f1_score(ya, pred_ba, average="macro"))

    metrics = {
        "acc_ab": acc_ab,
        "acc_ba": acc_ba,
        "mean_acc": 0.5 * (acc_ab + acc_ba),
        "f1_ab": f1_ab,
        "f1_ba": f1_ba,
        "mean_f1": 0.5 * (f1_ab + f1_ba),
    }
    return metrics, m_ab, m_ba


def eval_gate_b_pooled_cv(
    builder_fn: Callable[[], BaseEstimator],
    X_all: np.ndarray,
    y_all: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Gate B: Stratified 5-Fold Pooled CV across all 7,209 samples."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr_idx, va_idx in cv.split(X_all, y_all):
        model = builder_fn().fit(X_all[tr_idx], y_all[tr_idx])
        pred = model.predict(X_all[va_idx])
        accs.append(float(accuracy_score(y_all[va_idx], pred)))
        f1s.append(float(f1_score(y_all[va_idx], pred, average="macro")))
    return {
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs)),
        "mean_f1": float(np.mean(f1s)),
    }


def eval_gate_c_stress(
    m_ab: BaseEstimator,
    m_ba: BaseEstimator,
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
    seed: int = 42,
) -> dict[str, float]:
    """Gate C: Simulated Hidden Device-C Stress Suite on held-out LODO folds."""
    results: dict[str, float] = {}
    for name, atk_fn in make_stress_attacks(seed=seed):
        acc_b = float(accuracy_score(yb, m_ab.predict(atk_fn(Xb))))
        acc_a = float(accuracy_score(ya, m_ba.predict(atk_fn(Xa))))
        results[name] = 0.5 * (acc_b + acc_a)
    results["mean_stress_acc"] = float(np.mean(list(results.values())))
    return results


def eval_gate_d_latency(
    builder_fn: Callable[[], BaseEstimator],
    X_all: np.ndarray,
    y_all: np.ndarray,
    n_samples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Gate D: Single-sample CPU latency benchmark (target < 5.0 ms/sample)."""
    model = builder_fn().fit(X_all, y_all)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_all), size=min(n_samples, len(X_all)), replace=False)

    # Warmup
    _ = model.predict(X_all[0:1])

    times_ms = []
    for i in idx:
        x_one = X_all[i : i + 1]
        t0 = time.perf_counter()
        _ = model.predict(x_one)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


def evaluate_candidate(
    name: str,
    builder_fn: Callable[[], BaseEstimator],
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
    n_latency_samples: int = 500,
) -> dict[str, object]:
    """Run all four gates (A, B, C, D) on a candidate model builder."""
    X_all = np.vstack([Xa, Xb])
    y_all = np.concatenate([ya, yb])

    gate_a, m_ab, m_ba = eval_gate_a_lodo(builder_fn, Xa, ya, Xb, yb)
    gate_b = eval_gate_b_pooled_cv(builder_fn, X_all, y_all)
    gate_c = eval_gate_c_stress(m_ab, m_ba, Xa, ya, Xb, yb)
    gate_d = eval_gate_d_latency(
        builder_fn, X_all, y_all, n_samples=n_latency_samples
    )

    return {
        "name": name,
        "gate_a_lodo": gate_a,
        "gate_b_pooled_cv": gate_b,
        "gate_c_stress": gate_c,
        "gate_d_latency": gate_d,
    }


def print_report(report: dict[str, object]) -> None:
    """Pretty-print a candidate evaluation report."""
    ga = report["gate_a_lodo"]
    gb = report["gate_b_pooled_cv"]
    gc = report["gate_c_stress"]
    gd = report["gate_d_latency"]

    print(f"\n=== Evaluation Report: {report['name']} ===")
    print(
        f"  Gate A (2-Fold LODO):   Acc={ga['mean_acc']:.4f} "
        f"(A->B={ga['acc_ab']:.4f}, B->A={ga['acc_ba']:.4f}) | "
        f"Macro-F1={ga['mean_f1']:.4f}"
    )
    print(
        f"  Gate B (5-Fold Pooled): Acc={gb['mean_acc']:.4f} +/- {gb['std_acc']:.4f} | "
        f"Macro-F1={gb['mean_f1']:.4f}"
    )
    print("  Gate C (Device-C Stress LODO Mean):")
    for k, v in gc.items():
        print(f"    - {k:26s}: {v:.4f}")
    status = "PASS" if gd["mean_ms"] < 5.0 else "FAIL"
    print(
        f"  Gate D (Single-Sample CPU): mean={gd['mean_ms']:.3f} ms, "
        f"p95={gd['p95_ms']:.3f} ms [{status} < 5.0 ms]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Three-Gate Evaluation Suite.")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT_DIR / "artifacts" / "eval_baseline.json",
    )
    args = parser.parse_args()

    Xa, ya = load_device_csv(args.data_root / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(args.data_root / "Device_B" / "train_data.csv")

    report = evaluate_candidate(
        name="Baseline RBF-SVM(C=50, gamma=scale)",
        builder_fn=lambda: build_baseline_svm_pipeline(C=50.0, gamma="scale"),
        Xa=Xa,
        ya=ya,
        Xb=Xb,
        yb=yb,
    )
    print_report(report)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {args.out_json}")


if __name__ == "__main__":
    main()
