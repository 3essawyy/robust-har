"""Phase 3 OOF weighted soft-voting ensemble tuning and 4-gate verification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import evaluate_candidate, print_report
from src.models import NumpyResidualMLP, WeightedSoftEnsemble, load_device_csv
from src.preprocess import RobustHARPreprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent


def _build_lgb() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", RobustHARPreprocessor()),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=23,
                    colsample_bytree=0.5,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=20,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )


def _build_mlp() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", RobustHARPreprocessor()),
            ("clf", NumpyResidualMLP(mask_prob=0.30, random_state=42)),
        ]
    )


def _build_svm() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", RobustHARPreprocessor()),
            (
                "clf",
                SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=42),
            ),
        ]
    )


def _lodo_probs(builder_fn, Xa, ya, Xb, yb) -> np.ndarray:
    p_b = builder_fn().fit(Xa, ya).predict_proba(Xb)
    p_a = builder_fn().fit(Xb, yb).predict_proba(Xa)
    return np.vstack([p_b, p_a])


def main() -> None:
    Xa, ya = load_device_csv(ROOT_DIR / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(ROOT_DIR / "Device_B" / "train_data.csv")
    y_oof = np.concatenate([yb, ya])

    print("Computing LODO OOF probabilities for LightGBM, ResMLP, and RBF-SVM...")
    p_lgb = _lodo_probs(_build_lgb, Xa, ya, Xb, yb)
    p_mlp = _lodo_probs(_build_mlp, Xa, ya, Xb, yb)
    p_svm = _lodo_probs(_build_svm, Xa, ya, Xb, yb)

    print(
        f"Single OOF Acc: LightGBM={accuracy_score(y_oof, p_lgb.argmax(1)):.4f}, "
        f"ResMLP={accuracy_score(y_oof, p_mlp.argmax(1)):.4f}, "
        f"SVM={accuracy_score(y_oof, p_svm.argmax(1)):.4f}"
    )

    # Grid search weights on simplex (step 0.05)
    best_2_w = (0.65, 0.35)
    best_2_acc = -1.0
    for w1 in np.linspace(0.1, 0.9, 17):
        w2 = 1.0 - w1
        acc = accuracy_score(y_oof, (w1 * p_lgb + w2 * p_mlp).argmax(1))
        if acc > best_2_acc:
            best_2_acc = acc
            best_2_w = (round(float(w1), 2), round(float(w2), 2))
    print(f"Best 2-model (LGB + MLP) OOF weights={best_2_w} -> LODO={best_2_acc:.4f}")

    best_3_w = (0.6, 0.25, 0.15)
    best_3_acc = -1.0
    for w1 in np.linspace(0.3, 0.8, 11):
        for w2 in np.linspace(0.1, 0.6, 11):
            w3 = 1.0 - w1 - w2
            if w3 <= 0.01:
                continue
            acc = accuracy_score(y_oof, (w1 * p_lgb + w2 * p_mlp + w3 * p_svm).argmax(1))
            if acc > best_3_acc:
                best_3_acc = acc
                best_3_w = (round(float(w1), 2), round(float(w2), 2), round(float(w3), 2))
    print(f"Best 3-model (LGB + MLP + SVM) OOF weights={best_3_w} -> LODO={best_3_acc:.4f}")

    # Full 4-gate evaluation on both ensemble candidates (plus balanced 0.6/0.4 LGB+MLP)
    candidates = [
        (
            f"Ensemble LGB+MLP ({best_2_w[0]}/{best_2_w[1]})",
            lambda: WeightedSoftEnsemble(
                [("lgb", _build_lgb(), best_2_w[0]), ("mlp", _build_mlp(), best_2_w[1])]
            ),
        ),
        (
            "Ensemble LGB+MLP (0.55/0.45)",
            lambda: WeightedSoftEnsemble(
                [("lgb", _build_lgb(), 0.55), ("mlp", _build_mlp(), 0.45)]
            ),
        ),
        (
            f"Ensemble LGB+MLP+SVM ({best_3_w[0]}/{best_3_w[1]}/{best_3_w[2]})",
            lambda: WeightedSoftEnsemble(
                [
                    ("lgb", _build_lgb(), best_3_w[0]),
                    ("mlp", _build_mlp(), best_3_w[1]),
                    ("svm", _build_svm(), best_3_w[2]),
                ]
            ),
        ),
    ]

    reports = []
    for name, builder in candidates:
        rep = evaluate_candidate(name, builder, Xa, ya, Xb, yb)
        print_report(rep)
        reports.append(rep)

    out_path = ROOT_DIR / "artifacts" / "ensemble_results.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nSaved ensemble results to {out_path}")


if __name__ == "__main__":
    main()
