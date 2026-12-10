"""Phase 3 model ladder tuning across RBF-SVM, LogReg, LightGBM, and Residual MLP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import eval_gate_a_lodo, evaluate_candidate, print_report
from src.models import NumpyResidualMLP, load_device_csv
from src.preprocess import RobustHARPreprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent


def make_pipe(clf_fn: Callable[[], BaseEstimator]) -> Pipeline:
    return Pipeline([("preprocess", RobustHARPreprocessor()), ("clf", clf_fn())])


def main() -> None:
    Xa, ya = load_device_csv(ROOT_DIR / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(ROOT_DIR / "Device_B" / "train_data.csv")

    print("--- 1. Quick LODO Grid: RBF-SVM ---")
    best_svm_score = -1.0
    best_svm_cfg = (50.0, "scale")
    for C in [5.0, 10.0, 25.0, 50.0, 100.0]:
        for gamma in ["scale", 0.001, 0.002, 0.003, 0.005]:
            ga, _, _ = eval_gate_a_lodo(
                lambda C=C, g=gamma: make_pipe(lambda: SVC(C=C, kernel="rbf", gamma=g)),
                Xa,
                ya,
                Xb,
                yb,
            )
            if ga["mean_acc"] > best_svm_score:
                best_svm_score = ga["mean_acc"]
                best_svm_cfg = (C, gamma)
    print(f"Best SVM LODO: C={best_svm_cfg[0]}, gamma={best_svm_cfg[1]} -> {best_svm_score:.4f}")

    print("\n--- 2. Quick LODO Grid: L2 LogisticRegression ---")
    best_lr_score = -1.0
    best_lr_C = 1.0
    for C in [0.5, 1.0, 2.0, 5.0, 10.0]:
        ga, _, _ = eval_gate_a_lodo(
            lambda C=C: make_pipe(lambda: LogisticRegression(C=C, max_iter=1000)),
            Xa,
            ya,
            Xb,
            yb,
        )
        print(f"  LogReg(C={C}): LODO={ga['mean_acc']:.4f}")
        if ga["mean_acc"] > best_lr_score:
            best_lr_score = ga["mean_acc"]
            best_lr_C = C

    print("\n--- 3. Quick LODO Grid: LightGBM ---")
    best_lgb_score = -1.0
    best_lgb_cfg = (23, 0.35, 5.0)
    for num_leaves in [15, 23, 31]:
        for colsample in [0.25, 0.35, 0.5]:
            for reg_lambda in [1.0, 5.0]:
                ga, _, _ = eval_gate_a_lodo(
                    lambda nl=num_leaves, cs=colsample, rl=reg_lambda: make_pipe(
                        lambda: LGBMClassifier(
                            n_estimators=400,
                            learning_rate=0.05,
                            num_leaves=nl,
                            colsample_bytree=cs,
                            subsample=0.8,
                            subsample_freq=1,
                            min_child_samples=20,
                            reg_lambda=rl,
                            random_state=42,
                            n_jobs=-1,
                            verbose=-1,
                        )
                    ),
                    Xa,
                    ya,
                    Xb,
                    yb,
                )
                if ga["mean_acc"] > best_lgb_score:
                    best_lgb_score = ga["mean_acc"]
                    best_lgb_cfg = (num_leaves, colsample, reg_lambda)
    print(
        f"Best LightGBM LODO: leaves={best_lgb_cfg[0]}, colsample={best_lgb_cfg[1]}, "
        f"reg_lambda={best_lgb_cfg[2]} -> {best_lgb_score:.4f}"
    )

    # Full 4-gate comparison on top candidates + MLP ablation
    C_s, g_s = best_svm_cfg
    nl_b, cs_b, rl_b = best_lgb_cfg

    candidates: list[tuple[str, Callable[[], BaseEstimator]]] = [
        (
            f"RBF-SVM(C={C_s}, g={g_s}, prob=True)",
            lambda: make_pipe(
                lambda: SVC(C=C_s, kernel="rbf", gamma=g_s, probability=True, random_state=42)
            ),
        ),
        (
            f"RBF-SVM(C={C_s}, g={g_s}, Calib3)",
            lambda: make_pipe(
                lambda: CalibratedClassifierCV(
                    SVC(C=C_s, kernel="rbf", gamma=g_s), cv=3, method="sigmoid"
                )
            ),
        ),
        (
            f"LogReg(C={best_lr_C})",
            lambda: make_pipe(lambda: LogisticRegression(C=best_lr_C, max_iter=1000)),
        ),
        (
            f"LightGBM(nl={nl_b}, cs={cs_b}, l2={rl_b})",
            lambda: make_pipe(
                lambda: LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=nl_b,
                    colsample_bytree=cs_b,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=20,
                    reg_lambda=rl_b,
                    random_state=42,
                    n_jobs=1,  # n_jobs=1 avoids multi-thread overhead on batch-size-1 inference
                    verbose=-1,
                )
            ),
        ),
        (
            "ResMLP(LayerNorm, mask_prob=0.0)",
            lambda: make_pipe(lambda: NumpyResidualMLP(mask_prob=0.0, random_state=42)),
        ),
        (
            "ResMLP(LayerNorm, mask_prob=0.30)",
            lambda: make_pipe(lambda: NumpyResidualMLP(mask_prob=0.30, random_state=42)),
        ),
    ]

    reports = []
    for name, builder in candidates:
        rep = evaluate_candidate(name, builder, Xa, ya, Xb, yb)
        print_report(rep)
        reports.append(rep)

    out_path = ROOT_DIR / "artifacts" / "ladder_results.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nSaved full ladder results to {out_path}")


if __name__ == "__main__":
    main()
