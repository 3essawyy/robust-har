"""Error analysis (Sitting vs Standing) and gated invariant-feature ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import eval_gate_a_lodo, eval_gate_b_pooled_cv
from src.models import NumpyResidualMLP, load_device_csv
from src.preprocess import RobustHARPreprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent


class InvariantFeatureAugmenter(BaseEstimator, TransformerMixin):
    """Append 5 offset-invariant pairwise differences to the 360-dim z-space."""

    # Indices in the 360-feature space:
    # clean_310 has 0..14 -> 0..14, and 266..560 -> 15..309
    # block_50 (15..64) -> 310..359
    # Col 41 -> 310 + (41 - 15) = 336
    # Col 50 -> 310 + (50 - 15) = 345
    # Col 53 -> 310 + (53 - 15) = 348
    # Col 451 -> 15 + (451 - 266) = 200
    # Col 559 -> 15 + (559 - 266) = 308
    # Col 560 -> 15 + (560 - 266) = 309
    PAIRS = [(336, 345), (336, 348), (345, 348), (308, 309), (200, 308)]

    def fit(self, Z: np.ndarray, y: np.ndarray | None = None) -> InvariantFeatureAugmenter:
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        diffs = [Z[:, i : i + 1] - Z[:, j : j + 1] for i, j in self.PAIRS]
        return np.hstack([Z, *diffs])


def print_sit_stand_errors(
    name: str,
    builder_fn,
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
) -> None:
    m_ab = builder_fn().fit(Xa, ya)
    p_ab = m_ab.predict(Xb)
    m_ba = builder_fn().fit(Xb, yb)
    p_ba = m_ba.predict(Xa)

    y_true = np.concatenate([yb, ya])
    y_pred = np.concatenate([p_ab, p_ba])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4, 5])
    total_err = int((y_true != y_pred).sum())
    sit_stand_err = int(cm[3, 4] + cm[4, 3])
    pct = 100.0 * sit_stand_err / max(total_err, 1)
    print(
        f"  {name:24s} | Total Err={total_err:3d}/{len(y_true)} "
        f"| Sit(3)<->Stand(4)={sit_stand_err:3d} ({pct:.1f}% of errors) "
        f"[3->4: {cm[3, 4]}, 4->3: {cm[4, 3]}]"
    )


def main() -> None:
    Xa, ya = load_device_csv(ROOT_DIR / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(ROOT_DIR / "Device_B" / "train_data.csv")
    X_all = np.vstack([Xa, Xb])
    y_all = np.concatenate([ya, yb])

    def make_lgb(aug: bool = False) -> Pipeline:
        steps = [("preprocess", RobustHARPreprocessor())]
        if aug:
            steps.append(("aug", InvariantFeatureAugmenter()))
        steps.append(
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
            )
        )
        return Pipeline(steps)

    def make_mlp(aug: bool = False) -> Pipeline:
        steps = [("preprocess", RobustHARPreprocessor())]
        if aug:
            steps.append(("aug", InvariantFeatureAugmenter()))
        steps.append(("clf", NumpyResidualMLP(mask_prob=0.30, random_state=42)))
        return Pipeline(steps)

    def make_svm() -> Pipeline:
        return Pipeline(
            [
                ("preprocess", RobustHARPreprocessor()),
                ("clf", SVC(C=100.0, kernel="rbf", gamma=0.001, probability=True, random_state=42)),
            ]
        )

    print("=== 1. LODO CONFUSION ANALYSIS: SITTING (3) vs STANDING (4) ===")
    print_sit_stand_errors("RBF-SVM(C=100,g=0.001)", make_svm, Xa, ya, Xb, yb)
    print_sit_stand_errors("LightGBM(nl=23,cs=0.5)", lambda: make_lgb(False), Xa, ya, Xb, yb)
    print_sit_stand_errors("ResMLP(mask=0.30)", lambda: make_mlp(False), Xa, ya, Xb, yb)

    print("\n=== 2. INVARIANT FEATURE ABLATION (KEEP ONLY IF LIFTS BOTH GATE A & GATE B) ===")
    for label, builder in [
        ("LightGBM Base", lambda: make_lgb(False)),
        ("LightGBM + InvDiffs", lambda: make_lgb(True)),
        ("ResMLP Base", lambda: make_mlp(False)),
        ("ResMLP + InvDiffs", lambda: make_mlp(True)),
    ]:
        ga, _, _ = eval_gate_a_lodo(builder, Xa, ya, Xb, yb)
        gb = eval_gate_b_pooled_cv(builder, X_all, y_all)
        print(
            f"  {label:20s} | Gate A LODO={ga['mean_acc']:.4f} | "
            f"Gate B 5-Fold={gb['mean_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
