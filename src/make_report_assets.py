"""Generate publication-ready figures for the Overleaf report from Phase 1-3 JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.models import build_final_ensemble_pipeline, load_device_csv

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "report" / "figures"

CLASS_NAMES = [
    "Walking",
    "Upstairs",
    "Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


def plot_ablation_progression(fig_dir: Path) -> None:
    stages = [
        "Raw 561\n(Uncentered SVM)",
        "Clean-310\n(Drop 15-64 & 65-265)",
        "Row-Centered-360\n(Baseline SVM)",
        "Tuned LightGBM\n(nl=23, cs=0.5)",
        "Final Ensemble\n(LGB+MLP+SVM)",
    ]
    # Empirical LODO accuracies from EDA & Phase 1-3 JSONs
    accs = [16.60, 96.42, 97.32, 98.42, 98.52]
    colors = ["#c0392b", "#7f8c8d", "#2980b9", "#27ae60", "#1b4f72"]

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    bars = ax.bar(stages, accs, color=colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    ax.set_ylim(0, 108)
    ax.set_ylabel("2-Fold LODO Accuracy (%)")
    ax.set_title("Ablation Progression: From Raw 561 Shortcut Trap to Final Ensemble")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_progression.png")
    plt.close(fig)


def plot_model_comparison(
    ladder: list[dict],
    ensemble: list[dict],
    fig_dir: Path,
) -> None:
    selected = [
        ("RBF-SVM\n(C=100, g=1e-3)", ladder[0]),
        ("LogReg\n(C=0.5)", ladder[2]),
        ("LightGBM\n(nl=23, cs=0.5)", ladder[3]),
        ("ResMLP\n(mask=0.30)", ladder[5]),
        ("Final Ensemble\n(LGB+MLP+SVM)", ensemble[2]),
    ]
    labels = [s[0] for s in selected]
    lodo = [s[1]["gate_a_lodo"]["mean_acc"] * 100 for s in selected]
    pooled = [s[1]["gate_b_pooled_cv"]["mean_acc"] * 100 for s in selected]
    stress = [s[1]["gate_c_stress"]["mean_stress_acc"] * 100 for s in selected]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=200)
    ax.bar(x - w, lodo, w, label="Gate A: 2-Fold LODO", color="#2980b9")
    ax.bar(x, pooled, w, label="Gate B: 5-Fold Pooled CV", color="#27ae60")
    ax.bar(x + w, stress, w, label="Gate C: Device-C Stress Mean", color="#e67e22")

    ax.set_ylim(70, 102)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Ladder & Final Ensemble Across Evaluation Gates A, B, and C")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png")
    plt.close(fig)


def plot_stress_robustness(
    baseline: dict,
    ladder: list[dict],
    ensemble: list[dict],
    fig_dir: Path,
) -> None:
    attacks = [
        ("offset_+12.5_300_399", "+12.5 Off\n(300-399)"),
        ("offset_-8.0_400_520", "-8.0 Off\n(400-520)"),
        ("noise_sigma3.0_15_64", "Noise s=3.0\n(15-64)"),
        ("combo_off+12.5_noise2.5", "Combo\nOff+Noise"),
        ("scale_1.5x_300_399", "Gain 1.5x\n(300-399)"),
        ("scale_0.7x_300_399", "Gain 0.7x\n(300-399)"),
    ]
    models = [
        ("Baseline SVM (C=50)", baseline, "#7f8c8d", "--"),
        ("LightGBM (nl=23)", ladder[3], "#27ae60", "-"),
        ("ResMLP (mask=0.30)", ladder[5], "#8e44ad", "-."),
        ("Final Ensemble", ensemble[2], "#1b4f72", "-"),
    ]

    x = np.arange(len(attacks))
    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=200)
    for label, rep, color, ls in models:
        vals = [rep["gate_c_stress"][k] * 100 for k, _ in attacks]
        ax.plot(x, vals, marker="o", linewidth=2.0, linestyle=ls, color=color, label=label)

    ax.set_ylim(10, 103)
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in attacks], fontsize=8.5)
    ax.set_ylabel("LODO Accuracy Under Attack (%)")
    ax.set_title("Simulated Hidden Device-C Stress Suite (6 Unseen Perturbations)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "stress_robustness.png")
    plt.close(fig)


def plot_final_confusion_matrix(fig_dir: Path) -> None:
    Xa, ya = load_device_csv(ROOT_DIR / "Device_A" / "train_data.csv")
    Xb, yb = load_device_csv(ROOT_DIR / "Device_B" / "train_data.csv")

    p_b = build_final_ensemble_pipeline().fit(Xa, ya).predict(Xb)
    p_a = build_final_ensemble_pipeline().fit(Xb, yb).predict(Xa)
    y_true = np.concatenate([yb, ya])
    y_pred = np.concatenate([p_b, p_a])

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4, 5])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=200)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Final Ensemble 2-Fold LODO Confusion Matrix (7,209 Samples)")

    for i in range(6):
        for j in range(6):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((ROOT_DIR / "artifacts" / "eval_baseline.json").read_text())
    ladder = json.loads((ROOT_DIR / "artifacts" / "ladder_results.json").read_text())
    ensemble = json.loads((ROOT_DIR / "artifacts" / "ensemble_results.json").read_text())

    plot_ablation_progression(FIG_DIR)
    plot_model_comparison(ladder, ensemble, FIG_DIR)
    plot_stress_robustness(baseline, ladder, ensemble, FIG_DIR)
    plot_final_confusion_matrix(FIG_DIR)
    print(f"Generated 4 report figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
