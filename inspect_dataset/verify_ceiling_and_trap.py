import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
PATH_A = DATA_DIR /".."/ "Device_A" / "train_data.csv"
PATH_B = DATA_DIR /".."/ "Device_B" / "train_data.csv"

df_a = pd.read_csv(PATH_A)
df_b = pd.read_csv(PATH_B)

feat_cols = [c for c in df_a.columns if c != "target"]
Xa, ya = df_a[feat_cols].to_numpy(dtype=float), df_a["target"].to_numpy()
Xb, yb = df_b[feat_cols].to_numpy(dtype=float), df_b["target"].to_numpy()

# 1. Prove the nonlinear shortcut trap on 136-265 alone
print("=== 1. SHORTCUT TRAP CHECK (COLS 136-265 ALONE) ===")
rf_trap = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_trap.fit(Xa[:, 136:266], ya)
print(f"RF trained ONLY on noisy 136-265 (A->B): {accuracy_score(yb, rf_trap.predict(Xb[:, 136:266])):.4f}")
for c in range(6):
    stds = Xb[yb == c, 136:266].std(axis=1)
    print(f"  Device B Class {c} row_std [p05, med, p95]: {np.round(np.quantile(stds, [0.05, 0.5, 0.95]), 3)}")

# 2. Clean 360-feature ceiling (0-64, 266-560)
clean_310 = np.r_[0:15, 266:561]
block_50 = np.r_[15:65]
clean_360 = np.r_[0:65, 266:561]

print("\n=== 2. TRUE CLEAN CEILING ON DEVICE B (5-FOLD CV, NO OFFSET) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for desc, cols in [("Clean 310", clean_310), ("Clean 360 (incl. raw 15-64)", clean_360)]:
    for mname, clf in [
        ("LogReg(C=1)", LogisticRegression(max_iter=1000, C=1.0)),
        ("LogReg(C=5)", LogisticRegression(max_iter=1000, C=5.0)),
        ("RBF-SVM(C=10)", SVC(C=10.0, kernel="rbf")),
        ("RBF-SVM(C=50)", SVC(C=50.0, kernel="rbf")),
        ("MLP(256,128)", MLPClassifier((256, 128), max_iter=80, early_stopping=True, random_state=42)),
    ]:
        score = cross_val_score(make_pipeline(StandardScaler(), clf), Xb[:, cols], yb, cv=cv, n_jobs=-1).mean()
        print(f"  {desc:28s} | {mname:14s} | CV_B={score:.4f}")

# 3. LODO with Single-Sample De-Offsetting of 15-64 (row-centered vs Ridge-anchored)
def row_center_360(X):
    b = X[:, block_50]
    return np.hstack([X[:, clean_310], b - b.mean(axis=1, keepdims=True)])

def ridge_deoffset_360(Xtr, Xte):
    # Fit Ridge on clean_310 -> mean(15:64) using training device
    # Note: on Device A, mean(15:64) includes +12.5, so subtracting (x_mean - pred_mean) aligns te to tr!
    reg = Ridge(alpha=10.0).fit(Xtr[:, clean_310], Xtr[:, block_50].mean(axis=1))
    # Align test block 15:64 to training block's expected row-mean (cancels ANY constant offset c)
    b_te = Xte[:, block_50] - (Xte[:, block_50].mean(axis=1, keepdims=True) - reg.predict(Xte[:, clean_310])[:, None])
    return np.hstack([Xtr[:, clean_310], Xtr[:, block_50]]), np.hstack([Xte[:, clean_310], b_te])

print("\n=== 3. LODO ON 360 FEATURES (TUNED MODELS) ===")
for mname, clf_fn in [
    ("LogReg(C=5)", lambda: LogisticRegression(max_iter=1000, C=5.0)),
    ("RBF-SVM(C=50)", lambda: SVC(C=50.0, kernel="rbf")),
    ("MLP(256,128)", lambda: MLPClassifier((256, 128), max_iter=80, early_stopping=True, random_state=42)),
]:
    rc_accs, rd_accs = [], []
    for Xtr, ytr, Xte, yte in [(Xa, ya, Xb, yb), (Xb, yb, Xa, ya)]:
        # Row-centered
        Ftr, Fte = row_center_360(Xtr), row_center_360(Xte)
        sc = StandardScaler().fit(Ftr)
        rc_accs.append(accuracy_score(yte, clf_fn().fit(sc.transform(Ftr), ytr).predict(sc.transform(Fte))))
        # Ridge-anchored de-offset
        Ftr2, Fte2 = ridge_deoffset_360(Xtr, Xte)
        sc2 = StandardScaler().fit(Ftr2)
        rd_accs.append(accuracy_score(yte, clf_fn().fit(sc2.transform(Ftr2), ytr).predict(sc2.transform(Fte2))))
    print(f"  {mname:14s} | RowCenter LODO={np.mean(rc_accs):.4f} ({rc_accs[0]:.4f}/{rc_accs[1]:.4f}) "
          f"| RidgeDeOffset LODO={np.mean(rd_accs):.4f} ({rd_accs[0]:.4f}/{rd_accs[1]:.4f})")

# 4. Stress-Test: Simulated Hidden Device C with UNSEEN +12.5 offset on cols 300:400
print("\n=== 4. SIMULATED DEVICE C STRESS TEST (+12.5 OFFSET ON UNSEEN COLS 300-399) ===")
Xb_attack = Xb.copy()
Xb_attack[:, 300:400] += 12.5

Ftr = row_center_360(Xa)
Fte_clean = row_center_360(Xb)
Fte_atk = row_center_360(Xb_attack)

sc = StandardScaler().fit(Ftr)
svm = SVC(C=50.0, kernel="rbf").fit(sc.transform(Ftr), ya)

# Naive inference under attack
acc_naive = accuracy_score(yb, svm.predict(sc.transform(Fte_atk)))

# Single-sample OOB masking defense: any raw clean_310 entry outside [-1.05, 1.05] -> set scaled value to 0.0
Z_atk_guarded = sc.transform(Fte_atk)
oob_mask = np.abs(Xb_attack[:, clean_310]) > 1.05
Z_atk_guarded[:, :len(clean_310)][oob_mask] = 0.0
acc_guarded = accuracy_score(yb, svm.predict(Z_atk_guarded))

print(f"  No attack (normal B)          : {accuracy_score(yb, svm.predict(sc.transform(Fte_clean))):.4f}")
print(f"  Attacked B (NO OOB guard)     : {acc_naive:.4f}")
print(f"  Attacked B (WITH OOB guard)   : {acc_guarded:.4f}")