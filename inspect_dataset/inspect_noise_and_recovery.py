import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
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

# 1. Inspect the per-row noise structure in 136-265
print("=== 1. PER-ROW NOISE STRUCTURE IN COLS 136-265 ===")
for name, X, y in [("A", Xa, ya), ("B", Xb, yb)]:
    sub = X[:, 136:266]
    row_out = ((sub < -1.001) | (sub > 1.001)).mean(axis=1)
    row_std = sub.std(axis=1)
    print(f"\nDevice {name} | % rows with <=5% cols out of [-1,1]: {(row_out <= 0.05).mean()*100:.1f}%")
    print(f"Device {name} | row_std quantiles [0,10,20,30,50,70,90,100]: "
          f"{np.round(np.quantile(row_std, [0, .1, .2, .3, .5, .7, .9, 1.0]), 3)}")
    print(f"Device {name} | clean-row rate (row_out<=0.05) by class:")
    for c in range(6):
        m = (y == c)
        print(f"  Class {c}: clean_rate={(row_out[m] <= 0.05).mean()*100:5.1f}% | med_row_std={np.median(row_std[m]):.3f}")

# 2. Check if 65-135 noise happens on the EXACT same rows as 136-265
sub_a_1 = Xa[:, 65:136] - 12.5
sub_a_2 = Xa[:, 136:266]
print(f"\n=== 2. ROW NOISE CORRELATION (65-135 vs 136-265) ===")
print(f"Device A corr(row_std_65_135, row_std_136_265): {np.corrcoef(sub_a_1.std(1), sub_a_2.std(1))[0,1]:.4f}")
print(f"Device B corr(row_std_65_135, row_std_136_265): {np.corrcoef(Xb[:,65:136].std(1), Xb[:,136:266].std(1))[0,1]:.4f}")

# 3. Test single-sample offset-invariant recovery of 15-64 + RBF-SVM vs LogReg
clean_idx = np.r_[0:15, 266:561]
block_15_64 = np.r_[15:65]

def build_features(X, mode):
    Xc = X[:, clean_idx]
    if mode == "clean_310":
        return Xc
    elif mode == "clean_310 + row_centered_15_64":
        b = X[:, block_15_64]
        b_centered = b - b.mean(axis=1, keepdims=True)
        return np.hstack([Xc, b_centered])
    elif mode == "clean_310 + row_zscore_15_64":
        b = X[:, block_15_64]
        b_z = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-8)
        return np.hstack([Xc, b_z])

print("\n=== 3. LODO BENCHMARK: RECOVERING 15-64 (SINGLE-SAMPLE SAFE) ===")
for mode in ["clean_310", "clean_310 + row_centered_15_64", "clean_310 + row_zscore_15_64"]:
    Fa, Fb = build_features(Xa, mode), build_features(Xb, mode)
    for model_name, clf_fn in [
        ("LogReg", lambda: LogisticRegression(max_iter=1000, C=1.0)),
        ("RBF-SVM", lambda: SVC(C=10.0, kernel="rbf")),
    ]:
        accs = []
        for Xtr, ytr, Xte, yte in [(Fa, ya, Fb, yb), (Fb, yb, Fa, ya)]:
            sc = StandardScaler().fit(Xtr)
            m = clf_fn().fit(sc.transform(Xtr), ytr)
            accs.append(accuracy_score(yte, m.predict(sc.transform(Xte))))
        print(f"{mode:32s} | {model_name:7s} | A->B={accs[0]:.4f}, B->A={accs[1]:.4f} | Mean={np.mean(accs):.4f}")

# 4. Confusion matrix on best feature set (A->B) with RBF-SVM
Fa = build_features(Xa, "clean_310 + row_centered_15_64")
Fb = build_features(Xb, "clean_310 + row_centered_15_64")
sc = StandardScaler().fit(Fa)
preds = SVC(C=10.0, kernel="rbf").fit(sc.transform(Fa), ya).predict(sc.transform(Fb))
print("\n=== 4. CONFUSION MATRIX (A->B, clean_310 + row_centered_15_64, RBF-SVM) ===")
print(confusion_matrix(yb, preds))