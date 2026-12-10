import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
PATH_A = DATA_DIR /".."/ "Device_A" / "train_data.csv"
PATH_B = DATA_DIR /".."/ "Device_B" / "train_data.csv"

df_a = pd.read_csv(PATH_A)
df_b = pd.read_csv(PATH_B)

feat_cols = [c for c in df_a.columns if c != "target"]
Xa, ya = df_a[feat_cols].to_numpy(dtype=float), df_a["target"].to_numpy()
Xb, yb = df_b[feat_cols].to_numpy(dtype=float), df_b["target"].to_numpy()

# 1. Which columns stay inside standard [-1, 1] bounds?
eps = 1e-3
clean_a = (Xa.min(axis=0) >= -1.0 - eps) & (Xa.max(axis=0) <= 1.0 + eps)
clean_b = (Xb.min(axis=0) >= -1.0 - eps) & (Xb.max(axis=0) <= 1.0 + eps)

both_clean   = clean_a & clean_b
both_shifted = (~clean_a) & (~clean_b)
only_a_shift = (~clean_a) & clean_b
only_b_shift = clean_a & (~clean_b)

print("=== 1. COLUMN CORRUPTION OVERLAP (out of 561) ===")
print(f"Clean in BOTH A & B : {both_clean.sum()}")
print(f"Shifted in BOTH     : {both_shifted.sum()}")
print(f"Shifted in A ONLY   : {only_a_shift.sum()}")
print(f"Shifted in B ONLY   : {only_b_shift.sum()}")

print("\nFirst 20 indices shifted in A:", np.where(~clean_a)[0][:20].tolist())
print("First 20 indices shifted in B:", np.where(~clean_b)[0][:20].tolist())

# 2. Within shifted columns, are ALL rows outside [-1,1] or just sparse outliers?
print("\n=== 2. COLUMN-WIDE SHIFT vs SPARSE ROW OUTLIERS ===")
for name, X, shifted_mask in [("A", Xa, ~clean_a), ("B", Xb, ~clean_b)]:
    if shifted_mask.sum() > 0:
        frac_out = ((X[:, shifted_mask] < -1.0 - eps) | (X[:, shifted_mask] > 1.0 + eps)).mean(axis=0)
        print(f"{name} shifted cols ({shifted_mask.sum()}): % rows outside [-1,1] per col -> "
              f"min={frac_out.min()*100:.1f}%, p25={np.percentile(frac_out,25)*100:.1f}%, "
              f"med={np.median(frac_out)*100:.1f}%, max={frac_out.max()*100:.1f}%")

# 3. How much do BOTH-CLEAN columns shift vs SHIFTED columns?
print("\n=== 3. SHIFT MAGNITUDE BY COLUMN GROUP ===")
mean_diff = np.abs(Xb.mean(axis=0) - Xa.mean(axis=0))
std_ratio = Xb.std(axis=0) / (Xa.std(axis=0) + 1e-12)
for label, mask in [("Both-clean", both_clean), ("A-only shifted", only_a_shift),
                    ("B-only shifted", only_b_shift), ("Both shifted", both_shifted)]:
    if mask.sum() > 0:
        print(f"{label:15s} (n={mask.sum():3d}) | |dMean| med={np.median(mean_diff[mask]):.4f}, max={mean_diff[mask].max():.4f} | "
              f"stdRatio p10={np.percentile(std_ratio[mask],10):.3f}, med={np.median(std_ratio[mask]):.3f}, p90={np.percentile(std_ratio[mask],90):.3f}")

# 4. Check for sign flips (negative correlations between A & B class means)
class_means_a = np.vstack([Xa[ya == c].mean(axis=0) for c in range(6)])
class_means_b = np.vstack([Xb[yb == c].mean(axis=0) for c in range(6)])
sign_corrs = [np.corrcoef(class_means_a[:, j], class_means_b[:, j])[0, 1] for j in range(Xa.shape[1])]
print(f"\n=== 4. SIGN-FLIP CHECK (6-class profile corr A vs B) ===")
print(f"Negative-corr cols (< -0.5): {(np.array(sign_corrs) < -0.5).sum()} | "
      f"High positive (> 0.9): {(np.array(sign_corrs) > 0.9).sum()}")

# 5. Quick LODO accuracy using ONLY both-clean columns vs clipped all-columns
print("\n=== 5. QUICK LODO DIAGNOSTIC ===")
for desc, cols_mask in [("Both-clean cols only", both_clean), ("All cols clipped [-1,1]", np.ones(Xa.shape[1], dtype=bool))]:
    if cols_mask.sum() == 0:
        continue
    for direction, (Xtr, ytr, Xte, yte) in [("A->B", (Xa, ya, Xb, yb)), ("B->A", (Xb, yb, Xa, ya))]:
        Xtr_s, Xte_s = Xtr[:, cols_mask], Xte[:, cols_mask]
        if "clipped" in desc:
            Xtr_s, Xte_s = np.clip(Xtr_s, -1.0, 1.0), np.clip(Xte_s, -1.0, 1.0)
        sc = StandardScaler().fit(Xtr_s)
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr_s), ytr)
        acc = accuracy_score(yte, clf.predict(sc.transform(Xte_s)))
        print(f"{desc:25s} | {direction} Acc: {acc:.4f}")