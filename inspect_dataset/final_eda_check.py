import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
PATH_A = DATA_DIR /".."/ "Device_A" / "train_data.csv"
PATH_B = DATA_DIR /".."/ "Device_B" / "train_data.csv"


df_a = pd.read_csv(PATH_A)
df_b = pd.read_csv(PATH_B)
feat_cols = [c for c in df_a.columns if c != "target"]

Xa, ya = df_a[feat_cols].to_numpy(dtype=float), df_a["target"].to_numpy()
Xb, yb = df_b[feat_cols].to_numpy(dtype=float), df_b["target"].to_numpy()

# 1. Exact indices of negative-correlation columns
class_means_a = np.vstack([Xa[ya == c].mean(axis=0) for c in range(6)])
class_means_b = np.vstack([Xb[yb == c].mean(axis=0) for c in range(6)])
corrs = np.array([np.corrcoef(class_means_a[:, j], class_means_b[:, j])[0, 1] for j in range(Xa.shape[1])])
neg_idx = np.where(corrs < -0.5)[0]
print("=== 1. NEGATIVE-CORRELATION COLUMNS (< -0.5) ===")
for idx in neg_idx:
    print(f"  Col {idx}: corr={corrs[idx]:.4f}")

# 2. Adversarial Validation (Can a model tell A from B on our 360 kept features?)
clean_310 = np.r_[0:15, 266:561]
block_50 = np.r_[15:65]

def make_360(X):
    b = X[:, block_50]
    return np.hstack([X[:, clean_310], b - b.mean(axis=1, keepdims=True)])

X_dom_310 = np.vstack([Xa[:, clean_310], Xb[:, clean_310]])
X_dom_360 = np.vstack([make_360(Xa), make_360(Xb)])
y_dom = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n=== 2. ADVERSARIAL VALIDATION (A vs B ROC-AUC; 0.50 = IDENTICAL) ===")
for name, Xd in [("clean_310", X_dom_310), ("clean_310 + row_centered_15_64", X_dom_360)]:
    auc_lr = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                             Xd, y_dom, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    auc_rf = cross_val_score(rf, Xd, y_dom, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    print(f"  {name:32s} | LogReg AUC={auc_lr:.4f} | RF AUC={auc_rf:.4f}")

# Print top-5 most separable cols in clean_310 if RF AUC > 0.55
rf_310 = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1).fit(X_dom_310, y_dom)
top5 = np.argsort(rf_310.feature_importances_)[::-1][:5]
print("  Top-5 device-separating cols in clean_310:",
      [(int(clean_310[i]), round(float(rf_310.feature_importances_[i]), 4)) for i in top5])

# 3. Subject-Overlap Check (Within-A 1-NN vs A->B 1-NN on clean_310)
sc = StandardScaler().fit(Xa[:, clean_310])
Za, Zb = sc.transform(Xa[:, clean_310]), sc.transform(Xb[:, clean_310])
nn_a = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(Za)
d_within = nn_a.kneighbors(Za)[0][:, 1]  # exclude self (col 0)
nn_b = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(Zb)
d_cross = nn_b.kneighbors(Za)[0][:, 0]

print("\n=== 3. SUBJECT-OVERLAP CHECK (1-NN DISTANCE ON clean_310) ===")
print(f"  Within-A 1-NN dist [p10, med, p90]: {np.round(np.quantile(d_within, [0.1, 0.5, 0.9]), 3)}")
print(f"  Cross A->B 1-NN    [p10, med, p90]: {np.round(np.quantile(d_cross,  [0.1, 0.5, 0.9]), 3)}")

# 4. Top features separating Sitting (3) vs Standing (4) inside 0-64 & 266-560
m3, m4 = (yb == 3), (yb == 4)
clean_360_idx = np.r_[0:65, 266:561]
# Standardized mean gap (Cohen's d) on clean Device B
d_vals = []
for j in clean_360_idx:
    v3, v4 = Xb[m3, j], Xb[m4, j]
    pooled_std = np.sqrt(0.5 * (v3.var() + v4.var())) + 1e-8
    d_vals.append((j, abs(v3.mean() - v4.mean()) / pooled_std))
d_vals.sort(key=lambda t: t[1], reverse=True)
print("\n=== 4. TOP-10 FEATURES SEPARATING SITTING (3) vs STANDING (4) ===")
for j, d in d_vals[:10]:
    tag = "15-64 (offset in A)" if 15 <= j <= 64 else "clean_310"
    print(f"  Col {j:3d} ({tag:19s}): Cohen's d = {d:.3f}")