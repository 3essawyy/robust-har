
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
PATH_A = DATA_DIR /".."/ "Device_A" / "train_data.csv"
PATH_B = DATA_DIR /".."/ "Device_B" / "train_data.csv"
LABEL_COL = None               # Set to column name/index if known, else uses last col
# -----------------------

df_a = pd.read_csv(PATH_A)
df_b = pd.read_csv(PATH_B)

if LABEL_COL is None:
    LABEL_COL = df_a.columns[-1]

print("=== 1. SCHEMA ===")
print("A shape:", df_a.shape, "| B shape:", df_b.shape)
print("Columns identical?:", list(df_a.columns) == list(df_b.columns))
print("First 5 cols:", list(df_a.columns[:5]))
print("Last 5 cols :", list(df_a.columns[-5:]))
print("Non-numeric cols in A:", df_a.select_dtypes(exclude="number").columns.tolist())

feat_cols = [c for c in df_a.columns if c != LABEL_COL]
Xa, ya = df_a[feat_cols].to_numpy(dtype=float), df_a[LABEL_COL].to_numpy()
Xb, yb = df_b[feat_cols].to_numpy(dtype=float), df_b[LABEL_COL].to_numpy()

print("\n=== 2. INTEGRITY & BOUNDS ===")
for name, X in [("A", Xa), ("B", Xb)]:
    n_nan = np.isnan(X).sum()
    n_inf = np.isinf(X).sum()
    n_const = (np.nanstd(X, axis=0) == 0).sum()
    n_dup = pd.DataFrame(X).duplicated().sum()
    out_bounds = ((X < -1.0) | (X > 1.0)).mean() * 100
    print(f"{name}: NaN={n_nan}, Inf={n_inf}, const_cols={n_const}, dups={n_dup}, "
          f"min={np.nanmin(X):.4f}, max={np.nanmax(X):.4f}, outside[-1,1]={out_bounds:.2f}%")

print("\n=== 3. CLASS COUNTS ===")
print("A:", pd.Series(ya).value_counts().sort_index().to_dict())
print("B:", pd.Series(yb).value_counts().sort_index().to_dict())

print("\n=== 4. TEMPORAL ORDERING ===")
for name, X, y in [("A", Xa, ya), ("B", Xb, yb)]:
    same_y = (y[1:] == y[:-1]).mean()
    # Lag-1 autocorrelation across first 50 non-constant features
    corrs = [np.corrcoef(X[:-1, j], X[1:, j])[0, 1] for j in range(min(50, X.shape[1]))
             if np.std(X[:, j]) > 0]
    print(f"{name}: lag1_label_match={same_y:.3f}, median_lag1_feat_corr={np.nanmedian(corrs):.3f}")

print("\n=== 5. CLASS-CONDITIONED Q-Q AFFINE FIT (A -> B) ===")
qs = np.linspace(0.1, 0.9, 9)
common_cls = pd.Series(ya).value_counts().index[0]
mask_a, mask_b = (ya == common_cls), (yb == common_cls)
r2s, slopes, intercepts = [], [], []
for j in range(Xa.shape[1]):
    qa = np.nanquantile(Xa[mask_a, j], qs)
    qb = np.nanquantile(Xb[mask_b, j], qs)
    if np.std(qa) > 1e-8 and np.std(qb) > 1e-8:
        slope, intercept = np.polyfit(qa, qb, 1)
        pred = slope * qa + intercept
        r2 = 1.0 - np.sum((qb - pred) ** 2) / np.sum((qb - qb.mean()) ** 2)
        r2s.append(r2); slopes.append(slope); intercepts.append(intercept)
print(f"Class {common_cls} | median R2={np.median(r2s):.4f} (p10={np.percentile(r2s, 10):.4f})")
print(f"Slope  (alpha): p10={np.percentile(slopes, 10):.3f}, med={np.median(slopes):.3f}, p90={np.percentile(slopes, 90):.3f}")
print(f"Offset (delta): p10={np.percentile(intercepts, 10):.3f}, med={np.median(intercepts):.3f}, p90={np.percentile(intercepts, 90):.3f}")

print("\n=== 6. QUICK LODO BASELINE vs ORACLE Z-ALIGNMENT ===")
Xa_clean, Xb_clean = np.nan_to_num(Xa), np.nan_to_num(Xb)
for direction, (Xtr, ytr, Xte, yte) in [("A->B", (Xa_clean, ya, Xb_clean, yb)),
                                         ("B->A", (Xb_clean, yb, Xa_clean, ya))]:
    sc_tr = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc_tr.transform(Xtr), ytr)
    raw_acc = accuracy_score(yte, clf.predict(sc_tr.transform(Xte)))
    oracle_acc = accuracy_score(yte, clf.predict(StandardScaler().fit_transform(Xte)))
    print(f"{direction} | Raw LODO Acc: {raw_acc:.4f} | Oracle Test-Z Acc: {oracle_acc:.4f}")