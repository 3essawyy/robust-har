import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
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

def to_ranges(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return "None"
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    return ", ".join(f"{g[0]}-{g[-1]} ({len(g)})" if len(g) > 1 else f"{g[0]}" for g in groups)

eps = 1e-3
clean_a = (Xa.min(axis=0) >= -1.0 - eps) & (Xa.max(axis=0) <= 1.0 + eps)
clean_b = (Xb.min(axis=0) >= -1.0 - eps) & (Xb.max(axis=0) <= 1.0 + eps)

both_clean = clean_a & clean_b
only_a = (~clean_a) & clean_b
both_shifted = (~clean_a) & (~clean_b)
mean_diff = Xb.mean(axis=0) - Xa.mean(axis=0)  # signed: B - A

both_sh_big = both_shifted & (np.abs(mean_diff) > 1.0)
both_sh_small = both_shifted & (np.abs(mean_diff) <= 1.0)

print("=== 1. EXACT CONTIGUOUS INDEX BLOCKS ===")
print("Both clean           :", to_ranges(both_clean))
print("A-only shifted       :", to_ranges(only_a))
print("Both shifted |dM|>1  :", to_ranges(both_sh_big))
print("Both shifted |dM|<=1 :", to_ranges(both_sh_small))

print("\n=== 2. SIGNED MEAN DIFFERENCE (mean_B - mean_A) & STD PER BLOCK ===")
for name, mask in [
    ("Both clean", both_clean),
    ("A-only shifted", only_a),
    ("Both shifted |dM|>1", both_sh_big),
    ("Both shifted |dM|<=1", both_sh_small),
]:
    if mask.sum() == 0:
        continue
    dm = mean_diff[mask]
    print(f"\n[{name}] (n={mask.sum()})")
    print(f"  mean_B - mean_A : min={dm.min():.3f}, med={np.median(dm):.3f}, max={dm.max():.3f}")
    print(f"  A col means     : min={Xa[:,mask].mean(0).min():.3f}, med={np.median(Xa[:,mask].mean(0)):.3f}, max={Xa[:,mask].mean(0).max():.3f}")
    print(f"  B col means     : min={Xb[:,mask].mean(0).min():.3f}, med={np.median(Xb[:,mask].mean(0)):.3f}, max={Xb[:,mask].mean(0).max():.3f}")
    print(f"  A col stds      : min={Xa[:,mask].std(0).min():.3f}, med={np.median(Xa[:,mask].std(0)):.3f}, max={Xa[:,mask].std(0).max():.3f}")
    print(f"  B col stds      : min={Xb[:,mask].std(0).min():.3f}, med={np.median(Xb[:,mask].std(0)):.3f}, max={Xb[:,mask].std(0).max():.3f}")
    # Inspect one representative column's quantiles
    j = np.where(mask)[0][0]
    qa = np.quantile(Xa[:, j], [0, 0.1, 0.5, 0.9, 1.0])
    qb = np.quantile(Xb[:, j], [0, 0.1, 0.5, 0.9, 1.0])
    print(f"  Sample col {j:3d} A quantiles [0,10,50,90,100]: {np.round(qa, 3)}")
    print(f"  Sample col {j:3d} B quantiles [0,10,50,90,100]: {np.round(qb, 3)}")

print("\n=== 3. ROW-WISE vs COLUMN-WISE CHECK ON 'Both shifted |dM|<=1' ===")
if both_sh_small.sum() > 0:
    for name, X in [("A", Xa), ("B", Xb)]:
        sub = X[:, both_sh_small]
        row_out = ((sub < -1.0 - eps) | (sub > 1.0 + eps)).mean(axis=1)
        print(f"  {name} per-row % cols outside [-1,1]: "
              f"min={row_out.min()*100:.1f}%, p10={np.percentile(row_out,10)*100:.1f}%, "
              f"med={np.median(row_out)*100:.1f}%, p90={np.percentile(row_out,90)*100:.1f}%, max={row_out.max()*100:.1f}%")

print("\n=== 4. SIGNAL VALUE PER BLOCK (5-Fold Within-Device CV & LODO) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, mask in [
    ("All 561", np.ones(Xa.shape[1], dtype=bool)),
    ("Both clean (310)", both_clean),
    ("A-only shifted (50)", only_a),
    ("Both shifted |dM|>1", both_sh_big),
    ("Both shifted |dM|<=1", both_sh_small),
    ("Clean + Both_sh_small", both_clean | both_sh_small),
]:
    if mask.sum() == 0:
        continue
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    cv_a = cross_val_score(pipe, Xa[:, mask], ya, cv=cv, n_jobs=-1).mean()
    cv_b = cross_val_score(pipe, Xb[:, mask], yb, cv=cv, n_jobs=-1).mean()
    pipe.fit(Xa[:, mask], ya); ab = accuracy_score(yb, pipe.predict(Xb[:, mask]))
    pipe.fit(Xb[:, mask], yb); ba = accuracy_score(ya, pipe.predict(Xa[:, mask]))
    print(f"{name:24s} (n={mask.sum():3d}) | CV_A={cv_a:.4f} | CV_B={cv_b:.4f} | LODO A->B={ab:.4f} | B->A={ba:.4f}")