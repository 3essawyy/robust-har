# Oral Discussion Walkthrough Guide

1. **4-Block Dataset Anatomy (`Device_A` vs. `Device_B`):**
   - `0–14` (15 cols) & `266–560` (295 cols): Clean `[-1, 1]` on both devices (Adversarial Validation AUC = `0.500`).
   - `15–64` (50 cols): Exact `+12.5` constant offset in `Device_A`, clean in `Device_B`; holds 7 of the top 10 `Sitting (3)` vs. `Standing (4)` discriminators.
   - `65–265` (201 cols): Synthetic zero-mean noise with $\sigma \approx y$ on both devices (Random Forest scores `75.7%` on `136–265` alone)—dropped permanently as a non-generalizing shortcut trap.

2. **Why Strictly Single-Sample Inference?**
   - Every sample `(1, 561)` is preprocessed independently with zero test-batch statistics.
   - Row-centering `b - mean(b)` on `15–64` mathematically cancels any constant device offset on a single sample.
   - Single-sample OOB guards (`|x| > 1.05` on `clean_310`, `|x_c| > 2.05` or `std(X_blk) > 1.05` on `15–64`) neutralize corrupted sensors to `0.0` in standardized space.

3. **Why LODO + 5-Fold CV + Device-C Stress Suite?**
   - 2-Fold LODO (`A->B` and `B->A`) tests cross-device generalization; 5-Fold Pooled CV prevents overfitting to 2 folds; the 6-attack Device-C Stress Suite tests unseen offsets, noise, and sensitivity scaling (`1.5x` and `0.7x`).

4. **Why the `LGB + ResMLP + SVM` Ensemble?**
   - LightGBM (`0.50`) cuts `Sitting` vs. `Standing` errors by ~40% (`114` vs. `188–190`) and achieves `98.42%` LODO.
   - LayerNorm Residual MLP (`0.10`) trained with 30% random contiguous block-masking (exported to pure NumPy, `0.241 ms/sample`) leads on `15–64` noise (`91.19%`) and `-8.0` offset (`93.70%`).
   - Combined with RBF-SVM (`0.40`), the ensemble improves Gate A (`98.52%`), Gate B (`98.81%`), and Gate C (`90.51%`) while running in `~1.15–1.95 ms/sample` inside Docker.

5. **`infer.py` Compliance:**
   - Filters `p.stem.isdigit()`, sorts numerically by `int(p.stem)`, parses CSVs (headered or headerless) *outside* `time.perf_counter()`, runs a warmup call, and writes `results.txt` (`^[0-5]$`) and `time.txt` (`^\d+\.\d{3}$`) to `Path.cwd()`.
