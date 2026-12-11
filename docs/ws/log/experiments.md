# Experiment log

One record per question that changed (or confirmed) a design decision. Raw outputs: `docs/ws/report/results/*.json` (written by `uv run poe experiments`); figures and tables: `docs/ws/report/`.

| ID | Question | Stage | Outcome | Decision |
|---|---|---|---|---|
| [EXP-001](experiments.md#exp-001) | What is the shift between Device_B and the validation devices? | E1 + S001/S002 exploration | per-feature affine offsets; 2 devices; noise block 40–239 | ADR-004, ADR-006 |
| [EXP-002](experiments.md#exp-002) | Which model family transfers best? | E2 | see record | ADR-007 |
| [EXP-003](experiments.md#exp-003) | What does each preprocessing step buy? | E3 | see record | ADR-004, ADR-006 |
| [EXP-004](experiments.md#exp-004) | Best C / F-threshold / γ? | E4 | see record | ADR-007 |
| [EXP-005](experiments.md#exp-005) | How does accuracy degrade under controlled shifts? | E5 | see record | limitations |
| [EXP-006](experiments.md#exp-006) | Shipped model through infer.py: accuracy, errors, timing | E6 | 97.31 %; 72/83 errors Sit↔Stand | — |
| [EXP-007](experiments.md#exp-007) | How accurate are small test folders, and how do we fix them? | E7 | 74–84 % → 85–95 % for N < 100; full set unchanged | ADR-013 |
| [EXP-008](experiments.md#exp-008) | What is the real device shift, what breaks the model, and what is the honest unseen-device accuracy? | E8 | shift = one block offset; v1 12–65 % under skewed mix, v2 93–100 %; leave-one-device-out 96.4–98.1 % | ADR-014 |
| [EXP-009](experiments.md#exp-009) | Dataset v2: pool vs align, offset reference, gate; how does the shipped model do on fake phones? | E9 | ref B > ref A on every folder shape; pool-raw 31 % walking-only; LODO 97.67/97.70; big-offset phones 95.5 % natural | ADR-017 |
| [EXP-010](experiments.md#exp-010) | Four enhancement levers; why walking-only folders failed; contiguous block fill | E10 | Sit/Stand, class-conditional, augmentation rejected; fill + gate 0.15: small natural 88.9 → 92.3, big walking 84.7 → 92.2, LODO 97.71 | ADR-019 |
| [EXP-011](experiments.md#exp-011) | Does the team member's lean single-sample pipeline reproduce and beat R6? Hybrids? | E11 (`--only assessment`) | reproduced 98.49 %; + R6 corrector wins LODO and all 24 fake-phone cells; loses one tiny-offset attack; R7 = LGB+SVM + corrector, LODO 98.46, phones mean 88.0 → 96.5 | ADR-020 |
| [EXP-012](experiments.md#exp-012) | Does a block-masked trigger (switch to MLP-heavy weights only when block 15-64 is masked) fix the OOB-adaptive ensemble's combined-attack regression, and does it beat R7? | E11 (`--only assessment --candidates …`) | behind the corrector: best attack profile (noise 95.0, combo 93.9, -8 97.6) but phones mean 96.28 < 96.99 required; not adopted, R7 stays | T-036 |


<a id="exp-001"></a>

## EXP-001: Shift diagnosis (Device_B vs validation)

- **Date:** 2026-11-04 (S001 exploration, formalized as E1 in S002)
- **Code:** `src/robust_har/experiments/eda.py`; results `docs/reports/results/eda.json`
- **Decisions:** ADR-004, ADR-006

### Question
Why does a pipeline with ~98 % in-domain CV accuracy score ~55 % on validation?

### Observations
1. **Ranges.** 310 of 561 training features lie in [−1, 1] (the UCI HAR normalization); 251 don't, mostly shifted by ≈ +10 (e.g. feature 0: mean 10.28, std 0.05, identical across classes).
2. **Two validation devices.** Feature 1 is bimodal on validation (1544 values ≈ −0.7, 1544 ≈ 10.6; files 1–1545 vs 1546–3090).
3. **Affine per feature.** Fitting per-feature class-conditional means validation = a·train + b: files 1546–3090 have median slope ≈ 0.99 and intercept ≈ −10 on features 0–99; ≈ 0 intercept elsewhere. Files 1–1545: slope ≈ 1, intercept ≈ 0 on most features — yet a global-scaler SVM still scores 41 % there, so smaller per-feature gains/offsets matter too.
4. **Per-half standardization works.** Logistic regression trained on z-scored Device_B, applied to each validation half z-scored with its own stats: 93.4 % / 93.8 % (vs 64 % with the training scaler).
5. **But kernel/distance models still fail** (RBF SVM 36 %, kNN 49 %) → something else.
6. **Noise block.** kNN on 40-feature blocks *within* Device_B: blocks 40–239 at 17–25 % (chance 16.7 %), others 44–77 %. ANOVA F median ≈ 3–9 on 40–239 vs 300–1300 elsewhere; identical kurtosis (2.2) across the whole block → injected heavy noise. Logistic regression on that block alone: 72 % (weak linear signal remains).
7. **Remove it.** Dropping features with F ≤ 50 (336 kept): RBF SVM 97.0 % / 96.2 %, kNN 76 %, LDA 95 %.
8. **Device discovery.** k-means on 2-D PCA of low-F probe features: mixed validation → k = 2, silhouette 0.994, ARI 1.0 with the observed split; each half alone and training alone → k = 2 candidates only split off ~39–83 outlier records (rejected by the 5 % size rule) → k = 1.
9. **Not a permutation.** After per-domain z-scoring, every validation feature's class-mean profile is closest to the *same* training feature (no axis swaps).

### Decision
- Per-device standardization with unsupervised device discovery (ADR-004).
- Train-only ANOVA-F feature selection (ADR-006).

### Caveats
- Diagnosis used validation labels (allowed: ADR-003). The shipped *methods* themselves (clustering, F-filter) never use validation labels.

---


<a id="exp-002"></a>

## EXP-002: Model family comparison (E2)

- **Date:** 2026-11-04 (S002; final run with the shipped preprocessing)
- **Code:** `src/robust_har/experiments/compare.py`; results `docs/reports/results/compare.json`; report `tab:compare`, `fig:compare`
- **Decision:** ADR-007

### Question
With the same preprocessing (per-device z-score, clip ±3, ANOVA F > 100), which classifier family transfers best to new devices, and what does each cost per sample?

### Setup
- Each family runs with its **default** hyperparameters (`zoo.DEFAULTS`; RBF SVM C = 10 here, the shipped C = 100 comes from EXP-004).
- 5-fold in-domain CV and simulated-shift CV on Device_B. The synthetic phone has a 3σ offset on 50 % of features, gain σ 0.2, noise 0.1σ and 1 % outliers.
- Validation with adaptation and with a global scaler.
- Per-sample latency over 300 `predict_one` calls on 4 vCPU.

### Result (accuracy %)

| Model | In-domain CV | Sim.-shift CV | Val. global scaler | Val. adapted | Per device (0 / 1) | ms/sample |
|---|---|---|---|---|---|---|
| RBF SVM | 96.3 | 95.9 | 75.9 | **96.7** | 96.4 / 97.0 | 0.51 |
| Vote (RBF+lin. SVM+LR) | 95.9 | 95.4 | 82.6 | 96.4 | 96.6 / 96.2 | 1.47 |
| Logistic regression | 95.9 | 95.1 | 87.7 | 96.2 | 96.6 / 95.9 | 0.30 |
| LightGBM | 95.6 | 94.1 | 60.0 | 96.1 | 94.9 / 97.3 | 1.43 |
| Linear SVM | 95.6 | 95.1 | 75.9 | 96.1 | 96.3 / 95.8 | 0.34 |
| Extra trees | 94.2 | 91.5 | 80.1 | 95.7 | 96.1 / 95.4 | 87.82 |
| LDA (shrinkage) | 94.5 | 93.5 | 58.5 | 95.0 | 94.8 / 95.1 | 0.29 |
| MLP (256) | 94.7 | 94.4 | 86.7 | 94.2 | 94.4 / 94.0 | 0.53 |
| kNN (k=10) | 91.6 | 91.4 | 85.4 | 93.0 | 93.7 / 92.4 | 1.26 |
| QDA (reg. 0.5) | 90.9 | 91.2 | 72.5 | 92.3 | 91.7 / 92.9 | 1.54 |
| Random forest | 92.6 | 89.6 | 79.6 | 91.6 | 93.6 / 89.6 | 87.53 |
| Gaussian NB | 68.2 | 47.1 | 51.5 | 63.0 | 70.4 / 55.7 | 0.65 |

### Interpretation
- **Adaptation helps every family:** from +7.5 pp (MLP) to +36 pp (LightGBM); the RBF SVM gains 21 pp.
- **Clipping at ±3 already blunts the shift for a global scaler.** It caps how far a 10-unit offset can move a standardized feature, so LR reaches 87.7 % with no adaptation, against 64 % at clip ±8 (S002 earlier run). Adaptation is still worth +7.5 to +36 pp.
- **RBF SVM is best** on validation, simulated-shift CV and in-domain CV, at about 0.5 ms/sample.
- **The vote ensemble does not help.** It scores 96.4 % against 96.7 % for the SVM alone, at 3× the latency.
- **Trees cost about 88 ms per single-row prediction** (300 trees, thread dispatch per call), about 170× the SVM. They also transfer worse.
- **Simulated-shift CV ranks families much like validation.** 4 of the top 5 agree, and Gaussian NB, QDA and kNN sit near the bottom in both. However, it cannot see the noise-block failure (EXP-003).

### Decision
Ship the RBF SVM; tune C, γ, F-threshold and clipping in EXP-004.

---


<a id="exp-003"></a>

## EXP-003: Ablation of the preprocessing (E3)

- **Date:** 2026-11-04 (S002; final run with the shipped config)
- **Code:** `src/robust_har/experiments/ablation.py`; results `docs/reports/results/ablation.json`; report `tab:ablation`, `fig:ablation`
- **Decisions:** ADR-004, ADR-005, ADR-006 (the last two were corrected after this experiment)

### Question
What does each preprocessing step contribute to the shipped RBF SVM (C = 100, F > 100, clip ±3)?

### Result (accuracy %)

| Variant | Val. device 0 | Val. device 1 | Val. overall | Sim.-shift CV |
|---|---|---|---|---|
| Shipped pipeline | 97.2 | 97.4 | **97.3** | 95.6 |
| No per-device adaptation (global scaler) | — | — | 75.9 | 18.4 |
| No feature selection (all 561) | 31.1 | 29.1 | 30.1 | **98.2** |
| No adaptation and no selection | — | — | 24.7 | 19.7 |
| No outlier clipping | 97.0 | 96.8 | 96.9 | 94.4 |
| Robust scaling (median/IQR) | 96.2 | 97.1 | 96.7 | 95.4 |
| Mutual-information top-315 | 81.4 | 80.6 | 81.0 | 96.2 |
| + PCA (95 % variance) | 95.1 | 96.1 | 95.6 | 93.8 |
| + LDA projection (5-D) | 95.6 | 96.2 | 95.9 | 58.2 |

"—": without adaptation the validation set is treated as one domain.

### Interpretation
- **Both core steps are necessary, and only their combination works.**
  - Adaptation alone, with all features, gives 30.1 %.
  - Selection alone, with a global scaler, gives 75.9 %.
  - Neither gives 24.7 %. That pipeline scores **99.1 % in in-domain 5-fold CV** (measured in S002), the clearest illustration of the problem.
- **Why the combination matters:** after per-device z-scoring, the ~246 noise-dominated dimensions have the same unit variance as the informative ones and dominate RBF distances. Removing them only helps once the offsets are gone.
- **Clipping (±3) adds 0.4 pp.** Robust median/IQR scaling is 0.6 pp lower here, but more outlier-proof (EXP-005).
- **Mutual information fails (81.0 %).** Its top 315 include 36 features that ANOVA drops, 32 of them from the noise block. MI detects non-linear dependence that survives heavy noise and doesn't transfer. ANOVA's between/within variance ratio picks transferable, linearly separable signal. ADR-006 was corrected; it had claimed similar accuracy.
- **Reduction doesn't pay.** PCA costs 1.7 pp. The LDA projection holds on validation (95.9 %) but breaks under synthetic shift (58.2 %).
- **Blind spot of simulated-shift CV.** It rates "no selection" at 98.2 %, the best of all variants, while validation gives 30.1 %. The synthetic phone (offsets, gains, i.i.d.-like noise) does not reproduce what makes the noise block non-transferable. Simulated-shift CV is evidence about calibration robustness only. The selection decision rests on the train-only diagnosis (EXP-001: kNN at chance on the block within Device_B) and on validation.

### Decision
Keep the shipped pipeline. Document the blind spot in ADR-005/006 and in the report.

---


<a id="exp-004"></a>

## EXP-004: Hyperparameter tuning of the RBF SVM (E4)

- **Date:** 2026-11-04 (S002)
- **Code:** `src/robust_har/experiments/tuning.py`; results `docs/reports/results/tuning.json`; report `fig:tuning`, `tab:clip`
- **Decision:** ADR-007

### Question
Which C, ANOVA threshold, γ and outlier clip should the shipped model use, and how sensitive is the result to them?

### Procedure (as it happened)
1. First pass at clip ±8: the C × F grid picked **C = 100, F > 100** (97.06 %).
2. The robustness study (EXP-005) then showed the adapted pipeline was fragile to outlier records, so a clip × scaling sweep was added at C = 100, F > 100. **Clip ±3** was chosen (97.31 %).
3. Final re-run of the whole stage at clip ±3: the C × F grid again picks C = 100, F > 100, and the clip sweep again picks ±3. The configuration is a fixed point of the procedure.

Selection rule (ADR-005): highest validation accuracy. Ties within 0.2 pp go to the higher simulated-shift CV, then to the simpler model.

### Result: C × F grid at clip ±3 — validation % / simulated-shift CV % (3-fold)

| C \ F > | 10 | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|
| 1 | 88.2 / 94.8 | 95.5 / 94.8 | 95.7 / 94.5 | 95.4 / 94.1 | 94.6 / 93.0 | 94.5 / 92.8 |
| 3 | 86.2 / 95.9 | 96.5 / 95.8 | 96.6 / 95.6 | 96.5 / 95.3 | 96.0 / 93.9 | 95.7 / 94.4 |
| 10 | 84.7 / 96.2 | 96.7 / 96.0 | 97.0 / 95.9 | 96.7 / 96.0 | 96.7 / 94.9 | 96.5 / 94.8 |
| 30 | 84.7 / 96.1 | 96.8 / 96.2 | 97.1 / 95.8 | 97.0 / 96.2 | 97.0 / 95.3 | 96.7 / 95.0 |
| 100 | 84.7 / 96.1 | 96.8 / 95.9 | 97.0 / 95.7 | **97.3 / 96.2** | 97.1 / 95.0 | 96.9 / 95.1 |

**γ sweep at C = 100, F > 100** (multiplier of `scale`): ×0.25 → 96.9 · ×0.5 → 97.0 · **×1 → 97.3** · ×2 → 96.9 · ×4 → 95.4.

**Clip × scaling at C = 100, F > 100:**

| Scaling | ±2 | ±3 | ±4 | ±5 | ±8 |
|---|---|---|---|---|---|
| z-score, validation | 97.38 | **97.31** | 97.25 | 97.25 | 97.06 |
| z-score, sim.-shift CV | 96.14 | **96.20** | 95.95 | 96.00 | 95.53 |
| robust, validation | 96.57 | 96.67 | 96.73 | 96.76 | 96.60 |
| robust, sim.-shift CV | 94.48 | 94.67 | 94.92 | 94.62 | 93.95 |

Rule: the best validation is ±2 (97.38). ±3, ±4 and ±5 fall within 0.2 pp, and ±3 has the best simulated-shift CV, so ±3 is chosen.

### Interpretation
- **F > 10 is too permissive.** It keeps part of the noise block, and validation drops to 85–88 %. Simulated-shift CV, blind to this (EXP-003), even prefers it.
- **Plateau.** For F ∈ [25, 400] and C ≥ 3, validation is 95.7–97.3 %. The optimum is broad, not a sharp artefact.
- **Larger C helps slightly.** Device-standardized features support a harder margin.
- **γ = `scale`** is already optimal.
- **z-score beats robust scaling on the real devices** by 0.5–0.8 pp at every clip, although robust is more outlier-proof (EXP-005).
- **Selection bias.** The shipped config beats the untuned default (C = 10, F > 50, clip ±8: 96.7 %) by 0.6 pp, about 19 of 3090 files. That is of the same order as the optimism that selecting on validation introduces, as stated in the report.

### Decision
C = 100, F > 100, γ = `scale`, z-score, clip ±3 (ADR-007): validation **97.31 %** through `infer.py`.

---


<a id="exp-005"></a>

## EXP-005: Robustness under controlled synthetic shifts (E5)

- **Date:** 2026-11-04 (S002; final run with the shipped config)
- **Code:** `src/robust_har/experiments/robustness.py`; results `docs/reports/results/robustness.json`; report `fig:robust`
- **Decisions:** ADR-007 (clip ±3 adopted because of this experiment), limitations in the report

### Question
How does accuracy degrade when one shift factor grows, with per-device adaptation vs a global scaler?

### Setup
- Stratified 80/20 split of Device_B; both pipelines are trained on the 80 %.
- The held-out 20 % goes through `apply_shift` with one factor varied at a time (seed 1).
- Offsets are applied to 50 % of features.

### Result (accuracy %)

| Factor | Values | Adapted (shipped) | Global scaler |
|---|---|---|---|
| Offset (× std) | 0, 0.5, 1, 2, 5, 10, 20 | 96.1 at every value | 95.7, 95.6, 91.1, **38.3**, 20.9, 13.7, 13.7 |
| Log-gain σ | 0, 0.1, 0.2, 0.4, 0.8 | 96.1 at every value | 95.7, 96.0, 95.8, 95.7, 92.9 |
| Additive noise (× std) | 0, 0.1, 0.25, 0.5, 1.0 | 96.1, 95.7, 94.5, 90.4, 77.9 | 95.7, 95.6, 94.0, 90.7, 67.1 |
| Outlier-record rate | 0, 0.01, 0.05, 0.1, 0.2 | 96.1, 95.3, 94.3, 92.4, **85.3** | 95.7, 95.7, 95.7, 95.7, 95.4 |

### Interpretation
- **Offsets and gains:** adaptation makes accuracy exactly invariant, as the algebra predicts. The global scaler collapses from offsets of 2σ upward, below chance by 10σ.
- **Noise** degrades both. Adaptation removes no noise but is somewhat more tolerant at high noise (77.9 vs 67.1 %).
- **Outlier records: a genuine weakness of adaptation.** Outliers contaminate the device's own mean/std, which shifts and squashes every record. The global scaler's statistics come from clean training data. Clip ±3 reduced the damage (76.6 → 85.3 % at 20 % outliers, compared with ±8) but did not close the gap. Robust median/IQR statistics reach about 91 % (S002 check) at a 0.6 pp validation cost (EXP-004).

### Consequences
- Report limitation: devices with many corrupted records degrade adapted accuracy. Mitigations, in order: robust statistics; trimmed statistics (drop records with extreme probe z before estimating); per-record outlier detection.

---


<a id="exp-006"></a>

## EXP-006: Shipped model through the real infer.py path (E6)

- **Date:** 2026-11-04 (S002)
- **Code:** `src/robust_har/experiments/final.py` (calls `robust_har.inference.predictor.run`); results `docs/reports/results/final.json`; report `tab:per_class`, `fig:confusion`, `fig:timing`
- **Cross-checks:** `python infer.py …` + `poe score` (97.31 %), Docker run (TC-010), `tests/test_dataset.py`

### Result
- **Accuracy 97.31 %**, macro-F1 97.42 %. Discovered devices: 97.2 % (files 1–1545) and 97.4 % (1546–3090).
- **Timing** (charged per sample, amortized adaptation included): mean 0.49 ms, p95 0.62 ms, max 4.8 ms. Adaptation took 0.28 s for 3090 files; the timed total is 1.50 s (1.25 s after rounding each line to 3 decimals).

| Activity | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 Walking | 99.2 | 99.2 | 99.2 | 526 |
| 1 Walking Upstairs | 99.6 | 99.0 | 99.3 | 482 |
| 2 Walking Downstairs | 98.8 | 99.5 | 99.1 | 402 |
| 3 Sitting | 91.9 | 94.4 | 93.1 | 517 |
| 4 Standing | 94.9 | 92.6 | 93.7 | 582 |
| 5 Laying | 100.0 | 100.0 | 100.0 | 581 |

Confusion matrix (rows = true): `[[522,2,2,0,0,0],[2,477,3,0,0,0],[2,0,400,0,0,0],[0,0,0,488,29,0],[0,0,0,43,539,0],[0,0,0,0,0,581]]`

### Error analysis
- **83 errors in total.** 72 of them (87 %) are Sitting ↔ Standing (29 Sitting → Standing, 43 Standing → Sitting). Both are static upright postures with nearly identical acceleration statistics; only a subtle trunk/thigh angle difference reaches the phone. This is the classic UCI-HAR confusion.
- **Zero dynamic ↔ static confusions**; the other 11 errors are among the three walking classes.
- **Laying is perfect.** Its gravity orientation is unique.
- **The failure mode is shared across devices** (97.2 vs 97.4 %), so it is a feature-set limitation, not a device effect.

### Rounding note
At 3 decimals, sub-0.5 ms samples are written as `0.000`. This is faithful to the brief's rounding rule. The unrounded total is in the logs and the report.

---


<a id="exp-007"></a>

## EXP-007: Small test folders (E7)

- **Date:** 2026-11-05 (S003)
- **Code:** `src/robust_har/experiments/smalln.py`; results `docs/reports/results/smalln.json`; report `fig:smalln`
- **Decision:** ADR-013

### Question
How accurate is `infer.py` when the test folder has few files, and how do we fix it?

### Setup
- Random subsets of the validation set with N ∈ {1, 5, 10, 20, 30, 45, 60, 100, 200} files.
- **Mixed** draws come from both devices; **single** draws come from one device.
- 100 draws per N below 100, 20 draws otherwise. Seed 0.
- The full-validation accuracy of every variant is asserted unchanged (97.31 %).

### Result (accuracy %)

| N | 1 | 5 | 10 | 20 | 30 | 45 | 60 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| **Mixed**, S002 (no fallback, min 30) | 77.0 | 76.4 | 74.0 | 75.4 | 80.5 | 81.9 | 84.3 | 96.2 | 96.7 |
| Mixed, + LR fallback, min 30 | 91.0 | 87.2 | 87.3 | 87.8 | 80.5 | 81.9 | 84.3 | 96.2 | 96.7 |
| **Mixed, shipped (fallback, min 5/12)** | **91.0** | **87.2** | **87.3** | 87.5 | **91.4** | **94.1** | **94.7** | 96.2 | 96.7 |
| **Single**, S002 | 72.0 | 74.8 | 73.6 | 77.4 | 94.6 | 95.6 | 96.0 | 96.7 | 97.1 |
| Single, + LR fallback, min 30 | 88.0 | 88.2 | 85.3 | 89.0 | 94.6 | 95.6 | 96.0 | 96.7 | 97.1 |
| **Single, shipped** | **88.0** | **88.2** | 85.3 | **93.4** | 94.6 | 95.6 | 96.0 | 96.7 | 97.1 |

Supporting sweep, `min_stats_size` with clusters from 5 records (S003, 100 draws, N = 5…45):

| min stats | 10 | 12 | 15 | 20 |
|---|---|---|---|---|
| Mixed, N = 10 | 78.0 | **87.0** | 87.0 | 87.0 |
| Single, N = 10 | 87.8 | 85.6 | 85.6 | 85.6 |
| Mixed, N = 30 | 91.7 | **91.8** | 91.2 | 88.1 |

### Interpretation
- **Fallback (N < 30).** With S002 settings, small folders used training statistics with the RBF SVM: about 75 %. Logistic regression on the same features scores about 88 %, because a linear model tolerates residual calibration offsets far better than the RBF kernel.
- **Lower minimums (N 20–60, mixed).** With a 30-per-cluster minimum a mixed folder of 30–60 files could not be split, so one set of statistics was computed over two phones (80–84 %). Splitting from 5 records per cluster recovers 91–95 %.
- **Statistics minimum = 12, not 10.** At 10, a mixed 10-file folder (unsplittable) used its own mixed statistics (78 %). At 12 it uses the fallback (87 %). The cost is −2.2 pp on single-device 10-file folders.
- **N ≥ 100 and the full set are unchanged**: the 5 %-of-N rule dominates the minimum there.
- **Weakest remaining band:** 10–20 files (85–88 %).

### Decision
Ship clusters ≥ 5, statistics ≥ 12, LR fallback (ADR-013).

---


<a id="exp-008"></a>

## EXP-008: Audit of the data and the approach; stress scenarios; leave-one-device-out (E8)

- **Date:** 2026-11-16 (S004)
- **Code:** `src/robust_har/experiments/stress.py` (`uv run har-experiments --only stress`); results `docs/reports/results/stress.json`
- **Decisions:** ADR-014 (replaces batch adaptation as the default route)
- **Models compared (both trained on Device_B only):** `v1` = the S003 model (tag `v1-webchat-baseline`); `v2` = the model shipped after this session.

### Questions
1. What exactly is the device shift in the released data?
2. Which hidden-test folders would break the S003 model?
3. What is an honest accuracy estimate on a device the model never saw?

### 1. Data facts (measured, not assumed)
- **No missing values**, classes roughly balanced in all three sets, file order is **shuffled** (about 1300 label changes in 1545 files), no near-duplicate records between sets.
- **The only device effect is a constant +10 on features 0-100.** Device_B and validation files 1-1545 carry it; files 1546-3090 do not. Class-conditional fit against Device_B, selected features:
  - files 1-1545: slope 0.99, offset 0.00 (max 0.08 within-class std). Same calibration as Device_B.
  - files 1546-3090: slope 0.99, offset -10.00 +/- 0.01 on the 36 selected features inside 0-100, 0.00 elsewhere.
- No gain differences, no drift over the file order, no per-feature offsets. The brief names them (2.1) but they are not in the released data.
- With that single offset removed (oracle), a **global** scaler scores 96.9-97.5 %; per-device z-scoring is not needed for this data.
- **Row counts:** Device_B 3604 + validation 3090 = 6694; the public UCI HAR dataset has 10299 rows, and 10299 - 6694 = 3605, about one more device folder. Likely the empty Device_A. This is an inference from counts, not verified against the public data. We do not use the public dataset (it would contain test rows with labels).

### 2. Stress scenarios (accuracy %)
Each scenario rebuilds the labelled validation set into a folder the hidden test could look like.

| Scenario | n | v1 | v2 |
|---|---|---|---|
| Validation as released / shuffled order | 3090 | 97.3 | **97.4** |
| Skew: device 2 alone, only walking classes | 695 | 52.2 | **99.4** |
| Skew: only static classes | 850 | 65.3 | **95.3** |
| Skew: only Sitting+Standing | 553 | 49.2 | **92.8** |
| Skew: only Walking | 246 | 32.1 | **99.6** |
| Skew: only Laying | 297 | 12.1 | **100.0** |
| Skew: no Laying | 1248 | 86.5 | **96.5** |
| Skew: 80 % / 90 % static | 1062 / 944 | 91.4 / 81.4 | **96.1 / 95.8** |
| Uneven: device 1 + 20 / 50 / 100 files of device 2 (scored on those) | 20 / 50 / 100 | 70 / 50 / 97 | **100 / 94 / 98** |
| Same generator, block offset +5 / -10 / +25 | 1545 | **97.2** / 97.2 / **97.2** | 96.2 / 97.2 / 96.8 |
| Block offset +10 on other features (240-339) | 1545 | **97.2** | 96.6 |
| Generic affine device alone, 5 sd offsets, gain 0.3 | 1545 | 97.4 | 97.5 |
| Generic affine device alone, 2 sd offsets, gain 0.2 | 1545 | **97.2** | 93.9 |
| Subtle affine device alone, 0.5 sd offsets, gain 0.1 | 1545 | **97.4** | 96.8 |
| 3 devices: validation + generic | 4635 | 97.3 | 97.4 |
| 4 devices: validation + 2 generic | 6180 | **94.5** | 88.8 |
| Drift: linear, end offset 0.5 / 1 / 2 sd | 1545 | **95.3 / 91.5 / 86.9** | 92.3 / 86.5 / 82.4 |
| Drift: step change of 1 sd half-way | 1545 | **84.7** | 80.6 |
| Noise ramp to 0.5 sd | 1545 | 94.4 | 94.4 |
| Outliers: 5 % / 20 % of records | 3090 | 96.2 / 86.2 | **97.2 / 96.7** |
| Small mixed folders: 1 / 5 / 10 / 30 / 60 files | - | 85 / 87 / 88 / 92 / 95 | **97 / 97 / 98 / 97 / 97** |

### 3. Leave-one-device-out (accuracy %)
| Held-out device | v1 | v2 | Same device, v2 trained on Device_B only |
|---|---|---|---|
| Device_B (train on both validation devices) | 96.3 | 96.4 | - |
| Validation 1 (train on B + validation 2) | 98.1 | 98.1 | 97.6 |
| Validation 2 (train on B + validation 1) | 97.4 | 97.2 | 97.2 |

### Interpretation
- **v1 has a hidden assumption:** z-scoring a device with its own statistics only works if its activity mix resembles training. A device that recorded mostly one activity drops to 12-65 %. v1 also fails on a minority device (< 100 files), on tiny folders and on outlier records (statistics contaminated).
- **v2 removes the offset per sample**, so none of those depend on the batch. It is equal or better on everything that resembles the released data.
- **v2 is worse where the shift is not a shared block offset:** drift (-3 to -5 pp), a mild generic affine device (-3.3 pp), four devices of which two are generic (-5.7 pp). None of these exist in the released data. See ADR-014 for why this trade was taken.
- **More devices in training help a little:** +0.5 pp on validation 1, 0.0 on validation 2. This is the expected size of the gain from training on the validation labels (ADR-003 option, pending staff).
- **Honest expectation for an unseen device: 96.4-98.1 %**, mean about 97.2 %.

### Not done yet
- Hyperparameters (C, F threshold, clip, gate) are still the S002 values tuned for v1 on validation; re-tune with leave-one-device-out (T-022).
- Per-sample time rose from 0.50 to 0.63 ms (offset correction + second SVM path).

---


<a id="exp-009"></a>

## EXP-009: Dataset-v2 baseline: offset reference, pool vs align, gate, fake phones (E9)

- **Date:** 2026-12-07/08 (S006)
- **Code:** `src/robust_har/experiments/fakephones.py` (`uv run poe fakephones`); generator `robust_har.evaluation.shift.random_block_phones`; results `docs/reports/results/fakephones.json`. The pool-vs-align and gate comparisons were read-only session scripts that used the same generator and seeds; their numbers are below.
- **Decision:** [ADR-017](decisions.md#adr-017)

### Questions
1. Should the training devices be pooled raw, or aligned to one reference, and to which?
2. Which gate value?
3. What does the shipped pipeline score on unseen devices shaped like the real ones, and where does it break?

### Setup
- Fit on the 80 % split of A + B (ADR-015). Fake phones = clean Device_B validation rows (721) plus one constant offset on a random block. Width is 20-250 features, \|offset\| is 1-15 with random sign, seed 123.
- Six folder shapes:
  - natural mix;
  - static only (classes 3-5);
  - Sit+Stand only;
  - walking only;
  - 30 random rows;
  - mixed with the Device_A validation rows, scored on the fake phone.
- Groups: **control** (offset 0), **big** (\|offset\| ≥ 5, the headline: the real devices had +10 and +12.5), **small** (\|offset\| < 5, stress). Cells are mean / worst phone, in %.

### 1. Reference and pooling (20 phones, all offsets, mean / worst)
| Folder shape | Ref A (old default) | **Ref B** | Pool raw, no correction | Ref B, no gate |
|---|---|---|---|---|
| Natural mix | 92.2 / 77.4 | **92.9** / 74.9 | 97.4 / 97.4 | 93.9 / 74.9 |
| Static only | 71.2 / 39.2 | **91.4** / 54.1 | 56.2 | 53.7 |
| Sit+Stand only | 61.9 / 22.7 | **89.3** / 60.7 | 49.8 | 45.5 |
| Walking only | 72.1 / 28.6 | **84.7** / 33.6 | 31.1 | 31.8 |
| 30 rows | 90.5 / 66.7 | **93.5** / 80.0 | 93.3 | 90.8 |
| Mixed with A | 91.8 / 77.4 | **92.9** / 74.9 | 97.4 | 94.1 |

- **Ref B beats ref A on every shape.**
  - Seen from A, clean rows already carry −12.5 on 15-135.
  - A second shifted block then gives two residual levels, and the agreement check rejects the correction.
  - The ref-A losses are largest on phones whose block is not 15-135 (e.g. start 266, width 203: 50.5 → 60.4 %; start 83, width 202: 77.4 → 96.5 %).
- **Pooling raw rows + per-device z-scoring is perfect on a natural mix and collapses on skewed folders.** This is the class-mix trap found on dataset v1 (EXP-008: 12-65 %).
- Scored on LODO, the reference cannot matter (each fold trains on one device): 97.67 / 97.70 % for refs A and B, and 97.53 / 97.39 % for pooled raw.

#### 1b. Is ref B winning only because the phones are made of B rows?
The same 30 phones were rebuilt from **Device_A** validation rows, with A's known +12.5 block (15-135) removed first (residual vs B: −0.016). Big offsets, mean / worst:

| Ref | Natural | Static | Sit+Stand | Walking | 30 rows |
|---|---|---|---|---|---|
| A | 93.1 / 75.6 | 71.8 / 37.5 | 61.4 / 25.0 | 70.9 / 30.0 | 91.1 / 70.0 |
| **B** | **96.2** / 90.3 | **96.6** / 91.4 | **95.4** / 94.3 | **89.5** / 38.3 | **96.7** / 93.3 |

Ref B still wins by the same margins. The cause is that B is clean, not that the phones share B's rows.

### 2. Gate sweep (ref B, 30 phones, all offsets, mean / worst)
| Gate | Natural | Static | Sit+Stand | Walking | 30 rows |
|---|---|---|---|---|---|
| 0.02 | 93.8 / 75 | 89.5 / 54 | 87.1 / 48 | 65.7 / 23 | 93.4 / 73 |
| 0.05 | 93.6 / 75 | 90.4 / 54 | 88.0 / 48 | 74.9 / 24 | 93.4 / 73 |
| **0.1** | 93.1 / 75 | **91.1** / 54 | **88.6** / 48 | 84.6 / 24 | 93.2 / 73 |
| 0.2 | 91.4 / 28 | 89.1 / 1 | 87.0 / 0 | 89.0 / 16 | 91.8 / 30 |
| 0.4 | identical to 0.2 | | | | |

0.1 is the best compromise. Below it, walking-only folders get z-scored with their own (wrong) statistics. Above it, small offsets that the corrector missed are no longer caught by the device statistics (worst phone 0-28 %).

### 3. Shipped baseline (`poe fakephones`, 30 phones + control)
LODO: held-out A **97.67 %**, held-out B **97.70 %**.

| Group | Natural | Static | Sit+Stand | Walking | 30 rows | Mixed |
|---|---|---|---|---|---|---|
| Control (n = 1) | 97.4 | 95.6 | 93.1 | 99.2 | 96.7 | 97.4 |
| **Big \|d\| ≥ 5 (n = 19)** | **95.5** / 89.5 | 95.4 / 90.2 | 93.3 / 92.7 | 84.7 / 33.6 | 95.1 / 90.0 | 95.5 / 89.5 |
| Small \|d\| < 5 (n = 11) | 88.9 / 74.9 | 83.7 / 54.1 | 80.6 / 48.2 | 84.6 / 24.4 | 90.0 / 73.3 | 88.9 / 74.9 |

### Interpretation
- On TA-like devices (big offsets) the pipeline is within about 2 pp of the no-shift ceiling, except in walking-only folders.
- **The no-shift ceiling itself is the Sit↔Stand limit.** Sit+Stand-only folders reach 93.1 % with no shift at all; EXP-006 found 72 of 83 errors there on dataset v1.
- **Small offsets slip past the corrector.** They stay inside the training envelope, so they are never flagged, but they still move the RBF distances.
- Timing on the development laptop: old model 0.911 ms/sample, new model 0.889 ms on the 1444-file holdout. No regression.

### Enhancement levers (not done)
1. Sit/Stand second stage (T-018).
2. A corrector that catches small offsets (e.g. class-conditional residuals, or iterating correction → prediction → correction).
3. Training-time augmentation with random block offsets, so the SVM learns the invariance.
4. Walking-only folders with a big offset: find out why the gate fires there.

### Limits
- One-block constant offsets only: no gains, no drift, no noise. That matches both real devices but is an assumption about the hidden ones.
- One base device (`BASE_DEVICE` = B) for the phones, and a **fixed** 30-row subset. The 19/11 big/small split comes from the random draw.
- **Selection over-fitting:** every candidate is scored on the same 721 rows and phones. Picking the best of many candidates over-fits them, so treat gaps under ~1 pp as ties and confirm a winner on LODO.

---


<a id="exp-010"></a>

## EXP-010: Enhancement levers; contiguous block fill (R6)

- **Date:** 2026-12-09/10 (S007)
- **Code:** prototypes `docs/experiments/prototypes/exp010_levers.py` (all levers), `exp010_diag_walking.py` (lever 4 diagnosis), `exp010_stress_cmp.py` (EXP-008 scenarios per named config); shipped option `OffsetConfig.fill_block` / `fill_min_density`; harness `uv run poe fakephones` (`docs/reports/results/fakephones.json`).
- **Decision:** [ADR-019](decisions.md#adr-019) · **Task:** T-030, T-031

### Questions
Can any of EXP-009's four enhancement levers beat R5 under the adoption rule?

**Adoption rule (S007, decided before any run):** LODO mean ≥ 97.58 % (R5 97.68 − 0.1), at least +1 pp on one fake-phone cell, and no cell worse by more than 1 pp. Augmentation is judged on LODO only: it trains on the kind of perturbation the harness scores, so its fake-phone gains would be circular.

### Results (fake phones: mean over 30 phones; LODO = real devices)
| Lever | Variant | LODO mean | big natural / walking | small natural / static / walking | Verdict |
|---|---|---|---|---|---|
| — | R5 baseline | 97.68 | 95.5 / 84.7 | 88.9 / 83.7 / 84.6 | — |
| 1 Sit/Stand stage 2 | top-60 F, C=10 | 97.39 | 95.7 / 84.7 | 89.6 / 85.3 / 84.6 | ❌ LODO |
| | top-30 / top-120 / C=100 | 96.82 / 96.57 / 97.27 | ≈ | ≈ | ❌ LODO |
| 2 small-offset corrector | class-conditional 2nd pass | 97.68 | 95.6 / 84.6 | 90.9 / 86.1 / 85.3 | ❌ smaller than fill, doubles the per-sample work |
| 3 augmentation | \|d\| 1-5 / 1-15 | 96.46 / 70.86 | — | — | ❌ LODO |
| 4 gate only | R5 + gate 0.15, no fill | 97.68 | 95.5 / 92.0 | 88.9 / 83.7 / 83.9 | ✅ big walking, but small walking worst phone 24 → 16 % |
| 2 **block fill** | fill, gate 0.1 | 97.71 | 95.8 / 86.4 | 92.3 / 89.6 / 91.0 | ✅ |
| 2+4 **block fill** | **fill, gate 0.15 (R6)** | **97.71** | **95.8 / 92.2** | **92.3 / 89.6 / 91.0** | ✅ shipped |

Gate 0.20 gave the same numbers as 0.15. Controls (no shift) are identical for every fill variant.

### Lever 4 diagnosis (why walking-only folders failed)
On every failing big-offset phone the block lay in features ~260-500. The corrector fired on 100 % of the records but caught only part of the block: features with a wide natural spread never leave the envelope. The leftover shift gave gate scores of 0.106-0.109 (gate 0.1), the gate opened per-device statistics, and a one-activity folder collapsed (33-39 %). With the gate forced shut those phones scored 60-86 %. **Attribution (ablation):** the looser gate is what fixes big-offset walking folders (84.7 → 92.0 % on its own). The fill barely changes per-record correction on big blocks (2.5 → 2.3 still-shifted features per record), but on small blocks it cuts them from 7.0 to 1.6. So the fill fixes small offsets (88.9 → 92.3 %), and it also removes the looser gate's one side effect (small-offset walking 83.9 → 91.0 %). Both are needed.

### The density guard
The first fill (no guard) regressed on the EXP-008 stress scenarios: generic affine (2 sd) 97.4 → 90.2, drift 2 sd 94.2 → 78.8. Scattered carriers were joined into one huge span. Carrier density (carriers / span) separates the two cases cleanly:

| Shift | density, 5th-95th percentile |
|---|---|
| block phones, real-style blocks | 0.75-1.00 |
| generic affine / drift devices | 0.01-0.07 (one tail at 0.45) |

The guard fills only at density ≥ 0.5, the midpoint, chosen before re-running anything.

### Stress suite, guarded fill (EXP-008 scenarios)
| Scenario | R5 | R6 |
|---|---|---|
| block +5 on 0-100 | 77.4 | 97.6 |
| drift, 1 sd | 86.1 | 90.7 |
| drift step, 1 sd | 75.8 | 78.7 |
| generic affine, 2 sd | 97.4 | 97.0 |
| 4 devices (val + 2 generic) | 97.8 | 97.7 |
| every other scenario | = | = or +0.1 |

### Speed (same laptop, holdout, 3 alternating runs)
R5 1.07-1.13 ms/sample, R6 1.10-1.16 ms/sample (first R6 run 1.36: cold start). No regression.

### Limits
- Every candidate is scored on the same 721 validation rows, phones and folder shapes (EXP-009 caveat). R6 wins on mechanisms explained above, and LODO (real devices) did not drop.
- ADR-018: the real device perturbation is only approximately a constant block offset, so fake phones are a stress test, not ground truth.

---


<a id="exp-011"></a>

## EXP-011: Head-to-head of R6 and the lean single-sample pipeline; hybrids (R7)

- **Date:** 2026-12-11 (S008)
- **Code:** `src/robust_har/models/lean.py` (port of `feat/lean-pipeline` / `feat/oob-adaptive`, Mohamed Ashraf), stage `uv run har-experiments --only assessment` (`src/robust_har/experiments/assessment.py`) → `docs/reports/results/assessment.json`; attack diagnostic on clean Device_B rows → `docs/reports/results/assessment_attacks_clean_b.json`.
- **Decision:** [ADR-020](decisions.md#adr-020) · **Task:** [T-032](tasks.md#t-032)
- **Label rename (T-035):** in the code and the JSON files the candidates are now `adaptive-svm` (R6), `svm-corrected` (R5), `adaptive-svm+soft3` (R6+soft3) and, in `fakephones.json`, `svm-fill` (fill); the tables below keep the release names. Numbers unchanged.

### Questions
1. A team member rebuilt the pipeline from scratch on an orphan branch (single-sample: hard-coded feature blocks, row-centring of 15-64, an out-of-bounds (OOB) guard, LightGBM + residual MLP + RBF SVM soft vote) and reported LODO 98.52 % against R6's 97.71 %. Does it reproduce, and is it comparable?
2. Is it better than R6 on the harness R6 was selected on (fake phones, EXP-009/010)?
3. Does any hybrid of the two do better than either?
4. Was his last change (OOB-adaptive weights) a step up?

### Protocol
- Everything is retrained **from source** on our `data/` (his `model.pkl` is never loaded). Our loader and his read the CSVs identically (columns, rows, labels checked equal).
- One harness for every candidate (`fit(X, y, devices)` + `predict(X)`):
  - **LODO** on every row (ADR-015);
  - **fake phones** (EXP-009: Device_B validation rows, six folder shapes, 30 phones with |offset| 1-15) plus a new **tiny** stratum (30 phones, |offset| 0.05-1.0). The raw features live in [-1, 1], so EXP-009's "small" offsets already trip the ±1.05 OOB guard; *tiny* is where it never fires;
  - **attacks**: his six Gate-C attacks verbatim, plus five of ours (tiny offsets and blocks neither pipeline hard-codes);
  - **latency**: one folder, adaptation amortized, per record.
- **Nested weights:** inside each LODO fold, the training device is split 70/30 and the member probabilities on the 30 % choose the weights (grid 0.1). The held device is never seen.
- **Adoption rule (locked before any run):** LODO ≥ R6 + 0.5 pp (or within 0.5 pp and better on fake phones), no fake-phone or attack cell more than 2 pp below R6, < 5 ms per record.

### Results

#### Reproduction (Q1)
His static 3-model ensemble from source: **LODO 98.49 %** (his report 98.52 %; the MLP is not bit-for-bit deterministic). MLP seeds 42/43/44: 98.49 / 98.47 / 98.49 (spread 0.01 pp). Nested weights: **98.52 %**, choosing lgb/svm 0.7/0.3 and 0.6/0.4, **MLP weight 0 in both folds**. So the number is honest. The gain is LightGBM on his features: LightGBM alone 98.42 %, his SVM alone 97.39 %.

Caveat: his block indices (drop 65-265, row-centre 15-64) were read off both devices, while our feature selection is refit inside each fold, so LODO leans his way by construction. That is why the fake phones decide.

#### Main table (Q2, Q3)
| Candidate | LODO held A / B / mean | phones tiny / small / big (natural) | phones mean | per record |
|---|---|---|---|---|
| R6 | 97.72 / 97.70 / **97.71** | 90.0 / 92.3 / 95.8 | 88.05 | 1.26 ms |
| R5 | 97.67 / 97.70 / **97.68** | 94.5 / 88.9 / 95.5 | 86.60 | 1.13 ms |
| lean-svm | 97.20 / 97.59 / **97.39** | 81.8 / 82.4 / 90.5 | 83.84 | 0.94 ms |
| lean-static3 (his "final") | 98.70 / 98.28 / **98.49** | 94.1 / 93.3 / 93.1 | 93.26 | 2.88 ms |
| lean-lgb-mlp55 | 98.50 / 98.17 / **98.34** | 94.6 / 94.2 / 94.6 | 94.32 | 1.64 ms |
| lean-oob-code (his last commit) | 98.70 / 98.28 / **98.49** | 94.0 / 94.6 / 96.5 | 94.35 | 2.18 ms |
| lean-oob-json | 98.70 / 98.28 / **98.49** | 93.3 / 93.8 / 95.9 | 93.58 | 2.07 ms |
| lean-static3 + R6 corrector | 98.64 / 98.34 / **98.49** | 94.1 / 97.8 / 98.2 | 96.27 | 2.80 ms |
| R6 front end + his 3 members | 98.56 / 97.78 / **98.17** | 95.7 / 97.1 / 97.7 | 91.82 | 2.69 ms |
| **lean LGB+SVM + R6 corrector (R7)** | 98.53 / 98.39 / **98.46** | 94.2 / 98.0 / 98.2 | **96.49** | 2.34 ms |
| lean-oob-code + R6 corrector | 98.64 / 98.34 / **98.49** | 94.0 / 97.6 / 98.3 | 96.05 | 2.24 ms |

"phones mean" = mean over the tiny, small and big strata and all six folder shapes. The last two rows are the second round (§5).

#### R6 → R7 on every fake-phone cell (mean over phones)
| Stratum | natural | static | sit+stand | walking | small30 | mixed |
|---|---|---|---|---|---|---|
| control | 97.4 → **99.0** | 95.6 → **98.2** | 93.1 → **97.2** | 99.2 → **100.0** | 96.7 → **100.0** | 97.4 → **99.0** |
| tiny | 90.0 → **94.2** | 71.2 → **92.5** | 64.2 → **88.8** | 68.2 → **97.6** | 89.8 → **95.2** | 89.8 → **94.2** |
| small | 92.3 → **98.0** | 89.6 → **97.0** | 84.9 → **95.5** | 91.0 → **99.0** | 93.3 → **99.1** | 92.3 → **98.0** |
| big | 95.8 → **98.2** | 95.8 → **97.6** | 93.4 → **96.3** | 92.2 → **98.1** | 95.4 → **99.3** | 95.8 → **98.2** |

R7 wins all 24 cells. Being single-sample, it scores a phone identically in every folder shape. That is why the one-activity folders (static, sit+stand, walking), R6's weak spot, gain the most.

#### Attacks
The attacks were first run on the LODO held-out device. That **penalises R6 unfairly**: the held device already carries its own offset relative to the reference, so each attack adds a second level (the two-level rejection of ADR-017), while the lean pipeline cancels A's offset by its hard-coded indices. Re-run on clean Device_B validation rows with a model trained on the training split (the fake-phones setup):

| Attack (clean Device_B rows) | R6 | lean-static3 | lean-oob-code | lean-static3+corr | lean-oob-code+corr | **R7** |
|---|---|---|---|---|---|---|
| lean: +12.5 on 300-399 | 95.0 | 98.1 | 97.5 | 98.8 | 98.5 | 98.9 |
| lean: -8 on 400-520 | 96.5 | 89.2 | 94.0 | 97.6 | 97.2 | 97.1 |
| lean: noise 3.0 on 15-64 | 68.1 | 73.0 | 94.6 | 72.9 | 95.0 | 71.7 |
| lean: +12.5 on 300-379 + noise 2.5 on 450-529 | 33.2 | 92.4 | 76.9 | 93.9 | 81.9 | 93.6 |
| lean: x1.5 on 300-399 | 97.2 | 98.8 | 97.5 | 98.8 | 97.5 | 99.0 |
| lean: x0.7 on 300-399 | 88.2 | 98.8 | 98.8 | 98.6 | 98.6 | 98.9 |
| tiny: +0.3 on 300-399 | 83.0 | 98.3 | 98.3 | 97.9 | 97.9 | 98.5 |
| tiny: -0.5 on 450-549 | 97.2 | 92.5 | 93.2 | 92.1 | 93.1 | **91.1** |
| tiny: +0.7 on 0-14 + 266-365 | 97.2 | 86.7 | 86.3 | 86.1 | 86.0 | 95.0 |
| big: +10 on 266-365 | 96.3 | 97.4 | 98.1 | 98.6 | 98.2 | 98.8 |
| big: -6 on 0-100 | 97.6 | 98.8 | 98.9 | 98.5 | 98.8 | 98.6 |
| (no attack) | 97.4 | 99.0 | 99.0 | 98.9 | 98.9 | 99.0 |

The LODO-fold attack table stays in `assessment.json` (key `attacks`) for the record; it is not used for decisions.

#### His OOB-adaptive commit (Q4)
Against his static ensemble on the shared harness: same LODO (clean records never reach 15 OOB entries), fake phones +1.1 pp (big offsets 93.1 → 96.5), noise attack 73 → 95 %, but the combined attack 92 → 77 %. **A modest step up with one regression.** (A first reading from his own JSON files, before this harness existed, called it flat. That was wrong.) His results file names OOB weights 0.20/0.70/0.10 while the code has 0.45/0.55/0.00; both were run, and the code's weights are slightly better.

### §5 Decision and the rule amendment (post hoc)
**No candidate passes the locked rule.** Every lean variant beats R6 on LODO by ≥ 0.6 pp and on every fake-phone cell, but loses more than 2 pp on one or two tiny-offset attacks of ours (R7: −6.1 pp on −0.5 at 450-549).

The team decided (S008), **after seeing the results**, to amend criterion 2 for this release: a candidate may lose single attack cells provided it wins every fake-phone cell and LODO by ≥ 0.5 pp. Recorded here as a post-hoc change. The fake phones are the selection harness (ADR-017) and model the real devices' shift (one constant offset on one contiguous block); our attacks are hand-made stress cases.

A second round was then run with the selection rule fixed **before** it ran: among candidates with LODO ≥ 98.21 %, take the highest fake-phones mean; within 0.5 pp of the best, prefer fewer training dependencies (no PyTorch), then lower latency. Its two new candidates: LGB+SVM (no MLP: nested tuning dropped it; weights = the mean of the two folds' nested weights, 0.65/0.35) behind the corrector, and the OOB-adaptive ensemble behind the corrector.

Disclosure: the 0.65/0.35 weights are the mean of the nested weights tuned *without* the corrector; nested tuning *with* it chose lgb 1.0 and lgb/svm 0.8/0.2 (`nested` in `assessment.json`). Averaging the two folds' choices uses both folds, so R7's LODO (98.46 %) is slightly optimistic; the fake phones are unaffected (they use the training split only).

Result: **R7 = lean LGB+SVM (0.65/0.35) + R6 offset corrector**. It has the highest fake-phones mean (96.49), the other two are within 0.5 pp, and it needs no PyTorch. It also closes one of the two tiny-offset gaps (+0.7 on 0-14 + 266-365: 86 → 95 %).

### Known weak spots of R7
- **Tiny offsets on 450-549:** 91.1 % vs R6 97.2 %. Offsets too small for the OOB guard, on a block the corrector does not fully remove.
- **Noise on 15-64 (σ = 3):** 71.7 %. The OOB-adaptive switch fixes it (95 %) at the cost of the combined attack. A possible R8 lever.
- **Tiny-stratum worst phone, small30 folder:** 43.3 % (R6 53.3 %), though the stratum mean is better.
- LODO advantage partly built in (hard-coded blocks, see Q1).
- Per record 2.34 ms (R6 1.26 ms), Docker 2.4 ms mean. Within the 5 ms budget; accuracy ranks first.

## EXP-012: Block-masked trigger for the OOB-adaptive ensemble

- **Date:** 2026-12-11 (S009)
- **Code:** `LeanEnsemble(trigger="block")` in `src/robust_har/models/lean.py`; candidates `lean-oob-block`, `lean-oob-block+corr` in `src/robust_har/experiments/assessment.py`; run `uv run har-experiments --only assessment --candidates lean-oob-block lean-oob-block+corr` (merged into `assessment.json`; clean-Device_B attacks into `assessment_attacks_clean_b.json`, now produced by `attacks_clean()` instead of an ad hoc script: it reproduces the stored `lean-lgbsvm+corr` row exactly).
- **Task:** [T-036](tasks.md#t-036)

### Question
A team member proposed (outside this repo, on `feat/oob-adaptive`) to fire the OOB weight switch only when the whole row-centred block 15-64 is masked (`oob_mask[:, 310:].sum(1) == 50`), instead of at >= 15 OOB entries anywhere. Claim: it keeps the noise-attack gain and removes the combined-attack loss (mean of his six attacks 95.68 %). A scratch re-run on his branch (his harness, LODO-fold attacks) gave 94.10 % (current trigger 92.65 %, static 90.53 %): combo 77.6 → 91.8 %, noise kept at 92.0 %, but -8 on 400-520 lost 6.7 pp (93.7 → 86.9 %). Behind our corrector the -8 offset is corrected before the guard, so the loss may vanish. Does the block trigger help on our harness, with and without the corrector, and does it beat R7?

### Protocol and decision rule (locked before the run)
- Same harness as EXP-011 (LODO, fake phones with the tiny stratum, LODO-fold and clean-Device_B attacks, latency); weights unchanged (`STATIC_3` clean, `OOB_CODE` shifted), only the trigger differs from `lean-oob-code(+corr)`.
- **Adoption rule = EXP-011 second round:** among candidates with LODO >= 98.21 %, take the highest fake-phones mean; within 0.5 pp of the best, prefer fewer training dependencies (no PyTorch), then lower latency. R7 (`lean-lgbsvm+corr`, 96.49 %, no PyTorch) is replaced only if a block-trigger candidate reaches a fake-phones mean > 96.99 %.
- Attack cells are reported, not used to decide (as amended in EXP-011 §5).

### Results
| Candidate | LODO mean | phones mean | tiny / small / big (natural) | per record |
|---|---|---|---|---|
| R7 = lean-lgbsvm+corr (shipped) | 98.46 | **96.49** | 94.2 / 98.0 / 98.2 | 2.34 ms |
| lean-oob-code+corr (count trigger) | 98.49 | 96.05 | 94.0 / 97.6 / 98.3 | 2.24 ms |
| **lean-oob-block+corr** | 98.49 | 96.28 | 94.1 / 97.8 / 98.2 | 2.26 ms |
| lean-oob-code (count, no corrector) | 98.49 | 94.35 | 94.0 / 94.6 / 96.5 | 2.18 ms |
| **lean-oob-block** (no corrector) | 98.49 | 94.48 | 94.1 / 95.3 / 95.6 | 2.23 ms |

Attacks on clean Device_B rows (`attacks_clean`):

| Attack | R7 | oob-code+corr | **oob-block+corr** | oob-code | **oob-block** |
|---|---|---|---|---|---|
| +12.5 on 300-399 | 98.9 | 98.5 | 98.8 | 97.5 | 98.1 |
| -8 on 400-520 | 97.1 | 97.2 | **97.6** | 94.0 | 89.2 |
| noise 3.0 on 15-64 | 71.7 | 95.0 | **95.0** | 94.6 | 94.6 |
| +12.5 on 300-379 + noise 2.5 on 450-529 | 93.6 | 81.9 | **93.9** | 76.9 | 92.4 |
| x1.5 / x0.7 on 300-399 | 99.0 / 98.9 | 97.5 / 98.6 | 98.8 / 98.6 | 97.5 / 98.8 | 98.8 / 98.8 |
| tiny +0.3 on 300-399 | 98.5 | 97.9 | 97.9 | 98.3 | 98.3 |
| tiny -0.5 on 450-549 | 91.1 | 93.1 | 92.1 | 93.2 | 92.5 |
| tiny +0.7 on 0-14 + 266-365 | 95.0 | 86.0 | 86.1 | 86.3 | 86.7 |
| big +10 on 266-365 / -6 on 0-100 | 98.8 / 98.6 | 98.2 / 98.8 | 98.6 / 98.8 | 98.1 / 98.9 | 97.4 / 98.8 |
| (no attack) | 99.0 | 98.9 | 98.9 | 99.0 | 99.0 |

### Conclusion
- **The idea works as designed.** The block trigger removes the combined-attack regression of the count trigger (81.9 → 93.9 behind the corrector) and keeps its noise gain (95.0 vs R7's 71.7).
- **Without the corrector it trades one loss for another,** as the scratch run on his branch showed: -8 on 400-520 falls to 89.2 (the corrector removes that offset before the guard sees it).
- **Decision (locked rule):** best block candidate 96.28 < 96.99 needed to displace R7 (which needs no PyTorch). **R7 stays.** The code (trigger option) is removed again in T-037 with the rest of the research-only code; it remains in git history (this task's commit).
