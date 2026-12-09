# EXP-008: Audit of the data and the approach; stress scenarios; leave-one-device-out (E8)

- **Date:** 2026-11-16 (S004)
- **Code:** `src/robust_har/experiments/stress.py` (`uv run har-experiments --only stress`); results `docs/reports/results/stress.json`
- **Decisions:** ADR-014 (replaces batch adaptation as the default route)
- **Models compared (both trained on Device_B only):** `v1` = the S003 model (tag `v1-webchat-baseline`); `v2` = the model shipped after this session.

## Questions
1. What exactly is the device shift in the released data?
2. Which hidden-test folders would break the S003 model?
3. What is an honest accuracy estimate on a device the model never saw?

## 1. Data facts (measured, not assumed)
- **No missing values**, classes roughly balanced in all three sets, file order is **shuffled** (about 1300 label changes in 1545 files), no near-duplicate records between sets.
- **The only device effect is a constant +10 on features 0-100.** Device_B and validation files 1-1545 carry it; files 1546-3090 do not. Class-conditional fit against Device_B, selected features:
  - files 1-1545: slope 0.99, offset 0.00 (max 0.08 within-class std). Same calibration as Device_B.
  - files 1546-3090: slope 0.99, offset -10.00 +/- 0.01 on the 36 selected features inside 0-100, 0.00 elsewhere.
- No gain differences, no drift over the file order, no per-feature offsets. The brief names them (2.1) but they are not in the released data.
- With that single offset removed (oracle), a **global** scaler scores 96.9-97.5 %; per-device z-scoring is not needed for this data.
- **Row counts:** Device_B 3604 + validation 3090 = 6694; the public UCI HAR dataset has 10299 rows, and 10299 - 6694 = 3605, about one more device folder. Likely the empty Device_A. This is an inference from counts, not verified against the public data. We do not use the public dataset (it would contain test rows with labels).

## 2. Stress scenarios (accuracy %)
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

## 3. Leave-one-device-out (accuracy %)
| Held-out device | v1 | v2 | Same device, v2 trained on Device_B only |
|---|---|---|---|
| Device_B (train on both validation devices) | 96.3 | 96.4 | - |
| Validation 1 (train on B + validation 2) | 98.1 | 98.1 | 97.6 |
| Validation 2 (train on B + validation 1) | 97.4 | 97.2 | 97.2 |

## Interpretation
- **v1 has a hidden assumption:** z-scoring a device with its own statistics only works if its activity mix resembles training. A device that recorded mostly one activity drops to 12-65 %. v1 also fails on a minority device (< 100 files), on tiny folders and on outlier records (statistics contaminated).
- **v2 removes the offset per sample**, so none of those depend on the batch. It is equal or better on everything that resembles the released data.
- **v2 is worse where the shift is not a shared block offset:** drift (-3 to -5 pp), a mild generic affine device (-3.3 pp), four devices of which two are generic (-5.7 pp). None of these exist in the released data. See ADR-014 for why this trade was taken.
- **More devices in training help a little:** +0.5 pp on validation 1, 0.0 on validation 2. This is the expected size of the gain from training on the validation labels (ADR-003 option, pending staff).
- **Honest expectation for an unseen device: 96.4-98.1 %**, mean about 97.2 %.

## Not done yet
- Hyperparameters (C, F threshold, clip, gate) are still the S002 values tuned for v1 on validation; re-tune with leave-one-device-out (T-022).
- Per-sample time rose from 0.50 to 0.63 ms (offset correction + second SVM path).
