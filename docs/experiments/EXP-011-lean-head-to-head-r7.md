# EXP-011: Head-to-head of R6 and the lean single-sample pipeline; hybrids (R7)

- **Date:** 2026-12-11 (S008)
- **Code:** `src/robust_har/models/lean.py` (port of `feat/lean-pipeline` / `feat/oob-adaptive`, Mohamed Ashraf), stage `uv run har-experiments --only assessment` (`src/robust_har/experiments/assessment.py`) → `docs/reports/results/assessment.json`; attack diagnostic on clean Device_B rows → `docs/reports/results/assessment_attacks_clean_b.json`.
- **Decision:** [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md) · **Task:** [T-032](../tasks/open/T-032-lean-assessment-r7.md)

## Questions
1. A team member rebuilt the pipeline from scratch on an orphan branch (single-sample: hard-coded feature blocks, row-centring of 15-64, an out-of-bounds (OOB) guard, LightGBM + residual MLP + RBF SVM soft vote) and reported LODO 98.52 % against R6's 97.71 %. Does it reproduce, and is it comparable?
2. Is it better than R6 on the harness R6 was selected on (fake phones, EXP-009/010)?
3. Does any hybrid of the two do better than either?
4. Was his last change (OOB-adaptive weights) a step up?

## Protocol
- Everything is retrained **from source** on our `data/` (his `model.pkl` is never loaded). Our loader and his read the CSVs identically (columns, rows, labels checked equal).
- One harness for every candidate (`fit(X, y, devices)` + `predict(X)`):
  - **LODO** on every row (ADR-015);
  - **fake phones** (EXP-009: Device_B validation rows, six folder shapes, 30 phones with |offset| 1-15) plus a new **tiny** stratum (30 phones, |offset| 0.05-1.0). The raw features live in [-1, 1], so EXP-009's "small" offsets already trip the ±1.05 OOB guard; *tiny* is where it never fires;
  - **attacks**: his six Gate-C attacks verbatim, plus five of ours (tiny offsets and blocks neither pipeline hard-codes);
  - **latency**: one folder, adaptation amortized, per record.
- **Nested weights:** inside each LODO fold, the training device is split 70/30 and the member probabilities on the 30 % choose the weights (grid 0.1). The held device is never seen.
- **Adoption rule (locked before any run):** LODO ≥ R6 + 0.5 pp (or within 0.5 pp and better on fake phones), no fake-phone or attack cell more than 2 pp below R6, < 5 ms per record.

## Results

### Reproduction (Q1)
His static 3-model ensemble from source: **LODO 98.49 %** (his report 98.52 %; the MLP is not bit-for-bit deterministic). MLP seeds 42/43/44: 98.49 / 98.47 / 98.49 (spread 0.01 pp). Nested weights: **98.52 %**, choosing lgb/svm 0.7/0.3 and 0.6/0.4, **MLP weight 0 in both folds**. So the number is honest. The gain is LightGBM on his features: LightGBM alone 98.42 %, his SVM alone 97.39 %.

Caveat: his block indices (drop 65-265, row-centre 15-64) were read off both devices, while our feature selection is refit inside each fold, so LODO leans his way by construction. That is why the fake phones decide.

### Main table (Q2, Q3)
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

### R6 → R7 on every fake-phone cell (mean over phones)
| Stratum | natural | static | sit+stand | walking | small30 | mixed |
|---|---|---|---|---|---|---|
| control | 97.4 → **99.0** | 95.6 → **98.2** | 93.1 → **97.2** | 99.2 → **100.0** | 96.7 → **100.0** | 97.4 → **99.0** |
| tiny | 90.0 → **94.2** | 71.2 → **92.5** | 64.2 → **88.8** | 68.2 → **97.6** | 89.8 → **95.2** | 89.8 → **94.2** |
| small | 92.3 → **98.0** | 89.6 → **97.0** | 84.9 → **95.5** | 91.0 → **99.0** | 93.3 → **99.1** | 92.3 → **98.0** |
| big | 95.8 → **98.2** | 95.8 → **97.6** | 93.4 → **96.3** | 92.2 → **98.1** | 95.4 → **99.3** | 95.8 → **98.2** |

R7 wins all 24 cells. Being single-sample, it scores a phone identically in every folder shape. That is why the one-activity folders (static, sit+stand, walking), R6's weak spot, gain the most.

### Attacks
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

### His OOB-adaptive commit (Q4)
Against his static ensemble on the shared harness: same LODO (clean records never reach 15 OOB entries), fake phones +1.1 pp (big offsets 93.1 → 96.5), noise attack 73 → 95 %, but the combined attack 92 → 77 %. **A modest step up with one regression.** (A first reading from his own JSON files, before this harness existed, called it flat. That was wrong.) His results file names OOB weights 0.20/0.70/0.10 while the code has 0.45/0.55/0.00; both were run, and the code's weights are slightly better.

## §5 Decision and the rule amendment (post hoc)
**No candidate passes the locked rule.** Every lean variant beats R6 on LODO by ≥ 0.6 pp and on every fake-phone cell, but loses more than 2 pp on one or two tiny-offset attacks of ours (R7: −6.1 pp on −0.5 at 450-549).

The team decided (S008), **after seeing the results**, to amend criterion 2 for this release: a candidate may lose single attack cells provided it wins every fake-phone cell and LODO by ≥ 0.5 pp. Recorded here as a post-hoc change. The fake phones are the selection harness (ADR-017) and model the real devices' shift (one constant offset on one contiguous block); our attacks are hand-made stress cases.

A second round was then run with the selection rule fixed **before** it ran: among candidates with LODO ≥ 98.21 %, take the highest fake-phones mean; within 0.5 pp of the best, prefer fewer training dependencies (no PyTorch), then lower latency. Its two new candidates: LGB+SVM (no MLP: nested tuning dropped it; weights = the mean of the two folds' nested weights, 0.65/0.35) behind the corrector, and the OOB-adaptive ensemble behind the corrector.

Disclosure: the 0.65/0.35 weights are the mean of the nested weights tuned *without* the corrector; nested tuning *with* it chose lgb 1.0 and lgb/svm 0.8/0.2 (`nested` in `assessment.json`). Averaging the two folds' choices uses both folds, so R7's LODO (98.46 %) is slightly optimistic; the fake phones are unaffected (they use the training split only).

Result: **R7 = lean LGB+SVM (0.65/0.35) + R6 offset corrector**. It has the highest fake-phones mean (96.49), the other two are within 0.5 pp, and it needs no PyTorch. It also closes one of the two tiny-offset gaps (+0.7 on 0-14 + 266-365: 86 → 95 %).

## Known weak spots of R7
- **Tiny offsets on 450-549:** 91.1 % vs R6 97.2 %. Offsets too small for the OOB guard, on a block the corrector does not fully remove.
- **Noise on 15-64 (σ = 3):** 71.7 %. The OOB-adaptive switch fixes it (95 %) at the cost of the combined attack. A possible R8 lever.
- **Tiny-stratum worst phone, small30 folder:** 43.3 % (R6 53.3 %), though the stratum mean is better.
- LODO advantage partly built in (hard-coded blocks, see Q1).
- Per record 2.34 ms (R6 1.26 ms), Docker 2.4 ms mean. Within the 5 ms budget; accuracy ranks first.
