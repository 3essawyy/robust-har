# Questions for course staff

Send before the deadline; record answers here with the date and who answered, then act on them.

## TA announcement, 2026-11-28
"The previous uploaded dataset lacked the file for Device B [one device]; use the dataset in the provided link. Ignore the previous link completely and use only the data provided here. The provided new dataset is the trainset only, which you can further split into train and validation if needed. For the test set format that will be used for your grading please refer to the project document." Acted on in [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md) / T-027.
- Answers **Q1 / A3** (second device released: yes) and **Q2 / A1** (eval_data is retired, so neither question applies any more).
- Partly answers **A2**: the released devices still differ by a constant offset on one block of features, but the block moves per device (new A: +12.5 on 15-135). Still unconfirmed for the hidden devices.

| # | Question | Why it matters | If yes / if no | Answer |
|---|---|---|---|---|
| 1 | The released `Device_A` folder is empty. Will Device_A training data be released? | Second labelled device → leave-one-device-out CV, likely better generalization | yes → `poe data`, `poe train`, `poe experiments`, add LODO CV | |
| 2 | Is the hidden test set the released `eval_data/data` (or overlapping it)? | If identical, our validation score ≈ final score | — | |
| 3 | Roughly how many files will the hidden `data` folder contain, and from how many phones? | Adaptation needs batches; < 10 mixed-device files is our weakest case (EXP-007) | small → prioritize per-sample offset correction | |
| 4 | Will `infer.py` be run once on the whole folder (as §9 describes) or once per file? | Per-file runs disable adaptation → fallback model (≈ 88 %) | per-file → prioritize per-sample correction | |
| 5 | Is `0.000` acceptable in `time.txt` (sub-millisecond samples rounded to 3 decimals)? | ≈ 70 % of our lines are `0.000` | no → report with more decimals only if staff allow | |
| 6 | Which Python version / environment runs `infer.py` if not via our Dockerfile? | Our pins target Python 3.12–3.13 (T-016) | older → T-016 first | |
| 7 | Is reading all CSVs before timing (I/O untimed), then charging the one-off adaptation evenly to every sample, acceptable under §9.2.2? | Our timing protocol (ADR-004) | no → ask which alternative they prefer | |

## Risky assumptions to confirm with the TAs (S004, 2026-11-16)

Each row is something the current design relies on without confirmation. Evidence: [EXP-008](../experiments/EXP-008-audit-and-stress.md), [ADR-014](../decisions/ADR-014-per-sample-offset-correction.md).

| # | Assumption we are making | Risk if wrong | Ask the TA | Answer |
|---|---|---|---|---|
| A1 | We may **not** train on the labelled `eval_data` (current model uses Device_B only; a train-on-everything variant is being prepared, ADR-003) | If training on it is allowed and we don't: we lose up to about 0.5 pp. If it is forbidden and we do: integrity problem | "May the final model be trained on eval_data as well as Device_B, or is eval_data for validation only?" | |
| A2 | Hidden devices differ only by the **kind of shift in the released data** (a constant offset on a block of features) | If hidden phones have gains, per-feature offsets or drift, we lose 3 to 9 pp on those phones (ADR-014 cuts) | "Are the hidden-test devices perturbed the same way as the released ones, or are there effects (gain, drift, noise) that the released data does not show?" | |
| A3 | Device_A data is not coming and is not needed | With it we could validate on a third labelled device and train on more data | Question 1 above | |
| A4 | The hidden test is one folder processed in a single `infer.py` run | Now low: per-file runs score about 97 % (was 85 %) | Question 4 above | |
| A5 | Our timing protocol is acceptable: files are read before the timer, the one-off batch step (about 0.5 s) is spread over all lines, and most lines print `0.000` or `0.001` | If they time the whole script or reject `0.000`, our speed ranking changes; we would drop the batch step | Questions 5 and 7 above | |
| A6 | Speed is only a tiebreak behind accuracy | If speed has real weight, a linear model (about 96 %, several times faster) could rank higher | "How are accuracy and running time combined in the ranking?" | |
| A7 | The grader's Python can install our pinned requirements (Python 3.12-3.13), or they use our Dockerfile | Install failure = zero on the 70 % part | Question 6 above | |
| A8 | Looking at all unlabeled test files together before predicting is allowed | If each sample must be predicted in isolation we switch the gate off; cost about 0 pp on released-style data | "May infer.py use all test files together, without labels, before predicting?" | |
| A9 | We must not use the public UCI HAR dataset (the released rows appear to come from it, so it would contain test rows with labels) | If other teams use it and it is tolerated, they can score near 100 % | "Is external data, including the original public dataset, forbidden?" | |
| A10 | (S007, [ADR-018](../decisions/ADR-018-uci-har-provenance.md)) Every Device_A/B row is a public UCI HAR row; the 3090 public rows we lack match the retired `eval_data` | If the public data is allowed and we skip it, we lose a real evaluation set; if it is forbidden and we use it, integrity problem | "Our training rows are all in the public UCI HAR dataset. May we use the public dataset at all (training, or evaluation only)? Is the hidden test set drawn from it?" | |

Ask first: **A10, A2, A6**, then questions 3 and 4.
