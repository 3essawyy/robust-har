# Module: experiments

- **Owner:** Yousef Elnaqieb
- **Status:** Implemented
- **Code:** `src/robust_har/experiments/`: one file per stage, plus `common.py` and `run.py`
- **ADRs:** [ADR-012](../decisions/ADR-012-report-in-latex.md), [ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md), [ADR-017](../decisions/ADR-017-offset-reference-and-fakephones.md)

## Responsibility
Produce every number, table and figure of the report, reproducibly: `uv run poe experiments [--only STAGE …] [--quick]`. Conclusions are written up as EXP records in [experiments/](../experiments/README.md).

The `final` stage fits the shipped configuration on the training split and evaluates the
held-out split. It rejects identical feature rows across these partitions. Running this
stage trains an evaluation model. The deployment bundle is trained on all released rows,
so replaying the holdout folder through that bundle checks the inference contract only.
Model comparisons update both the main and fallback classifier. Tuning applies each
parameter choice to both prediction routes. Historical result files predate these fixes
and require regeneration before supporting new conclusions.

| Stage | Question | Record |
|---|---|---|
| `eda` | What is in the data, what shifts, which features are noise? | [EXP-001](../experiments/EXP-001-shift-diagnosis.md) |
| `compare` | Which model family transfers best under one preprocessing? | [EXP-002](../experiments/EXP-002-model-comparison.md) |
| `ablation` | What does each preprocessing step buy? | [EXP-003](../experiments/EXP-003-ablation.md) |
| `tuning` | C × F-threshold grid, γ sweep | [EXP-004](../experiments/EXP-004-tuning.md) |
| `robustness` | Accuracy vs controlled offset, gain, noise, outliers | [EXP-005](../experiments/EXP-005-robustness.md) |
| `smalln` | Small and skewed test folders | [EXP-007](../experiments/EXP-007-small-test-sets.md) |
| `stress` | LODO and stress folders for the HARPipeline releases | [EXP-008](../experiments/EXP-008-audit-and-stress.md) |
| `fakephones` | Block fake phones × folder shapes for every HARPipeline release | [EXP-009](../experiments/EXP-009-v2-baseline-fakephones.md), [EXP-010](../experiments/EXP-010-levers-and-block-fill.md) |
| `final` | The shipped model through the real `infer.py` path | [EXP-006](../experiments/EXP-006-final.md) |
| `assessment` (opt-in, about 55 min, needs the `assessment` extra) | R7 head-to-head: LODO, fake phones incl. tiny, attacks, latency, nested weights, seeds | [EXP-011](../experiments/EXP-011-lean-head-to-head-r7.md) |

## Outputs
`docs/reports/results/<stage>.json`, `docs/reports/figures/*.{pdf,png}`, `docs/reports/generated/*.tex` and `macros.tex`. `--only` runs a subset; `assessment` merges into its existing JSON when run for some candidates only.

## Internal design
- `common.load_data()` returns the full set, the split and the device masks; `save_json` / `load_json` read and write `results/`.
- The assessment harness builds each candidate with a factory, so HARPipeline configs, `LeanEnsemble` variants and hybrids go through the same LODO, fake-phone and attack code.
- The import-linter contract keeps this module out of the inference path and the Docker image.

## Tests
`tests/test_fakephones.py`; the stages run in CI only through their unit-level helpers (the dataset is not in CI).
