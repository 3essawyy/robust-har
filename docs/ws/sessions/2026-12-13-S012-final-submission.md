# S012 (2026-12-13): final submission package

## Done
- `infer.py` reads header-less files and a single CSV holding every sample.
- LaTeX, figure and timing-statistics code moved from `evaluate.py` to `tools/report.py`.
- Zip: ML source, model, readme, requirements, Dockerfile only (14 files).
- Report: same page style as the design document; repository link removed; workload reworded; future work shortened to one sentence.
- Checks: 56 tests; 1,444 holdout labels identical from a clean folder and from Docker.

- After the merge (PR #25): upload copies placed in a local `docs/submission/` (not committed); manual run of `infer.py` walked through.

## Decisions
- The report PDF is submitted separately from the zip.
- No course Overleaf template exists (user).

## Open items
- Upload `dist/code_4.zip` and `docs/Report.pdf`; then tag `submission`.
- Open the demo link from another network before the deadline.

## Next
- Prepare for the discussion.
