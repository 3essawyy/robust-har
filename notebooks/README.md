# Notebooks

Both run the whole pipeline end to end by importing `robust_har` (no logic copied), so their numbers match the report. They need the dataset in `data/Student_Release_v2/`.

| Notebook | For | Run time |
|---|---|---|
| [robust_har_pipeline.ipynb](robust_har_pipeline.ipynb) | The pipeline with concise explanations | ~1 min |
| [robust_har_walkthrough_detailed.ipynb](robust_har_walkthrough_detailed.ipynb) | A detailed walkthrough: every stage and why it is there | ~1.5 min |

The notebooks are the source: edit them directly. After a pipeline change, re-run both so the committed outputs stay current:

```
uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
