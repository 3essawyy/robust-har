# Module: deploy

- **Owner:** Mohamed Karamallah
- **Status:** Implemented (HF Space deployment pending)
- **Code:** `Dockerfile`, `.dockerignore`, `app/`, `tools/build_space.py`, `tools/package_submission.py`
- **ADRs:** [ADR-009](../decisions/ADR-009-docker-image.md), [ADR-010](../decisions/ADR-010-hf-space.md), [ADR-020](../decisions/ADR-020-ship-lean-corrector-r7.md) (LightGBM at runtime)

## Responsibility
Everything that leaves the repository: Docker image, Hugging Face Space, submission zip.

## Interfaces
| Artefact | Command | Contract |
|---|---|---|
| Docker image | `docker build -t robust-har .`; `docker run --rm --network none -v <data>:/data:ro -v "$PWD/out":/out robust-har` | `results.txt` and `time.txt` in `/out`; offline; non-root |
| HF Space folder | `uv run python tools/build_space.py` → `dist/hf_space/` | Gradio app + `robust_har` + model + pinned requirements |
| Submission zip | `HAR_TEAM=4 uv run poe package` → `dist/code_4.zip` | `readme.md`, `requirements.txt`, `infer.py`, `models/model.pkl`, `Dockerfile`, `src/`, `tests/`, `tools/`, `app/`, `docs/` (incl. results and this design PDF), deliverable notebook |

## Internal design
- Image: `python:3.12-slim`, `pip install -r requirements.txt`, then a symlink of scikit-learn's bundled `libgomp` to `/usr/lib/libgomp.so.1`. LightGBM needs OpenMP, and `apt-get` is not reachable from every network, so the image reuses the copy scikit-learn ships. A load check runs at build time.
- `requirements.txt` mirrors the runtime dependencies in `pyproject.toml` (checked by `tests/test_architecture.py`); `lightgbm` is a runtime dependency since R7; PyTorch is not (only the `assessment` extra needs it).

## Verified
| Check | Result |
|---|---|
| Docker build + run on the holdout (R7, S008) | 1444 lines, 2.4 ms mean per record ([TC-010](../source-of-truth/acceptance-test-definitions.md)) |
| Zip in a fresh pip venv (R7, S008) | `infer.py` runs, 1.9 ms mean ([TC-013](../source-of-truth/acceptance-tests.md)) |
| CI | builds the image and runs it on synthetic data on every PR |

## Known limitations
HF Space is not deployed yet (bonus, T-011).
