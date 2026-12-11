# Source of truth

What we must deliver (the brief and its requirements), how we prove it (acceptance tests), what the staff told us, and what is shipped. When another doc disagrees with these files, these win; for the design itself see [../hld.md](../hld.md).

| File | What | Notes |
|---|---|---|
| [Pattern_Recognition_Project_Fall_2026.pdf](Pattern_Recognition_Project_Fall_2026.pdf) | Official project brief (8 pages) | Authoritative |
| [REQ-requirements.md](REQ-requirements.md) | The brief as traceable `REQ-*` IDs | Used by tasks and TCs |
| [acceptance-tests.md](acceptance-tests.md) | Traceability matrix REQ → TC → task, and the TC index with status | Update status whenever a TC is run |
| [acceptance-test-definitions.md](acceptance-test-definitions.md) | Steps and expected result of each `TC-NNN`, with evidence | |
| [staff-questions.md](staff-questions.md) | Questions for the course staff and their answers | |
| [releases.md](releases.md) | Every shipped `models/model.pkl` (R1-R7): config, data, numbers, fallback | **What is shipped now** |
| [literature.md](literature.md) | Literature notes (HAR, domain generalization, robust scaling) | Feeds the report's related work (T-014) |

## Dataset
Only the TA re-release `Student_Release_v2` (Device_A + Device_B) is used ([ADR-015](../decisions/ADR-015-dataset-v2-and-validation.md)); `uv run har-download --archive <zip>` extracts it to `data/Student_Release_v2/` ([SG-001](../guides/SG-001-setup-and-run.md)). It is never committed. The first release and its `eval_data` are retired.

## External references
| Topic | Link | Used by |
|---|---|---|
| scikit-learn user guide | https://scikit-learn.org/stable/user_guide.html | models, features, preprocessing |
| LightGBM | https://lightgbm.readthedocs.io/ | models (R7) |
| UCI HAR dataset (the feature definitions this data comes from) | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones | data, report |
| uv | https://docs.astral.sh/uv/ | tooling |
| Hugging Face Spaces (Gradio SDK) | https://huggingface.co/docs/hub/spaces-sdks-gradio | deploy |
