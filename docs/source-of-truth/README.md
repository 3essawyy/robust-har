# Source of truth

Only material **given to us** lives here: the brief, its requirements, and what the course staff told us. When anything else disagrees with these files, these win. Our own artefacts (decisions, experiments, releases, acceptance tests, literature) are in [../ws/log/](../ws/log/).

| File | What | Notes |
|---|---|---|
| [Pattern_Recognition_Project_Fall_2026.pdf](Pattern_Recognition_Project_Fall_2026.pdf) | Official project brief (8 pages) | Authoritative |
| [REQ-requirements.md](REQ-requirements.md) | The brief paraphrased into traceable `REQ-*` IDs | The PDF wins if they disagree |
| [staff-questions.md](staff-questions.md) | Questions for the course staff and their answers | |

## Dataset
The TA re-release `Student_Release_v2` (Device_A and Device_B) is the only data used; `uv run har-download --archive <zip>` extracts it to `data/Student_Release_v2/`. It is never committed. The first release and its `eval_data` are retired.

## External references
| Topic | Link |
|---|---|
| scikit-learn user guide | https://scikit-learn.org/stable/user_guide.html |
| LightGBM | https://lightgbm.readthedocs.io/ |
| UCI HAR dataset (where the features come from) | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones |
| uv | https://docs.astral.sh/uv/ |
| Hugging Face Spaces (Gradio SDK) | https://huggingface.co/docs/hub/spaces-sdks-gradio |
