---
title: Robust HAR
emoji: 🏃
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Robust Human Activity Recognition (web demo)

Gradio demo of the shipped model (bonus): upload one or more record CSVs (561 features each)
and get the predicted activity for each.

Run it locally from the repository root:

```bash
pip install -r requirements.txt gradio
python app/app.py
```

The hosted demo (on Railway) runs this app with the `robust_har` package (`src/`), the trained `models/model.pkl`
and the pinned `requirements.txt`; no other files are needed.
