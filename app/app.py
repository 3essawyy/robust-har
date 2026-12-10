"""Optional Hugging Face Spaces Gradio demo for Robust HAR."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from infer import load_single_sample_csv

MODEL_PATH = ROOT_DIR / "artifacts" / "model.pkl"
ACTIVITY_NAMES = {
    0: "0 - Walking",
    1: "1 - Walking Upstairs",
    2: "2 - Walking Downstairs",
    3: "3 - Sitting",
    4: "4 - Standing",
    5: "5 - Laying",
}

with MODEL_PATH.open("rb") as f:
    MODEL = pickle.load(f)


def predict_csv(file_obj) -> tuple[str, dict[str, float], str]:
    if file_obj is None:
        return "No file uploaded.", {}, "0.000 ms"

    sample = load_single_sample_csv(Path(file_obj.name))
    t0 = time.perf_counter()
    probs = MODEL.predict_proba(sample)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    pred = int(np.argmax(probs))

    prob_dict = {ACTIVITY_NAMES[i]: float(probs[i]) for i in range(6)}
    return ACTIVITY_NAMES[pred], prob_dict, f"{dt_ms:.3f} ms"


demo = gr.Interface(
    fn=predict_csv,
    inputs=gr.File(label="Upload Single-Sample HAR CSV (561 features)"),
    outputs=[
        gr.Textbox(label="Predicted Activity"),
        gr.Label(label="Class Probabilities", num_top_classes=6),
        gr.Textbox(label="Single-Sample Inference Time"),
    ],
    title="Robust Single-Sample HAR System",
    description=(
        "Upload a 561-feature HAR CSV record. Uses RobustHARPreprocessor "
        "(row-centering + single-sample OOB guard) and the LGB+MLP+SVM ensemble."
    ),
)

if __name__ == "__main__":
    demo.launch()
