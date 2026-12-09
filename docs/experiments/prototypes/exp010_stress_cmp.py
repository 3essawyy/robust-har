"""EXP-008 stress scenarios for the named release configs (gate decision, S007)."""
import numpy as np
from robust_har.experiments.common import load_data
from robust_har.experiments.stress import scenarios
from robust_har.models.final import RELEASES
from robust_har.models.pipeline import HARPipeline

d = load_data()
tr = d.train
models = {k: HARPipeline(c).fit(tr.X, tr.y, tr.devices) for k, c in RELEASES.items()}
half = int((d.val_devices == d.val_devices[0]).sum())
print(f"{'scenario':62s} " + " ".join(f"{k:>9s}" for k in models))
for name, X, y, part in scenarios(d.X_val, d.y_val, half):
    accs = []
    for m in models.values():
        p = m.predict(X)
        accs.append((p == y).mean() if part is None else (p[part] == y[part]).mean())
    print(f"{name[:62]:62s} " + " ".join(f"{100*a:9.1f}" for a in accs), flush=True)
