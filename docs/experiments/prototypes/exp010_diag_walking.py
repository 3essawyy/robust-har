"""Lever 4 diagnosis: why do walking-only folders with a big offset score 84.7 %?"""

import numpy as np

from robust_har.evaluation.shift import apply_block, random_block_phones
from robust_har.experiments.common import load_data
from robust_har.experiments.fakephones import BASE_DEVICE
from robust_har.models.final import FINAL_CONFIG
from robust_har.models.pipeline import HARPipeline

data = load_data()
clean = data.val_devices == BASE_DEVICE
X, y = data.X_val[clean], data.y_val[clean]
pipe = HARPipeline(FINAL_CONFIG).fit(data.train.X, data.train.y, data.train.devices)
phones = [p for p in random_block_phones(30, X.shape[1]) if abs(p.offset) >= 5]
w = y == 0
print(f"walking rows: {w.sum()}")
print(" start width  offset | acc  | k  own-stats? shift_scores | corrected% | acc if forced ref")
for ph in phones:
    Xp = apply_block(X, ph)[w]
    yw = y[w]
    ad = pipe.adapt(Xp)
    acc = (pipe.predict(Xp, ad) == yw).mean()
    Xc = pipe.correct(Xp)
    corrected = np.mean([pipe.corrector_.offset_of(r)[0] != 0.0 for r in Xp])
    scores = [
        pipe.shift_score(Xc[ad.assignment.labels == c][:, pipe.support]) for c in range(ad.n_devices)
    ]
    # force reference stats on every cluster (= what the gate should have done)
    ad.stats = [pipe.reference_.subset(pipe.support)] * ad.n_devices
    ad.fallback = [True] * ad.n_devices
    acc_ref = (pipe.predict(Xp, ad) == yw).mean()
    own = [not f for f in pipe.adapt(Xp).fallback]
    print(f"{ph.start:5d} {ph.width:5d} {ph.offset:7.2f} | {100*acc:5.1f} | {ad.n_devices}  {own} "
          f"{[round(s, 3) for s in scores]} | {100*corrected:5.1f} | {100*acc_ref:5.1f}")
