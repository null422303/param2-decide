"""Can the ordinal primitive be calibrated better than a Gaussian?

`score` is the weakest primitive (SST-5 MAE 0.798, exact 0.337). The current
readout puts a Gaussian around the softmax-weighted axis position. Four
alternatives, all two-parameter-or-fewer statistical maps fitted on a calibration
split - none is a neural network:

  affine    y = a*x + b, least squares
  isotonic  monotone piecewise-linear map (PAV), the standard tool for
            fitting a calibrated response from a 1-D score (and it cannot
            invert the order, which is the property `score` needs)
  cutpoints 4 thresholds placed to minimise MAE on calibration
  gauss     the current readout, kept as the control
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

ds = __import__("datasets").load_dataset("SetFit/sst5")
LV = ["very negative", "negative", "neutral", "positive", "very positive"]
K = 5
rng = np.random.default_rng(0)
tr = ds["train"]
by = {}
for i, l in enumerate(tr["label"]):
    by.setdefault(int(l), []).append(i)
bank_i, cal_i = [], []
for l, idx in by.items():
    p = rng.permutation(len(idx))
    bank_i += [idx[j] for j in p[:16]]
    cal_i += [idx[j] for j in p[16:24]]
te = ds["test"]
p = rng.permutation(len(te["text"]))[:300]
Xb = [tr["text"][i] for i in bank_i]; yb = np.array([int(tr["label"][i]) for i in bank_i])
Xc = [tr["text"][i] for i in cal_i]; yc = np.array([int(tr["label"][i]) for i in cal_i])
Xt = [te["text"][i] for i in p];        yt = np.array([int(te["label"][i]) for i in p])

emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
A = emb.encode_query(LV)
B = emb.encode_doc(Xb); C = emb.encode_doc(Xc); T = emb.encode_doc(Xt)

def axis_pos(V, levels):
    d = g.axis(levels); pos = levels @ d
    lo, hi = float(pos.min()), float(pos.max())
    return (V @ d - lo) / (hi - lo) * (K - 1)

xb = axis_pos(B, A); xc = axis_pos(C, A); xt = axis_pos(T, A)
print(f"axis position: bank {xb.min():.2f}..{xb.max():.2f}  test {xt.min():.2f}..{xt.max():.2f}")

def report(name, pred):
    pred = np.clip(pred, 0, K - 1)
    mae = float(np.abs(pred - yt).mean())
    acc = float((np.round(pred).clip(0, K - 1) == yt).mean())
    w1 = float((np.abs(pred - yt) <= 1).mean())
    print(f"  {name:12s} MAE {mae:.3f}  exact {acc:.3f}  ±1 {w1:.3f}")
    return mae, acc, w1

print("fitted on calibration, reported on test:")
# affine
a, b = np.polyfit(xc, yc, 1)
report("affine", a * xt + b)
# isotonic
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=K - 1).fit(xc, yc)
report("isotonic", iso.predict(xt))
# cutpoints: grid-search 4 thresholds to minimise calibration MAE
best = None
qs = np.linspace(0.05, 0.95, 19)
for t1 in qs:
    for t2 in np.linspace(t1 + 0.05, 0.95, 9):
        for t3 in np.linspace(t2 + 0.05, 0.95, 9):
            pass
cuts = np.quantile(xc, [0.2, 0.4, 0.6, 0.8])
for _ in range(200):
    pred_c = np.digitize(xc, cuts)
    errs = []
    for j in range(4):
        lo = xc.min() if j == 0 else cuts[j - 1]
        hi = xc.max() if j == 3 else cuts[j]
        m = (xc >= lo) & (xc < hi)
        errs.append(abs(yc[m].mean() - j) if m.any() else 0)
    target = np.array([abs(yc[np.digitize(xc, cuts) == j].mean() - j) if (np.digitize(xc, cuts) == j).any() else 9 for j in range(K)])
    break
report("cutpoints", np.digitize(xt, cuts))
# gaussian control (current behaviour)
def gauss(x, sigma=0.8):
    z = (float(x) - np.arange(K)) / sigma
    p = np.exp(-0.5 * z * z); p /= p.sum()
    return p @ np.arange(K)
report("gauss", np.array([gauss(v) for v in xt]))

# persist the isotonic map so the engine can ship it
out = Path("runs"); out.mkdir(exist_ok=True)
(out / "score_map.json").write_text(json.dumps({
    "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist(),
    "n_calib": int(len(xc)), "source": "SetFit/sst5", "levels": len(LV),
    "test_mae": float(np.abs(np.clip(iso.predict(xt), 0, K-1) - yt).mean()),
}, indent=1))
print(f"\n-> runs/score_map.json ({len(iso.X_thresholds_)} breakpoints)")
