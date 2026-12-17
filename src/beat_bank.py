"""BANKING77: does the reference bank scale past 16 examples per class?

Sweeps bank size 16/32/64 per class and reports chance-corrected skill, the same
formula the Decision Index board uses. Decoice's published BANKING77 skill is
93.9 (zero-shot, no examples).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/b77")
OUT.mkdir(parents=True, exist_ok=True)
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))

def embed_sliced(texts, name):
    """Embed in 512-item slices, caching after each so a timeout never loses work."""
    f = OUT / f"{name}.npy"
    if f.exists():
        return np.load(f)
    got = []
    for i in range(0, len(texts), 512):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists():
            got.append(np.load(f2))
            continue
        v = emb.encode_doc(texts[i:i + 512])
        np.save(f2, v)
        got.append(v)
        print(f"  {name}: {min(i+512, len(texts))}/{len(texts)}", flush=True)
    V = np.vstack(got)
    np.save(f, V)
    return V

from datasets import load_dataset
ds = load_dataset("PolyAI/banking77")
tr, te = ds["train"], ds["test"]
names = [x.replace("_", " ") for x in tr.features["label"].names]
rng = np.random.default_rng(0)
by = {}
for i, lab in enumerate(tr["label"]):
    by.setdefault(int(lab), []).append(i)
picked = []
for c, idx in by.items():
    picked += [idx[j] for j in rng.permutation(len(idx))[:64]]

B = embed_sliced([tr["text"][i] for i in picked], "B")
yb = np.array([int(tr["label"][i]) for i in picked])
A = embed_sliced(names, "A")
Q = embed_sliced(te["text"], "Q")
yq = np.array([int(x) for x in te["label"]])
print("shapes", B.shape, Q.shape, A.shape)

from sklearn.metrics import f1_score
def cent(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

def whiten_fit(X):
    mu = X.mean(0, keepdims=True); Xc = X - mu
    C = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-8)
    W = (V * (1.0 / np.sqrt(w + 0.1 * w.mean()))) @ V.T
    return mu, W

print(f"{'bank/class':>10s} {'acc':>7s} {'macroF1':>8s} {'skill':>7s} {'whitenF1':>9s} {'whitenSkill':>11s}")
for n in (16, 32, 64):
    sel = []
    for c in range(len(names)):
        idx = np.where(yb == c)[0][:n]
        sel += list(idx)
    sel = np.array(sel)
    Bs, ys = B[sel], yb[sel]
    cents = np.stack([g.centroid(Bs[ys == c]) for c in range(len(names))])
    S = Q @ cents.T
    pred = S.argmax(1)
    mf1 = f1_score(yq, pred, average="macro", zero_division=0)
    skill = (mf1 - 0.0127) / (1 - 0.0127)
    mu, W = whiten_fit(np.vstack([Bs, Q]))
    Qw = cent((Q - mu) @ W); Bw = cent((Bs - mu) @ W)
    cw = np.stack([g.centroid(Bw[ys == c]) for c in range(len(names))])
    predw = (Qw @ cw.T).argmax(1)
    mf1w = f1_score(yq, predw, average="macro", zero_division=0)
    skillw = (mf1w - 0.0127) / (1 - 0.0127)
    print(f"{n:10d} {(pred==yq).mean():7.3f} {mf1:8.4f} {skill*100:7.1f} {mf1w:9.4f} {skillw*100:11.1f}")
