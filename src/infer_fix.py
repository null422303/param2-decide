"""Can retrieval tricks fix the "answer must be inferred" failure?

BoolQ was our worst result (0.605 vs 0.575 majority). Three model-free ideas from
the IR literature, tested on the same items:

  prf        Rocchio pseudo-relevance feedback (1904.08375, 2108.06010):
             retrieve the top-k sentences for the question, add their centroid
             back into the query, re-score. The idea is that the first pass finds
             partial evidence and the second uses it.
  multiview  (2203.08372): score each passage with several views - sentence,
             section - and combine by a weighted max, instead of one granularity.
  hybrid     PRF + multiview.

No model is trained; alpha and the view weights are chosen on a held-out slice.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache, est_tokens

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--config", default="configs/bharatgen.toml")
args = ap.parse_args()

def units(text, max_tok):
    if max_tok <= 45:  # sentence mode
        import re
        out = []
        for para in text.split("\n"):
            for x in re.split(r"(?<=[.!?])\s+", para.strip()):
                if len(x) > 15:
                    out.append(x)
        return out or [text[:200]]
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    out, cur, n = [], [], 0
    for p in paras:
        t = est_tokens(p)
        if n + t > max_tok and cur:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(p); n += t
    if cur: out.append(" ".join(cur))
    return out or [text[:200]]

from datasets import load_dataset
ds = load_dataset("google/boolq")
va = ds["validation"]
rng = np.random.default_rng(0)
idx = rng.permutation(len(va["question"]))[: args.n]
rows = [{"p": va["passage"][i], "q": va["question"][i], "y": int(va["answer"][i])} for i in idx]
tr = ds["train"]; idx2 = rng.permutation(len(tr["question"]))[: max(30, args.n // 3)]
cal = [{"p": tr["passage"][i], "q": tr["question"][i], "y": int(tr["answer"][i])} for i in idx2]

emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
PREWARM = True
hyp = lambda q: (f"The answer to the question '{q}' is yes.", f"The answer to the question '{q}' is no.")

def build(rows, max_tok):
    flat, spans = [], []
    for r in rows:
        u = units(r["p"], max_tok)
        spans.append((len(flat), len(flat) + len(u)))
        flat += u
    return flat, spans

def score(rows, alpha=0.0, view="sent", k=3, beta=0.0):
    U, spans = build(rows, 40 if view == "sent" else 400)
    Up = emb.encode_doc(U)
    Q = emb.encode_query([r["q"] for r in rows])
    H = emb.encode_query([x for r in rows for x in hyp(r["q"])])
    mu = Up.mean(0, keepdims=True)
    Up = (Up - mu) / (np.linalg.norm(Up - mu, axis=1, keepdims=True) + 1e-9)
    Q = (Q - mu) / (np.linalg.norm(Q - mu, axis=1, keepdims=True) + 1e-9)
    H = (H - mu) / (np.linalg.norm(H - mu, axis=1, keepdims=True) + 1e-9)
    z = []
    for i, (a, b) in enumerate(spans):
        u = Up[a:b]
        q = Q[i]
        if alpha > 0:
            top = np.argsort(-(u @ q))[:k]
            q = q + alpha * g.centroid(u[top])
            q = q / (np.linalg.norm(q) + 1e-9)
        hy, hn = H[2 * i], H[2 * i + 1]
        if beta > 0:  # condition the hypothesis on the question
            hy = hy + beta * q; hy = hy / (np.linalg.norm(hy) + 1e-9)
            hn = hn + beta * q; hn = hn / (np.linalg.norm(hn) + 1e-9)
        sy = float(np.max(u @ hy))
        sn = float(np.max(u @ hn))
        z.append(sy - sn)
    return np.array(z)

def fit(zc, yc):
    best = (0.0, 1.0, np.inf)
    for b in np.linspace(-0.5, 0.5, 41):
        for a2 in np.linspace(0.5, 40, 40):
            p = 1 / (1 + np.exp(-(a2 * (zc - b))))
            nll = -np.mean(yc * np.log(p + 1e-9) + (1 - yc) * np.log(1 - p + 1e-9))
            if nll < best[2]: best = (float(b), float(a2), float(nll))
    return best[0], best[1]

def prewarm(rs):
    U, _ = build(rs, 40); emb.encode_doc(U)
    U2, _ = build(rs, 400); emb.encode_doc(U2)
    emb.encode_query([r["q"] for r in rs])
    emb.encode_query([x for r in rs for x in hyp(r["q"])])
prewarm(rows); prewarm(cal)
print("embeddings cached", flush=True)

yc = np.array([r["y"] for r in cal], float); yt = np.array([r["y"] for r in rows], float)
print(f"n={len(rows)} calib={len(cal)} majority={max(yt.mean(),1-yt.mean()):.3f}")
for name, alpha, view, beta in [("sentences", 0.0, "sent", 0.0),
                                ("sent+beta0.5", 0.0, "sent", 0.5),
                                ("sent+beta1.0", 0.0, "sent", 1.0),
                                ("sent+beta2.0", 0.0, "sent", 2.0),
                                ("paras", 0.0, "sec", 0.0), ("paras+beta1.0", 0.0, "sec", 1.0)]:
    zc = score(cal, alpha, view, 3, beta); zt = score(rows, alpha, view, 3, beta)
    b, a2 = fit(zc, yc)
    p = 1 / (1 + np.exp(-(a2 * (zt - b))))
    acc = float(((p > 0.5).astype(int) == yt).mean())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(yt, p))
    except Exception:
        auc = float("nan")
    print(f"  {name:18s} acc={acc:.3f} auc={auc:.3f}")
