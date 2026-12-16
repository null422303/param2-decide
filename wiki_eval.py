"""Retrieval-augmented MCQ: does Wikipedia support the correct option?

For each question: retrieve top-k chunks by cosine, then score each option by how
well the retrieved chunks support it (max / mean cosine). Compare with the plain
question-option cosine and combinations.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/wikicorpus")
C = np.vstack([np.load(f) for f in sorted(OUT.glob("emb_*.npy"))])
C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)

def run(task, n=100, k=5):
    items = di_all.load_task(task, n)
    S = cent(emb.encode_doc([it["state"] for it in items]))
    O = cent(emb.encode_doc([t for it in items for t in it["opts"].values()]))
    res = dict(cos=0, sup_max=0, sup_mean=0, combo=0)
    kk = 0
    for i, it in enumerate(items):
        m = len(it["opts"]); o = O[kk:kk+m]; kk += m
        base = o @ S[i]
        sims = C @ S[i]
        top = np.argsort(-sims)[:k]
        ctx = C[top]
        sup = o @ ctx.T
        best_max = sup.max(1); best_mean = sup.mean(1)
        g = list(it["opts"]).index(it["gold"])
        res["cos"] += int(base.argmax() == g)
        res["sup_max"] += int(best_max.argmax() == g)
        res["sup_mean"] += int(best_mean.argmax() == g)
        res["combo"] += int((z(base) + z(best_max)).argmax() == g)
    ch = 1 / len(items[0]["opts"])
    sk = lambda a: (a / n - ch) / (1 - ch) * 100
    print(f"{task:14s} k={k} " + " ".join(f"{kk2}={sk(v):5.1f}" for kk2, v in res.items()), flush=True)

if __name__ == "__main__":
    for t in ("arc_easy", "arc_challenge", "mmlu"):
        run(t, 100, k=5)
