"""Radical scoring signals for MCQ beyond cosine(question, option).

All vectors are already cached from di_all.py, so this is pure numpy.
Signals per option:
  cos    baseline cosine(question, option)
  cent   cosine against option-centred vectors (contrast within the question)
  bm25   lexical overlap question->option (Robertson & Zaragoza)
  len    log(1+tokens) - the well-known "longest answer" bias
  ooo    odd-one-out: minus mean cosine to the other options
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)

def bm25_one(q, d):
    qt = [w.lower().strip(".,?!:;\"'()") for w in q.split()]
    dt = [w.lower().strip(".,?!:;\"'()") for w in d.split()]
    if not dt: return 0.0
    s = 0.0
    for w in set(qt):
        if w and w in dt: s += dt.count(w) * 1.5 / (dt.count(w) + 1.5 * (0.25 + 0.75 * len(dt) / 30))
    return s

def run(task, n=100):
    items = di_all.load_task(task, n)
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    states = emb.encode_doc([it["state"] for it in items])
    opt_all = [t for it in items for t in it["opts"].values()]
    O = emb.encode_doc(opt_all)
    res = {k: 0 for k in ("cos", "cent", "bm25", "len", "ooo")}
    combos = {"cos+bm25": 0, "cos+len": 0, "all": 0}
    k = 0
    for i, it in enumerate(items):
        m = len(it["opts"]); keys = list(it["opts"])
        o = O[k:k+m]; k += m
        q = states[i]
        c = o @ q                                   # cos
        oc = cent(o - o.mean(0, keepdims=True)) @ q  # option-centred
        b = np.array([bm25_one(it["state"], t) for t in it["opts"].values()])
        l = np.log1p([len(t.split()) for t in it["opts"].values()])
        oo = -(o @ o.T - 1.0) / max(m - 1, 1)
        oo = -oo.sum(1)
        gold = keys.index(it["gold"])
        for name, v in (("cos", c), ("cent", oc), ("bm25", b), ("len", l), ("ooo", oo)):
            res[name] += int(np.asarray(v).argmax() == gold)
        combos["cos+bm25"] += int((z(c) + z(b)).argmax() == gold)
        combos["cos+len"] += int((z(c) + z(l)).argmax() == gold)
        combos["all"] += int((z(c) + z(b) + z(l) + z(oo)).argmax() == gold)
    n_ = len(items); ch = 1 / len(items[0]["opts"])
    def sk(a): return (a / n_ - ch) / (1 - ch) * 100
    line = f"{task:14s} " + " ".join(f"{k}={sk(v):5.1f}" for k, v in res.items())
    print(line + " | " + " ".join(f"{k}={sk(v):5.1f}" for k, v in combos.items()), flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    for t in ("arc_easy", "mmlu", "winogrande", "anli", "hellaswag", "arc_challenge"):
        run(t, a.n)
