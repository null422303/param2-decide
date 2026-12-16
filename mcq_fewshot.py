"""Learn the MCQ scoring rule from the dataset's own train split.

Zero-shot MCQ with a frozen encoder is near chance (ARC-Easy 36 skill, MMLU 9,
WinoGrande 14). The datasets ship train splits though. This fits a linear scoring
rule over a handful of geometric features on the train split and applies it to
the test split - the same "fitted readout" idea as the bank's CV, but with
labelled examples.

Features per (question, option), all z-scored within the question:
    cos   cosine(question, option)
    bm25  lexical overlap
    len   log length
    ooo   mean cosine to the other options
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/mcqfs"); OUT.mkdir(exist_ok=True)

def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)

def feats(qv, ov, qtext, otexts):
    """ov: (m, d) option vectors, qv: (d,) question vector."""
    c = ov @ qv
    m = len(ov)
    ooo = (ov @ ov.T).sum(1) - 1.0
    b = np.array([di_all_bm25(qtext, t) for t in otexts])
    l = np.log1p([len(t.split()) for t in otexts])
    return np.stack([z(c), z(b), z(l), z(ooo)], axis=1)

def di_all_bm25(q, d):
    qt = [w.lower().strip(".,?!:;\"'()") for w in q.split()]
    dt = [w.lower().strip(".,?!:;\"'()") for w in d.split()]
    if not dt: return 0.0
    s = 0.0
    for w in set(qt):
        if w and w in dt: s += dt.count(w) * 1.5 / (dt.count(w) + 1.5 * (0.25 + 0.75 * len(dt) / 30))
    return s

def load_split(task, n, split):
    """Reuse di_all's loader by switching the split."""
    import datasets
    old = datasets.load_dataset
    def patched(name, cfg=None, **kw):
        if "split" in kw and kw["split"] in ("validation", "test"):
            kw["split"] = split
        return old(name, cfg, **kw) if cfg else old(name, **kw)
    datasets.load_dataset = patched
    try:
        return di_all.load_task(task, n)
    finally:
        datasets.load_dataset = old

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="arc_easy")
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=100)
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    train = load_split(args.task, args.n_train, "train")
    test = di_all.load_task(args.task, args.n_test)

    def build(items):
        S = emb.encode_doc([it["state"] for it in items])
        O = emb.encode_doc([t for it in items for t in it["opts"].values()])
        X, y = [], []
        k = 0
        for i, it in enumerate(items):
            m = len(it["opts"]); ov = O[k:k+m]; k += m
            f = feats(S[i], ov, it["state"], list(it["opts"].values()))
            keys = list(it["opts"]); g = keys.index(it["gold"])
            X.append(f); y += [1 if j == g else 0 for j in range(m)]
        return np.vstack(X), np.array(y), items

    Xtr, ytr, _ = build(train)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    print("weights:", dict(zip(["cos", "bm25", "len", "ooo"], np.round(clf.coef_[0], 2))))
    Xte, yte, items = build(test)
    # baseline: plain cosine only
    ok0 = 0; k = 0
    for i, it in enumerate(items):
        m = len(it["opts"]); k += m
        c = Xte[k-m:k, 0]
        ok0 += int(c.argmax() == list(it["opts"]).index(it["gold"]))
    k = 0; ok1 = 0
    for i, it in enumerate(items):
        m = len(it["opts"]); s = clf.decision_function(Xte[k:k+m]); k += m
        ok1 += int(s.argmax() == list(it["opts"]).index(it["gold"]))
    ch = 1 / len(items[0]["opts"])
    sk = lambda a: (a / len(items) - ch) / (1 - ch) * 100
    print(f"{args.task}: cos-only skill {sk(ok0):.1f} -> fitted-rule skill {sk(ok1):.1f} (acc {ok0/len(items):.2f} -> {ok1/len(items):.2f})")

if __name__ == "__main__":
    main()
