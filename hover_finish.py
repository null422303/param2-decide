"""Finish HoVer: 3-class logistic on lexical-overlap features, trained on the train split."""
from __future__ import annotations
import re, httpx, numpy as np
from sklearn.linear_model import LogisticRegression

STOP = set("a an the of to in on at for with by from as is are was were be been being that this these those it its which who whom when where why how and or but if then than so such not no nor".split())
NEG = re.compile(r"\b(not|no|never|n't)\b")

def fetch(split, offs):
    rows = []
    for off in offs:
        r = httpx.get("https://datasets-server.huggingface.co/rows", params={
            "dataset": "Dzeniks/hover-3way", "config": "default", "split": split,
            "offset": off, "length": 100}, timeout=60)
        rows += [x["row"] for x in r.json().get("rows", [])]
    return rows

def toks(s): return re.findall(r"[a-z]+", s.lower())
def ctoks(s): return [w for w in toks(s) if w not in STOP and len(w) > 2]

def feats(r):
    c, e = r["claim"], r["evidence"]
    tc, te = set(toks(c)), set(toks(e))
    cc, ce = set(ctoks(c)), set(ctoks(e))
    ov = len(tc & te) / max(len(tc), 1)
    ovc = len(cc & ce) / max(len(cc), 1)
    jac = len(tc & te) / max(len(tc | te), 1)
    bg_c = set(zip(toks(c), toks(c)[1:])); bg_e = set(zip(toks(e), toks(e)[1:]))
    bg = len(bg_c & bg_e) / max(len(bg_c), 1)
    neg = float(bool(NEG.search(c.lower())))
    num = float(bool(set(re.findall(r"\d+", c)) & set(re.findall(r"\d+", e))))
    return [ov, ovc, jac, bg, neg, num, np.log1p(len(c.split())), np.log1p(len(e.split())), len(cc)]

if __name__ == "__main__":
    tr = fetch("train", list(range(0, 1500, 100)))
    va = fetch("validation", [0, 100])      # the original sample
    va2 = fetch("validation", [400, 500])   # fresh sample
    Xtr = np.array([feats(r) for r in tr]); ytr = np.array([int(r["label"]) for r in tr])
    Xva = np.array([feats(r) for r in va]); yva = np.array([int(r["label"]) for r in va])
    Xva2 = np.array([feats(r) for r in va2]); yva2 = np.array([int(r["label"]) for r in va2])
    print("train", len(ytr), np.bincount(ytr).tolist())
    for C in (1.0,):
        clf = LogisticRegression(max_iter=3000, C=C).fit(Xtr, ytr)
        print("feat weights (class 2=refute):", dict(zip("ov ovc jac bg neg num lc le cc".split(), np.round(clf.coef_[2], 2))))
        for name, X, y in (("val", Xva, yva), ("fresh", Xva2, yva2)):
            p = clf.predict(X)
            acc = (p == y).mean()
            print(f"  {name}: acc {acc:.3f} skill {(acc - 1/3)/(2/3)*100:.1f}")
