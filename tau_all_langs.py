"""Conformal tau for the zero-shot template path, all languages."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import geometry as g

cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
T = 0.08

def tau_from(Q, A, y, alpha=0.1):
    sims = cent(Q) @ cent(A).T
    p = np.stack([g.softmax(z, T) for z in sims])
    conf = p.max(1); pred = p.argmax(1)
    ok = (pred == y).astype(float)
    t = g.selective_threshold(conf, ok, alpha)
    keep = conf >= t if t is not None else np.zeros(len(conf), bool)
    return t, float(ok.mean()), float(keep.mean()), (float(ok[keep].mean()) if keep.any() else 0.0)

out = {}
# MASSIVE Indic: kn ml ta te ur
from datasets import load_dataset
LIDX = {l: i for i, l in enumerate(json.loads(Path("data/massive/labels.json").read_text()))}
A_massive = np.load("runs/lang22/tpl.npy")
for lang in ("kn", "ml", "ta", "te", "ur"):
    sp = load_dataset("mteb/amazon_massive_intent", lang)["test"]
    idx = np.random.default_rng(0).permutation(len(sp))[:300]
    y = np.array([LIDX[sp[int(i)]["label_text"]] for i in idx])
    Q = np.load(f"runs/lang22/Q_{lang}.npy")
    t, acc, cov, akept = tau_from(Q, A_massive, y)
    out[f"intent|{lang}"] = {"tau": t, "acc": round(acc, 3), "coverage": round(cov, 3), "acc_kept": round(akept, 3)}
    print(f"{lang}: tau {t if t is None else round(t,3)} acc {acc:.3f} cov {cov:.2f} acc@kept {akept:.3f}", flush=True)

# inltkh (news): mr gu
for lang in ("mr", "gu"):
    ds = load_dataset("ai4bharat/indic_glue", f"inltkh.{lang}")
    tr, te = ds["train"], ds["test"]
    present = sorted({int(x) for x in tr["label"]})
    idx = np.random.default_rng(0).permutation(len(te))[:300]
    y = np.array([present.index(int(te[int(i)]["label"])) for i in idx])
    Q = np.load(f"runs/lang_news/Q_{lang}.npy")
    A = np.load(f"runs/lang_news/A_{lang}.npy").reshape(4, len(present), -1).mean(0)
    t, acc, cov, akept = tau_from(Q, A, y)
    out[f"news|{lang}"] = {"tau": t, "acc": round(acc, 3), "coverage": round(cov, 3), "acc_kept": round(akept, 3)}
    print(f"{lang}: tau {t if t is None else round(t,3)} acc {acc:.3f} cov {cov:.2f} acc@kept {akept:.3f}", flush=True)
Path("runs/tau_all.json").write_text(json.dumps(out, indent=1))
print("->", len(out), "languages")

# IndicNLPNews: pa, ori
for lang in ("pa", "ori"):
    te = load_dataset("mteb/IndicNLPNewsClassification", lang)["test"]
    idx = np.random.default_rng(0).permutation(len(te))[:300]
    y = np.array([int(te[int(i)]["label"]) for i in idx])
    Q = np.load(f"runs/lang_news2/Q_{lang}.npy")
    A = np.load(f"runs/lang_news2/A_{lang}.npy").reshape(4, 4, -1).mean(0)
    t, acc, cov, akept = tau_from(Q, A, y)
    out[f"news|{lang}"] = {"tau": t, "acc": round(acc, 3), "coverage": round(cov, 3), "acc_kept": round(akept, 3)}
    print(f"{lang}: tau {t if t is None else round(t,3)} acc {acc:.3f} cov {cov:.2f} acc@kept {akept:.3f}", flush=True)

# IndicSentiment: as
sp = load_dataset("mteb/IndicSentiment", "as")["test"]
labels = sorted({str(x) for x in sp["LABEL"]})
idx = np.random.default_rng(0).permutation(len(sp))[:300]
y = np.array([labels.index(str(sp[int(i)]["LABEL"])) for i in idx])
Q = np.load("runs/lang_sent/Q_as.npy")
A = np.load("runs/lang_sent/A_as.npy").reshape(4, len(labels), -1).mean(0)
t, acc, cov, akept = tau_from(Q, A, y)
out["sentiment|as"] = {"tau": t, "acc": round(acc, 3), "coverage": round(cov, 3), "acc_kept": round(akept, 3)}
print(f"as: tau {t if t is None else round(t,3)} acc {acc:.3f} cov {cov:.2f} acc@kept {akept:.3f}", flush=True)
Path("runs/tau_all.json").write_text(json.dumps(out, indent=1))
# merge into the serving tau.json (keep existing en/hi/bn)
cur = json.loads(Path("runs/massive/tau.json").read_text())
allt = dict(cur)
allt.update({k: (v["tau"] if v["tau"] is not None else 0.0) for k, v in out.items()})
Path("runs/massive/tau.json").write_text(json.dumps(allt, indent=1))
print("merged ->", len(allt), "tau entries")
