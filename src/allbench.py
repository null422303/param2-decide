"""Apply the winning stack (ZCA / shrinkage-LDA / kNN) to every cached benchmark."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
import di_eval, improve

emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))

def cent(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def zca(C, eps=0.1):
    w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-8)
    return (V * (1.0 / np.sqrt(w + eps * w.mean()))) @ V.T

def knn_fast(S, yb, NC, k=25, tau=0.05):
    top = np.argsort(-S, axis=1)[:, :k]
    n = len(S); out = np.full((n, NC), -1e9)
    rows = np.repeat(np.arange(n), k); cols = top.ravel(); vals = S[rows, cols] / tau
    np.logaddexp.at(out, (rows, yb[cols]), vals)
    return out

def evaluate(name, B, yb, Q, yq, NC, chance):
    out = {}
    cents = np.stack([g.centroid(B[yb == c]) if (yb == c).any() else np.zeros(B.shape[1]) for c in range(NC)])
    def sk(pred):
        f = f1_score(yq, pred, average="macro", zero_division=0)
        return float(f), float((f - chance) / (1 - chance))
    out["centroid"] = sk((Q @ cents.T).argmax(1))
    # ZCA on total covariance (unlabeled)
    X = np.vstack([B, Q]); mu = X.mean(0); Xc = X - mu
    Ct = Xc.T @ Xc / len(Xc)
    Wt = zca(Ct)
    Bz, Qz = cent((B - mu) @ Wt), cent((Q - mu) @ Wt)
    cz = np.stack([g.centroid(Bz[yb == c]) if (yb == c).any() else np.zeros(B.shape[1]) for c in range(NC)])
    out["zca"] = sk((Qz @ cz.T).argmax(1))
    # shrinkage LDA
    Sw = np.zeros((B.shape[1], B.shape[1]))
    for c in range(NC):
        if (yb == c).sum() > 1:
            Xc_c = B[yb == c] - B[yb == c].mean(0); Sw += Xc_c.T @ Xc_c
    Sw /= max(len(B) - NC, 1)
    Ws = zca((1 - 0.05) * Sw + 0.05 * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0]), eps=0.0)
    Bs, Qs = cent((B - mu) @ Ws), cent((Q - mu) @ Ws)
    cs = np.stack([g.centroid(Bs[yb == c]) if (yb == c).any() else np.zeros(B.shape[1]) for c in range(NC)])
    out["lda"] = sk((Qs @ cs.T).argmax(1))
    K = knn_fast(Qs @ Bs.T, yb, NC, k=25)
    out["lda+knn"] = sk(K.argmax(1))
    print(f"{name:16s} centroid {out['centroid'][1]*100:5.1f}  zca {out['zca'][1]*100:5.1f}  "
          f"lda {out['lda'][1]*100:5.1f}  lda+knn {out['lda+knn'][1]*100:5.1f}")
    return {k: {"macro_f1": v[0], "skill": v[1]} for k, v in out.items()}

res = {}
# BANKING77
OUT = Path("runs/b77")
B = np.load(OUT / "B.npy"); Q = np.load(OUT / "Q.npy")
yb = np.load(OUT / "yb.npy"); yq = np.load(OUT / "yq.npy")
sel = []
for c in range(77): sel += list(np.where(yb == c)[0][:64])
sel = np.array(sel)
res["banking77"] = evaluate("banking77", B[sel], yb[sel], Q, yq, 77, 0.0127)

# MASSIVE en/hi/bn
d = Path("data/massive")
labels = json.loads((d / "labels.json").read_text()); lidx = {l: i for i, l in enumerate(labels)}
names = [l.replace("_", " ") for l in labels]
A = emb.encode_query(names)
for lang in ("en", "hi", "bn"):
    train = improve.read(d / f"{lang}.train.jsonl"); test = improve.read(d / f"{lang}.test.jsonl")[:600]
    bank, _ = improve.split(train, labels, 16, 8)
    B = emb.encode_doc([r["text"] for r in bank]); Q = emb.encode_doc([r["text"] for r in test])
    yb = np.array([lidx[r["label"]] for r in bank]); yq = np.array([lidx[r["label"]] for r in test])
    res[f"massive_{lang}"] = evaluate(f"massive_{lang}", B, yb, Q, yq, len(labels), 1/len(labels))

Path("runs/allbench.json").write_text(json.dumps(res, indent=1))

# --- second pass: MASSIVE at 24/class (bank+calib, already cached) and CLINC150
print()
for lang in ("en", "hi", "bn"):
    train = improve.read(d / f"{lang}.train.jsonl"); test = improve.read(d / f"{lang}.test.jsonl")[:600]
    bank, calib = improve.split(train, labels, 16, 8)
    both = bank + calib
    B = emb.encode_doc([r["text"] for r in both]); Q = emb.encode_doc([r["text"] for r in test])
    yb = np.array([lidx[r["label"]] for r in both]); yq = np.array([lidx[r["label"]] for r in test])
    res[f"massive_{lang}_24"] = evaluate(f"massive_{lang}_24", B, yb, Q, yq, len(labels), 1/len(labels))
