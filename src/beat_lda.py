"""Closed-form discriminants on the cached 64/class bank.

All of these are linear algebra, no optimisation loop:
  centroid       nearest class mean (current)
  whiten         ZCA on total covariance
  lda            Fisher linear discriminant: whiten by WITHIN-class covariance
                 (shrinkage towards the identity, the standard small-sample fix)
  wccn           within-class covariance normalisation (same idea, no mean term)
  kNN            soft vote over k nearest bank items
  fusion         centroid + kNN
All measured on the full 3,080-item test split, skill = (F1 - 0.0127)/(1-0.0127).
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
import geometry as g

OUT = Path("runs/b77")
B = np.load(OUT / "B.npy"); Q = np.load(OUT / "Q.npy"); A = np.load(OUT / "A.npy")
yb = np.load(OUT / "yb.npy"); yq = np.load(OUT / "yq.npy")
NC = len(A)
print("shapes", B.shape, Q.shape, "classes", NC)

def cent(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def skill(pred):
    f = f1_score(yq, pred, average="macro", zero_division=0)
    return f, (f - 0.0127) / (1 - 0.0127)

def report(name, S):
    f, s = skill(np.asarray(S).argmax(1))
    print(f"  {name:22s} macroF1 {f:.4f}  skill {s*100:5.1f}")
    return s

# subset: 64 per class
sel = []
for c in range(NC):
    idx = np.where(yb == c)[0][:64]
    sel += list(idx)
sel = np.array(sel); Bs, ys = B[sel], yb[sel]

cents = np.stack([g.centroid(Bs[ys == c]) for c in range(NC)])
report("centroid", Q @ cents.T)

# ZCA on total covariance (bank+test, transductive, unlabeled)
X = np.vstack([Bs, Q]); mu = X.mean(0); Xc = X - mu
Ctot = Xc.T @ Xc / len(Xc)
w, V = np.linalg.eigh(Ctot); w = np.maximum(w, 1e-8)
def zca(C, eps=0.1):
    w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-8)
    return (V * (1.0 / np.sqrt(w + eps * w.mean()))) @ V.T
Wt = zca(Ctot)
Qw = cent((Q - mu) @ Wt); Bw = cent((Bs - mu) @ Wt)
cw = np.stack([g.centroid(Bw[ys == c]) for c in range(NC)])
report("whiten(total)", Qw @ cw.T)

# shrinkage LDA: within-class covariance, shrink toward identity
Sw = np.zeros((B.shape[1], B.shape[1]))
for c in range(NC):
    Xc_c = Bs[ys == c] - Bs[ys == c].mean(0)
    Sw += Xc_c.T @ Xc_c
Sw /= len(Bs)
for lam in (0.05, 0.2, 0.5):
    Ws = zca((1 - lam) * Sw + lam * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0]), eps=0.0)
    Qs = cent((Q - mu) @ Ws); Bs2 = cent((Bs - mu) @ Ws)
    cs = np.stack([g.centroid(Bs2[ys == c]) for c in range(NC)])
    report(f"lda shrink={lam}", Qs @ cs.T)

# soft kNN
def knn(S, k=25, tau=0.05):
    out = np.full((len(S), NC), -1e9)
    top = np.argsort(-S, axis=1)[:, :k]
    for i in range(len(S)):
        for j in top[i]:
            c = ys[j]
            out[i, c] = np.logaddexp(out[i, c], S[i, j] / tau)
    return out
S0 = Q @ cents.T
report("knn25", knn(Q @ Bs.T, 25))
z = lambda S: (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
report("centroid+knn fusion", z(S0) + z(knn(Q @ Bs.T, 25)))

# now stack the two winners: LDA space + kNN, and the fusion
lam = 0.05
Sw2 = np.zeros((B.shape[1], B.shape[1]))
for c in range(NC):
    Xc_c = Bs[ys == c] - Bs[ys == c].mean(0)
    Sw2 += Xc_c.T @ Xc_c
Sw2 /= len(Bs)
Ws = zca((1 - lam) * Sw2 + lam * np.trace(Sw2) / Sw2.shape[0] * np.eye(Sw2.shape[0]), eps=0.0)
Qs = cent((Q - mu) @ Ws); Bw2 = cent((Bs - mu) @ Ws)
cs = np.stack([g.centroid(Bw2[ys == c]) for c in range(NC)])
Slda = Qs @ cs.T
report("lda", Slda)
report("lda + knn(25)", knn(Qs @ Bw2.T, 25))
report("lda + knn(50)", knn(Qs @ Bw2.T, 50))
report("lda + knn(25) fusion", z(Slda) + z(knn(Qs @ Bw2.T, 25)))
# transductive: pseudo-label test, refit centroids in LDA space
pseudo = (z(Slda) + z(knn(Qs @ Bw2.T, 25))).argmax(1)
c2 = []
for c in range(NC):
    m = pseudo == c
    c2.append(g.centroid(np.vstack([Bw2[ys == c], Qs[m]]) if m.any() else Bw2[ys == c]))
c2 = np.stack(c2)
report("lda+knn transduct", Qs @ c2.T)
