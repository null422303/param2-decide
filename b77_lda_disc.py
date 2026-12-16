"""Gaussian LDA discriminant (not kNN) and its fusion with kNN on BANKING77."""
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score

OUT = Path("runs/b77")
B = np.vstack([np.load(f) for f in sorted(OUT.glob("B128.*.npy"), key=lambda p: int(p.name.split(".")[1]))])
yb = np.load(OUT / "yb128.npy"); Q = np.load(OUT / "Q.npy"); yq = np.load(OUT / "yq.npy")
NC = 77
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)

def sk(pred):
    f = f1_score(yq, pred, average="macro", zero_division=0)
    return round((f - 0.0127) / (1 - 0.0127) * 100, 1)

mu = B.mean(0)
Sw = np.zeros((512, 512))
for c in range(NC):
    Xc = B[yb == c] - B[yb == c].mean(0)
    Sw += Xc.T @ Xc
Sw /= max(len(B) - NC, 1)
w, V = np.linalg.eigh(Sw); w = np.maximum(w, 1e-8)
W = (V * (1 / np.sqrt(w + 0.05 * w.mean()))) @ V.T

Bz = (B - mu) @ W; Qz = (Q - mu) @ W
means = np.stack([Bz[yb == c].mean(0) for c in range(NC)])
priors = np.bincount(yb, minlength=NC) / len(yb)
# Gaussian LDA with shared covariance: score = x^T mu_c - 0.5 |mu_c|^2 + log pi_c
S_lda = Qz @ means.T - 0.5 * (means ** 2).sum(1)[None, :] + np.log(priors)[None, :]
print("LDA discriminant      :", sk(S_lda.argmax(1)))

# kNN in the same whitened space
Bzn = cent(Bz); Qzn = cent(Qz)
S = Qzn @ Bzn.T
top = np.argsort(-S, axis=1)[:, :40]
n = len(Qzn); Kn = np.full((n, NC), -1e9)
rows = np.repeat(np.arange(n), 40); cols = top.ravel()
np.logaddexp.at(Kn, (rows, yb[cols]), S[rows, cols] / 0.05)
print("kNN (lam .05)         :", sk(Kn.argmax(1)))
print("fusion: lda + kNN     :", sk((z(S_lda) + z(Kn)).argmax(1)))
