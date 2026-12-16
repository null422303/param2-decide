"""Fully finish the CV-selected readout on BANKING77 (128/class bank)."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.covariance import LedoitWolf

OUT = Path("runs/b77")
files = sorted(OUT.glob("B128.*.npy"), key=lambda p: int(p.name.split(".")[1]))
B = np.vstack([np.load(f) for f in files]); yb = np.load(OUT / "yb128.npy")
Q = np.load(OUT / "Q.npy"); yq = np.load(OUT / "yq.npy")
NC = 77
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def sk(pred):
    f = f1_score(yq, pred, average="macro", zero_division=0)
    return round((f - 0.0127) / (1 - 0.0127) * 100, 1)

def lda_whiten(Bs, ys, lam=None, lw=False):
    D = Bs.shape[1]
    mu = Bs.mean(0)
    Xc = np.empty_like(Bs)
    for c in range(NC):
        m = ys == c
        Xc[m] = Bs[m] - Bs[m].mean(0)
    if lw:
        W = LedoitWolf().fit(Xc).covariance_
        w, V = np.linalg.eigh(W); w = np.maximum(w, 1e-10)
        return mu, (V * (1 / np.sqrt(w))) @ V.T
    Sw = Xc.T @ Xc / max(len(Bs) - NC, 1)
    w, V = np.linalg.eigh(Sw); w = np.maximum(w, 1e-8)
    return mu, (V * (1 / np.sqrt(w + lam * w.mean()))) @ V.T

def knn_scores(Qz, Bz, ys, k=40, tau=0.05):
    S = Qz @ Bz.T
    top = np.argsort(-S, axis=1)[:, :k]
    n = len(Qz); out = np.full((n, NC), -1e9)
    rows = np.repeat(np.arange(n), k); cols = top.ravel()
    np.logaddexp.at(out, (rows, ys[cols]), S[rows, cols] / tau)
    return out

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "lw"
    if mode == "lw":
        for lw in (True,):
            mu, W = lda_whiten(B, yb, lw=lw)
            Bz = cent((B - mu) @ W); Qz = cent((Q - mu) @ W)
            for k in (25, 40):
                print(f"LedoitWolf k={k}:", sk(knn_scores(Qz, Bz, yb, k=k).argmax(1)), flush=True)
    elif mode == "lam":
        for lam in (0.02, 0.05, 0.15):
            mu, W = lda_whiten(B, yb, lam=lam)
            Bz = cent((B - mu) @ W); Qz = cent((Q - mu) @ W)
            print(f"lam={lam}:", sk(knn_scores(Qz, Bz, yb, k=40).argmax(1)), flush=True)
