"""Four ideas borrowed from other fields, tested here.

Nothing below trains a network. Each is an iterative assignment, a linear
transform, or a graph diffusion - the same class of operation as k-means, which
the rules explicitly permit.

  whiten      2104.01767 WhiteningBERT. Sentence embeddings are anisotropic and
              correlated; ZCA-whitening the bank decorrelates the axes so
              fine-grained classes ("translate" vs "spell") stop sharing a
              direction. NOT the same as mean-centering, which we measured as a
              pure loss.

  sinkhorn    2012.06166 TIM. Transductive few-shot classification as optimal
              transport: Sinkhorn-normalise the score matrix under a class prior,
              which forbids one hub class from absorbing everything. This is the
              mechanism that should lift *macro*-F1 on 150 classes.

  propagate   1810.05997 APPNP. Diffuse the predicted probabilities over a kNN
              graph of the unlabelled test items, so a lone item is corrected by
              its neighbours. Transductive, disclosed.

  localncm    Local nearest-class-mean: shrink each class centroid toward the
              query using only the k nearest bank items, so a class with two
              modes is scored by the mode that is actually near.

    PARAM_API_KEY=... python3 radical.py --task banking77
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import geometry as g


def whiten_fit(B: np.ndarray, eps: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    mu = B.mean(0, keepdims=True)
    X = B - mu
    C = (X.T @ X) / max(len(X) - 1, 1)
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-8)
    scale = 1.0 / np.sqrt(w + eps * w.mean())
    return mu, (V * scale) @ V.T


def sinkhorn(S: np.ndarray, prior: np.ndarray | None = None, tau: float = 0.05,
             iters: int = 30) -> np.ndarray:
    """Balanced assignment (Cuturi 1306.0895): rows uniform, columns follow prior."""
    n, c = S.shape
    P = np.exp((S - S.max(1, keepdims=True)) / tau)
    r = np.ones(n) / n
    q = (prior if prior is not None else np.ones(c) / c)
    q = q / q.sum()
    u = np.ones(n)
    v = np.ones(c)
    for _ in range(iters):
        u = r / (P @ v + 1e-12)
        v = q / (P.T @ u + 1e-12)
    return P * u[:, None] * v[None, :]


def propagate(P: np.ndarray, k: int = 10, alpha: float = 0.85, iters: int = 12) -> np.ndarray:
    """APPNP-style diffusion over the unlabelled test graph."""
    S = P @ P.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1)[:, :k]
    W = np.zeros_like(S)
    rows = np.arange(len(P))[:, None]
    W[rows, idx] = np.clip(S[rows, idx], 0, None)
    W /= W.sum(1, keepdims=True) + 1e-9
    F = P.copy()
    for _ in range(iters):
        F = alpha * (W @ F) + (1 - alpha) * P
    return F


def local_ncm(Q: np.ndarray, B: np.ndarray, yb: np.ndarray, n_classes: int,
              k: int = 10) -> np.ndarray:
    S = Q @ B.T
    out = np.zeros((len(Q), n_classes))
    top = np.argsort(-S, axis=1)[:, :k]
    for i in range(len(Q)):
        idx = top[i]
        w = np.clip(S[i, idx], 0, None)
        per = {}
        for j, wj in zip(idx, w):
            per.setdefault(int(yb[j]), []).append((B[j], wj))
        for c, lst in per.items():
            V = np.stack([x for x, _ in lst])
            wt = np.array([y for _, y in lst]) + 1e-9
            cent = g.centroid(V * wt[:, None])
            out[i, c] = float(Q[i] @ cent)
    return out


def metrics(S: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import f1_score

    pred = S.argmax(1)
    return float((pred == y).mean()), float(f1_score(y, pred, average="macro", zero_division=0))


def run(task: str, n: int, bank_n: int) -> dict:
    import di_eval
    import geometry as g
    from embedder import EmbedderConfig, HttpEmbedder, VectorCache

    items, labels, q = di_eval.load(task, n, 0)
    lidx = {l: i for i, l in enumerate(labels)}
    y = np.array([lidx[it["gold"]] for it in items])

    from datasets import load_dataset

    t = di_eval.TASKS[task]
    ds = load_dataset(t["hf"], t["cfg"]) if t.get("cfg") else load_dataset(t["hf"])
    tr = ds["train"]
    feat = tr.features["label"]

    def name_of(v) -> str:
        if hasattr(feat, "names"):
            return di_eval.humanise(feat.names[int(v)])
        return di_eval.humanise(str(v))

    by: dict[str, list[int]] = {}
    for i, lab in enumerate(tr["label"]):
        by.setdefault(name_of(lab), []).append(i)
    rng = np.random.default_rng(0)
    picked = []
    for k2, idx in by.items():
        picked += [idx[j] for j in rng.permutation(len(idx))[:bank_n]]

    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"),
                       VectorCache("cache/vectors.sqlite"))
    A = emb.encode_query([di_eval.humanise(x) for x in labels])
    B = emb.encode_doc([tr["text"][i] for i in picked])
    yb = np.array([lidx[name_of(tr["label"][i])] for i in picked])
    Q = emb.encode_doc([it["state"] for it in items])

    # fill missing classes with the name anchor
    cents = np.stack([g.centroid(B[yb == i]) if (yb == i).any() else A[i] for i in range(len(labels))])

    def std(S):
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)

    res = {}
    S0 = Q @ cents.T
    res["centroid"] = metrics(std(S0), y)
    res["+whiten"] = metrics(std((lambda mu, W: ((Q - mu) @ W) @ (((cents - mu) @ W)).T)(*whiten_fit(B))), y)

    mu, W = whiten_fit(B)
    Qw, Bw, Aw = (Q - mu) @ W, (B - mu) @ W, (A - mu) @ W
    Qw /= np.linalg.norm(Qw, axis=1, keepdims=True) + 1e-9
    Bw /= np.linalg.norm(Bw, axis=1, keepdims=True) + 1e-9
    cw = np.stack([g.centroid(Bw[yb == i]) if (yb == i).any() else Aw[i] / (np.linalg.norm(Aw[i]) + 1e-9)
                   for i in range(len(labels))])
    Sw = Qw @ cw.T
    res["whiten"] = metrics(std(Sw), y)

    prior = np.bincount(yb, minlength=len(labels)).astype(float)
    res["sinkhorn"] = metrics(sinkhorn(std(Sw), prior, tau=0.2, iters=50), y)
    res["sinkhorn_raw"] = metrics(sinkhorn(std(S0), np.bincount(yb, minlength=len(labels)).astype(float),
                                          tau=0.2, iters=50), y)
    P = np.exp(std(Sw) / 0.2)
    P /= P.sum(1, keepdims=True)
    res["propagate"] = metrics(propagate(P, k=10, alpha=0.7), y)
    res["localncm"] = metrics(local_ncm(Qw, Bw, yb, len(labels), k=12), y)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="banking77")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--bank", type=int, default=16)
    args = ap.parse_args()
    res = run(args.task, args.n, args.bank)
    print(f"\n{args.task}  n={args.n}  bank={args.bank}/class")
    print(f"{'method':14s} {'acc':>7s} {'macro-F1':>9s}")
    for k, (a, f) in res.items():
        print(f"{k:14s} {a:7.4f} {f:9.4f}")
    Path("runs").mkdir(exist_ok=True)
    (Path("runs") / f"radical.{args.task}.json").write_text(
        json.dumps({k: {"acc": a, "macro_f1": f} for k, (a, f) in res.items()}, indent=1))


if __name__ == "__main__":
    main()
