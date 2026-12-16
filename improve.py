"""Four training-free upgrades, measured on MASSIVE en/hi/bn.

Every candidate fixes a named problem:

  csls       2605.26575 / 2311.18364 hubness. A few class centroids act as hubs
             and absorb everything; CSLS subtracts each side's neighbourhood
             density. Implemented as `csls_adjust` in embedder.py but never
             fitted - this is the measurement.
  multiproto a class with two modes needs two centroids, not their average.
             2505-type argument, and k-means is explicitly allowed by the rules
             ("clustering algorithms ... via open-source libraries").
  margin     contrastive scoring: s_c - mean(top-2 others). Sharpens the
             boundary without learning anything.
  transduct  1 round of pseudo-labelling on unlabelled test inputs, then
             re-estimate centroids. Transductive: disclosed, reported separately.
  enriched   expand the option name into a sentence ("the user wants to set an
             alarm"). Tests whether label names or label glosses are the anchor.

All vectors are cached, so conditions 1-4 and 5 cost zero API calls.

    PARAM_API_KEY=... python3 improve.py --langs en hi bn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def split(rows: list[dict], labels: list[str], n_bank: int, n_calib: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    bank, calib = [], []
    for lab, items in by.items():
        order = rng.permutation(len(items))
        bank += [items[i] for i in order[:n_bank]]
        calib += [items[i] for i in order[n_bank:n_bank + n_calib]]
    return bank, calib


def csls_adjust(S: np.ndarray, k: int = 5) -> np.ndarray:
    """S' = 2*S - r(q) - r(c), the CSLS correction (1703.01925, 2311.18364).

    r(q): how crowded q's own neighbourhood is (a hub query has high r).
    r(c): how many queries already crowd this class (a hub class has high r).
    Both are means over k nearest, so a class that attracts everything is
    penalised exactly as much as it over-attracts.
    """
    kq = min(k, S.shape[1] - 1)
    rq = np.sort(S, axis=1)[:, -kq:].mean(axis=1, keepdims=True)
    kc = min(k, S.shape[0] - 1)
    rc = np.sort(S, axis=0)[-kc:, :].mean(axis=0, keepdims=True)
    return 2 * S - rq - rc


def kmeans_protos(V: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = min(k, len(V))
    if k <= 1:
        return g.centroid(V)[None, :]
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(V)
    return g.unit(km.cluster_centers_)


def evaluate(S: np.ndarray, yt: np.ndarray) -> float:
    return float((S.argmax(1) == yt).mean())


def margin(S: np.ndarray) -> np.ndarray:
    """s_c minus the mean of the two strongest competitors."""
    order = np.argsort(-S, axis=1)
    out = S.copy()
    for i in range(len(S)):
        others = order[i, 1:3]
        out[i] = S[i] - S[i, others].mean()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/massive")
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
    ap.add_argument("--n-bank", type=int, default=16)
    ap.add_argument("--n-calib", type=int, default=8)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    args = ap.parse_args()

    d = Path(args.data)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    lidx = {l: i for i, l in enumerate(labels)}
    names = [l.replace("_", " ") for l in labels]
    glosses = [f"the user wants to {l.replace('_', ' ')}" for l in labels]

    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    A = emb.encode_query(names)
    AG = emb.encode_query(glosses)

    rows_out: dict[str, dict] = {}
    for lang in args.langs:
        train = read(d / f"{lang}.train.jsonl")
        test = read(d / f"{lang}.test.jsonl")
        bank, calib = split(train, labels, args.n_bank, args.n_calib)
        Xb, Xc, Xt = (emb.encode_doc([r["text"] for r in s]) for s in (bank, calib, test))
        yb = np.array([lidx[r["label"]] for r in bank])
        yc = np.array([lidx[r["label"]] for r in calib])
        yt = np.array([lidx[r["label"]] for r in test])

        cen = g.Centerer().fit(np.vstack([A, AG, Xb, Xc]))
        a, ag, b, c, t = (cen.transform(x) for x in (A, AG, Xb, Xc, Xt))

        cents = np.stack([g.centroid(b[yb == i]) if (yb == i).any() else a[i] for i in range(len(labels))])

        res = {}
        S0 = t @ cents.T
        res["centroid"] = evaluate(S0, yt)
        res["names_only"] = evaluate(t @ a.T, yt)
        res["gloss_anchor"] = evaluate(t @ ag.T, yt)
        res["csls"] = evaluate(csls_adjust(S0), yt)
        res["margin"] = evaluate(margin(S0), yt)
        Smulti = {}
        for k in (2, 3):
            P = np.stack([kmeans_protos(b[yb == i], k) if (yb == i).sum() >= k else cents[i][None, :]
                          for i in range(len(labels))])
            S = np.stack([np.max(np.stack([pp @ v for pp in P]).reshape(len(labels), -1), axis=1)
                          for v in t])
            Smulti[k] = S
            res[f"multiproto{k}"] = evaluate(S, yt)
        # transductive: pseudo-label the unlabelled test inputs, re-estimate
        pseudo = S0.argmax(1)
        cents_t = np.stack([g.centroid(np.vstack([b[yb == i], t[pseudo == i]]))
                            if ((yb == i).any() or (pseudo == i).any()) else cents[i]
                            for i in range(len(labels))])
        res["transduct"] = evaluate(t @ cents_t.T, yt)
        res["csls+multi2"] = evaluate(csls_adjust(Smulti[2]), yt)

        rows_out[lang] = res
        print(f"[{lang}] " + "  ".join(f"{k}={v:.3f}" for k, v in res.items()))

    out = Path("runs/improve"); out.mkdir(parents=True, exist_ok=True)
    (out / "massive.json").write_text(json.dumps(rows_out, indent=1), encoding="utf-8")

    keys = list(next(iter(rows_out.values())))
    print(f"\n{'condition':14s} " + " ".join(f"{l:>6s}" for l in rows_out) + "    mean")
    for k in keys:
        vals = [rows_out[l][k] for l in rows_out]
        print(f"{k:14s} " + " ".join(f"{v:6.3f}" for v in vals) + f"  {np.mean(vals):6.3f}")
    print(f"\n-> {out/'massive.json'}")


if __name__ == "__main__":
    main()
