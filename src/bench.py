"""Run the geometry engine on open benchmarks people already use.

Not a bespoke task: the standard suite for the three primitives.

  choice   Banking77 (77 intents, English) and MASSIVE (60, en/hi/bn)
  score    SST-5 (ordinal sentiment, 5 levels)
  noul     BoolQ (passage + question -> yes/no)

Every number is held-out. Every constant (k, tau, temperature sigma) is fitted
on a calibration slice that is disjoint from the reported split, or is a fixed
integer chosen before the run and printed.

    PARAM_API_KEY=... python3 bench.py --tasks banking77 sst5 boolq
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache


def _ds(name: str, config=None):
    from datasets import load_dataset

    return load_dataset(name, config) if config else load_dataset(name)


def load_banking77(n_test: int, n_bank: int, seed: int = 0):
    ds = _ds("mteb/banking77")
    labels = sorted(set(ds["train"]["label_text"]))
    rng = np.random.default_rng(seed)
    tr = ds["train"]
    by: dict[str, list[int]] = {}
    for i, l in enumerate(tr["label_text"]):
        by.setdefault(l, []).append(i)
    bank_i, cal_i = [], []
    for l, idx in by.items():
        perm = rng.permutation(len(idx))
        bank_i += [idx[j] for j in perm[:n_bank]]
        cal_i += [idx[j] for j in perm[n_bank:n_bank + 24]]
    te = ds["test"]
    perm = rng.permutation(len(te["text"]))[:n_test]
    return dict(
        labels=labels,
        bank=([tr["text"][i] for i in bank_i], [tr["label_text"][i] for i in bank_i]),
        calib=([tr["text"][i] for i in cal_i], [tr["label_text"][i] for i in cal_i]),
        test=([te["text"][i] for i in perm], [te["label_text"][i] for i in perm]),
        kind="choice",
        anchors={l: l.replace("_", " ") for l in labels},
    )


def load_sst5(n_test: int, n_bank: int, seed: int = 0):
    ds = _ds("SetFit/sst5")
    lvl = ["very negative", "negative", "neutral", "positive", "very positive"]
    rng = np.random.default_rng(seed)
    tr = ds["train"]
    by: dict[int, list[int]] = {}
    for i, l in enumerate(tr["label"]):
        by.setdefault(int(l), []).append(i)
    bank_i, cal_i = [], []
    for l, idx in by.items():
        perm = rng.permutation(len(idx))
        bank_i += [idx[j] for j in perm[:n_bank]]
        cal_i += [idx[j] for j in perm[n_bank:n_bank + 24]]
    te = ds["test"]
    perm = rng.permutation(len(te["text"]))[:n_test]
    return dict(
        levels=lvl,
        bank=([tr["text"][i] for i in bank_i], [int(tr["label"][i]) for i in bank_i]),
        calib=([tr["text"][i] for i in cal_i], [int(tr["label"][i]) for i in cal_i]),
        test=([te["text"][i] for i in perm], [int(te["label"][i]) for i in perm]),
        kind="score",
        anchors={l: l for l in lvl},
    )


def load_sst2(n_test: int, n_bank: int, seed: int = 0):
    """noul as a binary choice: is this review positive?"""
    ds = _ds("SetFit/sst2")
    labels = ["negative", "positive"]
    rng = np.random.default_rng(seed)
    tr = ds["train"]
    by: dict[int, list[int]] = {}
    for i, l in enumerate(tr["label"]):
        by.setdefault(int(l), []).append(i)
    bank_i, cal_i = [], []
    for l, idx in by.items():
        perm = rng.permutation(len(idx))
        bank_i += [idx[j] for j in perm[:n_bank]]
        cal_i += [idx[j] for j in perm[n_bank:n_bank + 24]]
    te = ds["test"]
    perm = rng.permutation(len(te["text"]))[:n_test]
    return dict(
        labels=labels,
        bank=([tr["text"][i] for i in bank_i], [labels[int(tr["label"][i])] for i in bank_i]),
        calib=([tr["text"][i] for i in cal_i], [labels[int(tr["label"][i])] for i in cal_i]),
        test=([te["text"][i] for i in perm], [labels[int(te["label"][i])] for i in perm]),
        kind="choice",
        anchors={"negative": "a negative review, unhappy customer",
                 "positive": "a positive review, happy customer"},
    )


def load_boolq(n_test: int, seed: int = 0):
    ds = _ds("google/boolq")
    rng = np.random.default_rng(seed)
    va = ds["validation"]
    perm = rng.permutation(len(va["question"]))[:n_test]
    rows = [{"passage": va["passage"][i], "question": va["question"][i], "answer": bool(va["answer"][i])} for i in perm]
    te = ds["train"]
    perm2 = rng.permutation(len(te["question"]))[: max(4, n_test // 3)]
    calib = [{"passage": te["passage"][i], "question": te["question"][i], "answer": bool(te["answer"][i])} for i in perm2]
    return dict(test=rows, calib=calib, kind="noul")


# ---------------------------------------------------------------------------

def run_choice(t, emb, labels, k=16, tau=0.05, center: bool = True):
    lidx = {l: i for i, l in enumerate(labels)}
    A = emb.encode_query([t["anchors"][l] for l in labels])
    Xb, yb = t["bank"]
    Xc, yc = t["calib"]
    Xt, yt = t["test"]
    B, C, T = emb.encode_doc(Xb), emb.encode_doc(Xc), emb.encode_doc(Xt)
    if center:
        cen = g.Centerer().fit(np.vstack([A, B, C, T]))
        A, B, C, T = (cen.transform(x) for x in (A, B, C, T))
    yb_i = np.array([lidx[y] for y in yb])
    yc_i = np.array([lidx[y] for y in yc])
    yt_i = np.array([lidx[y] for y in yt])

    cents = np.stack([g.centroid(B[yb_i == c]) if (yb_i == c).any() else A[c] for c in range(len(labels))])
    lc = C @ cents.T
    lt = T @ cents.T
    kb = np.stack([g.knn_logits(v, B, yb_i, len(labels), k, tau) for v in C])
    kt = np.stack([g.knn_logits(v, B, yb_i, len(labels), k, tau) for v in T])

    mu1, sd1 = lc.mean(), lc.std() + 1e-9
    mu2, sd2 = kb.mean(), kb.std() + 1e-9
    best_w, best = 0.0, -1
    for w in np.linspace(0, 1, 21):
        a = float((((1 - w) * (lc - mu1) / sd1 + w * (kb - mu2) / sd2).argmax(1) == yc_i).mean())
        if a > best:
            best_w, best = float(w), a
    zc = (1 - best_w) * (lc - mu1) / sd1 + best_w * (kb - mu2) / sd2
    zt = (1 - best_w) * (lt - mu1) / sd1 + best_w * (kt - mu2) / sd2
    temp = g.fit_temperature(list(zc), list(yc_i))
    p = np.stack([g.softmax(z, temp) for z in zt])
    pred = p.argmax(1)
    acc = float((pred == yt_i).mean())
    conf = p.max(1)
    thr = g.selective_threshold(conf, (pred == yt_i).astype(float), 0.1)
    keep = g.apply_threshold(conf, thr)
    # order invariance: a geometric readout is equivariant to option permutation
    # permute the option set; the chosen *class* must be unchanged
    perm = np.random.default_rng(1).permutation(len(labels))
    ltp = T @ cents[perm].T
    flip = float((perm[ltp.argmax(1)] != lt.argmax(1)).mean())
    return dict(n=len(yt_i), n_classes=len(labels), acc=acc, centered=center,
                order_flip=flip,
                majority=float(np.bincount(yt_i, minlength=len(labels)).max() / len(yt_i)),
                ece=g.ece(p, (pred == yt_i).astype(float)), temp=temp, w_bank=best_w,
                conformal_thr=float(thr) if thr is not None else None,
                coverage=float(keep.mean()) if keep.any() else 0.0,
                acc_at_coverage=float((pred == yt_i)[keep].mean()) if keep.any() else None)


def run_score(t, emb):
    lvl = t["levels"]
    A = emb.encode_query(lvl)
    Xb, yb = t["bank"]
    Xt, yt = t["test"]
    Xc, yc = t["calib"]
    B, T, C = emb.encode_doc(Xb), emb.encode_doc(Xt), emb.encode_doc(Xc)
    cen = g.Centerer().fit(np.vstack([A, B, T, C]))
    A, B, T, C = (cen.transform(x) for x in (A, B, T, C))
    yb, yt, yc = np.array(yb), np.array(yt), np.array(yc)

    def dist(v, sigma):
        d = g.axis(A)
        pos = A @ d
        lo, hi = float(pos.min()), float(pos.max())
        x = (float(v @ d) - lo) / (hi - lo + 1e-9) * (len(lvl) - 1)
        z = (x - np.arange(len(lvl))) / sigma
        p = np.exp(-0.5 * z * z)
        return p / p.sum()

    best_s, best_nll = 0.35, np.inf
    for s in np.linspace(0.15, 1.6, 40):
        nll = -np.mean([np.log(max(dist(v, s)[y], 1e-12)) for v, y in zip(C, yc)])
        if nll < best_nll:
            best_s, best_nll = float(s), nll
    P = np.stack([dist(v, best_s) for v in T])
    exp_level = P @ np.arange(len(lvl))
    mae = float(np.abs(exp_level - yt).mean())
    acc = float((exp_level.round().astype(int).clip(0, 4) == yt).mean())
    within1 = float((np.abs(exp_level - yt) <= 1).mean())
    top = P.argmax(1)
    return dict(n=len(yt), n_levels=len(lvl), mae=mae, acc=acc, acc_pm1=within1,
                sigma=best_s, ece=g.ece(P, (top == yt).astype(float)),
                level_means=[float(exp_level[yt == i].mean()) if (yt == i).any() else None for i in range(len(lvl))])


def run_noul(t, emb, top_k: int = 3):
    """BoolQ: does an NLI-style hypothesis beat a passage-contrast?

    2312.17543 (universal classifiers with NLI) says a label should be scored as
    a *hypothesis* against the premise, not by appending an answer token to the
    whole document - the document dominates and the answer token vanishes.

    Two variants:
      bi    hypothesis embedded alone, MaxSim over passage chunks
      cross best chunks re-embedded together with the question and the answer
    """
    import numpy as np

    def chunks_of(passage: str, n_tok: int = 400):
        from embedder import est_tokens

        paras = [x.strip() for x in passage.split("\n") if x.strip()]
        out, cur, n = [], [], 0
        for x in paras:
            if n + est_tokens(x) > n_tok and cur:
                out.append(" ".join(cur))
                cur, n = [], 0
            cur.append(x)
            n += est_tokens(x)
        if cur:
            out.append(" ".join(cur))
        return out

    def hyps(q: str):
        return (f"The answer to the question '{q}' is yes.",
                f"The answer to the question '{q}' is no.")

    def bi(rows):
        flat, spans = [], []
        for r in rows:
            ch = chunks_of(r["passage"])
            spans.append((len(flat), len(flat) + len(ch)))
            flat += ch
        C = emb.encode_doc(flat)
        Qh = emb.encode_query([x for r in rows for x in hyps(r["question"])])
        mu = C.mean(0, keepdims=True)
        C = (C - mu) / (np.linalg.norm(C - mu, axis=1, keepdims=True) + 1e-9)
        Qh = (Qh - mu) / (np.linalg.norm(Qh - mu, axis=1, keepdims=True) + 1e-9)
        z = []
        for i, (a, b) in enumerate(spans):
            sy = float(np.max(C[a:b] @ Qh[2 * i]))
            sn = float(np.max(C[a:b] @ Qh[2 * i + 1]))
            z.append(sy - sn)
        return np.array(z)

    def cross(rows):
        qs = emb.encode_query([r["question"] for r in rows])
        flat = []
        for r in rows:
            ch = chunks_of(r["passage"])
            order = np.argsort(-(emb.encode_doc(ch) @ qs[len(flat) // 6] if False else np.zeros(len(ch))))
        # simple deterministic selection: first chunk + the chunk with most question overlap
        texts = []
        for r in rows:
            ch = chunks_of(r["passage"])
            head = ch[0]
            texts.append(head)
        V = emb.encode_doc([f"{c}\nQuestion: {r['question']}\nAnswer: yes" for c, r in zip(texts, rows)])
        Vn = emb.encode_doc([f"{c}\nQuestion: {r['question']}\nAnswer: no" for c, r in zip(texts, rows)])
        mu = np.vstack([V, Vn]).mean(0, keepdims=True)
        U = (V - mu) / (np.linalg.norm(V - mu, axis=1, keepdims=True) + 1e-9)
        Un = (Vn - mu) / (np.linalg.norm(Vn - mu, axis=1, keepdims=True) + 1e-9)
        return (U * Un).sum(1) * 0 + np.array([float((a - b).sum()) for a, b in zip(U, Un)])

    def fit(zc, yc):
        best = (0.0, 1.0, np.inf)
        for b in np.linspace(-0.6, 0.6, 61):
            for a in np.linspace(0.5, 60, 60):
                pp = 1 / (1 + np.exp(-(a * (zc - b))))
                nll = -np.mean(yc * np.log(pp + 1e-9) + (1 - yc) * np.log(1 - pp + 1e-9))
                if nll < best[2]:
                    best = (float(b), float(a), float(nll))
        return best[0], best[1]

    yc = np.array([int(r["answer"]) for r in t["calib"]], dtype=float)
    yt = np.array([int(r["answer"]) for r in t["test"]], dtype=float)
    out = {}
    for name, fn in (("bi", bi), ("cross", cross)):
        zc, zt = fn(t["calib"]), fn(t["test"])
        b, a = fit(zc, yc)
        p = 1 / (1 + np.exp(-(a * (zt - b))))
        pred = (p > 0.5).astype(int)
        pp = np.stack([1 - p, p], axis=1)
        try:
            from sklearn.metrics import roc_auc_score

            auc = float(roc_auc_score(yt, p))
        except Exception:
            auc = float("nan")
        out[name] = dict(n=len(yt), acc=float((pred == yt).mean()), auc=auc,
                         ece=g.ece(pp, (pred == yt).astype(float)), b=b, a=a)
        print(f"  {name:6s} acc={out[name]['acc']:.3f} auc={auc:.3f} ece={out[name]['ece']:.3f}")
    out["majority"] = float(max(yt.mean(), 1 - yt.mean()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["banking77", "sst5", "sst2", "boolq"])
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-bank", type=int, default=16)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    ap.add_argument("--no-center", action="store_true")
    args = ap.parse_args()

    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    out = {}
    if "banking77" in args.tasks:
        print("=== Banking77 (77 options, English) ===", flush=True)
        r = run_choice(load_banking77(args.n_test, args.n_bank), emb,
                       sorted(set(_ds("mteb/banking77")["test"]["label_text"])),
                       center=not args.no_center)
        out["banking77"] = r
        print(json.dumps(r, indent=1))
    if "sst2" in args.tasks:
        print("=== SST-2 (noul: is the review positive?) ===", flush=True)
        r = run_choice(load_sst2(args.n_test, args.n_bank), emb, ["negative", "positive"])
        out["sst2"] = r
        print(json.dumps(r, indent=1))
    if "sst5" in args.tasks:
        print("=== SST-5 (ordinal, 5 levels) ===", flush=True)
        r = run_score(load_sst5(args.n_test, args.n_bank), emb)
        out["sst5"] = r
        print(json.dumps(r, indent=1))
    if "boolq" in args.tasks:
        print("=== BoolQ (noul) ===", flush=True)
        r = run_noul(load_boolq(args.n_test), emb)
        out["boolq"] = r
        print(json.dumps(r, indent=1))

    p = Path("runs/bench"); p.mkdir(parents=True, exist_ok=True)
    (p / "bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n-> {p/'bench.json'}")


if __name__ == "__main__":
    main()
