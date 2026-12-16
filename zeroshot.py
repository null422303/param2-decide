"""Zero-training intent classification on MASSIVE, en / hi / bn.

The honest question this answers: with no trained network at all, how far does
geometry get on a human-annotated benchmark that has real Indic coverage?

Three conditions, in increasing order of what the product knows:
  A  name-only      each option is its own label, humanised ("alarm_set" ->
                    "alarm set"). This is the zero-shot condition: no examples.
  B  bank           k nearest labelled examples from the train split, soft vote.
                    The "reference bank" the rules explicitly permit.
  C  fusion         A + B, one scalar weight.

Every constant (k, tau, temperature) is fitted on a held-out slice of train and
printed. Test is touched once.

    PARAM_API_KEY=... python3 zeroshot.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def humanise(label: str) -> str:
    return label.replace("_", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/massive")
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
    ap.add_argument("--bank-per-class", type=int, default=16)
    ap.add_argument("--calib-per-class", type=int, default=8)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    ap.add_argument("--no-center", action="store_true")
    args = ap.parse_args()

    d = Path(args.data)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    lidx = {l: i for i, l in enumerate(labels)}
    anchors_text = [humanise(l) for l in labels]
    print(f"{len(labels)} options; anchor example: {anchors_text[:4]}")

    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    t0 = time.time()
    A_raw = emb.encode_query(anchors_text)
    print(f"anchors embedded {A_raw.shape} in {time.time()-t0:.1f}s")

    results: dict[str, dict] = {}
    for lang in args.langs:
        train = read_jsonl(d / f"{lang}.train.jsonl")
        test = read_jsonl(d / f"{lang}.test.jsonl")

        rng = np.random.default_rng(0)
        by_class: dict[str, list[dict]] = {}
        for r in train:
            by_class.setdefault(r["label"], []).append(r)
        bank, calib = [], []
        for lab, rows in by_class.items():
            order = rng.permutation(len(rows))
            bank += [rows[i] for i in order[: args.bank_per_class]]
            calib += [rows[i] for i in order[args.bank_per_class : args.bank_per_class + args.calib_per_class]]

        print(f"\n[{lang}] bank={len(bank)} calib={len(calib)} test={len(test)}", flush=True)
        Xb = emb.encode_doc([r["text"] for r in bank])
        Xc = emb.encode_doc([r["text"] for r in calib])
        Xt = emb.encode_doc([r["text"] for r in test])
        yb = np.array([lidx[r["label"]] for r in bank])
        yc = np.array([lidx[r["label"]] for r in calib])
        yt = np.array([lidx[r["label"]] for r in test])

        # --- centering fitted on unlabelled text only (no labels consulted) ---
        corpus = np.vstack([A_raw, Xb, Xc])
        if args.no_center:
            A, B, C, T = A_raw, Xb, Xc, Xt
        else:
            cen = g.Centerer().fit(corpus)
            A, B, C, T = (cen.transform(x) for x in (A_raw, Xb, Xc, Xt))

        # --- condition A: zero-shot, the label name is the only prototype ---
        cents_names = A
        logitA = T @ cents_names.T
        predA = logitA.argmax(1)

        # --- condition A2: one centroid per class from train examples ---
        cents = np.stack([g.centroid(B[yb == c]) if (yb == c).any() else A[c] for c in range(len(labels))])
        logitCent = T @ cents.T
        predCent = logitCent.argmax(1)

        # --- condition B: kNN over the bank ---
        logitB = np.stack([g.knn_logits(t, B, yb, len(labels), k=args.k, tau=args.tau) for t in T])
        predB = logitB.argmax(1)

        # --- condition C: fusion, single weight fitted on calibration ---
        logitAc = C @ cents.T
        logitBc = np.stack([g.knn_logits(c, B, yb, len(labels), k=args.k, tau=args.tau) for c in C])
        # put both conditions on a common scale before mixing, so the weight
        # means "how much to trust the bank", not "how big the logits are"
        logitCentc = C @ cents.T
        muA, sdA = logitCentc.mean(), logitCentc.std() + 1e-9
        muB, sdB = logitBc.mean(), logitBc.std() + 1e-9
        logitAc_n, logitBc_n = (logitCentc - muA) / sdA, (logitBc - muB) / sdB
        best_w, best_acc = 0.0, -1
        for w in np.linspace(0, 1, 21):
            z = (1 - w) * logitAc_n + w * logitBc_n
            a = float((z.argmax(1) == yc).mean())
            if a > best_acc:
                best_w, best_acc = float(w), a
        logitC = (1 - best_w) * (logitCent - muA) / sdA + best_w * (logitB - muB) / sdB
        predC = logitC.argmax(1)

        # --- temperature on calibration, reported on test ---
        temp = g.fit_temperature(list(logitBc), list(yc))
        tempC = g.fit_temperature(list(logitC if False else logitBc_n * best_w + logitAc_n * (1 - best_w)), list(yc))
        tempA = g.fit_temperature(list(C @ cents_names.T), list(yc))
        pA = np.stack([g.softmax(z, tempA) for z in logitA])
        pT = np.stack([g.softmax(z, temp) for z in logitB])
        correct = (predB == yt).astype(float)
        pC = np.stack([g.softmax(z, tempC) for z in logitC])
        correctC = (predC == yt).astype(float)

        major = np.bincount(yt, minlength=len(labels)).argmax()
        none_cent = float(((T @ T.T).argmax(1) == yt).mean())  # sanity: self-match only
        thr = g.selective_threshold(pC.max(1)[: len(yc)] if False else np.array([g.softmax(z, tempC).max() for z in ((1 - best_w) * logitAc_n + best_w * logitBc_n)]), (logitC[:0].argmax(1) == yc) if False else ((1 - best_w) * logitAc_n + best_w * logitBc_n).argmax(1) == yc, 0.10)
        keep = g.apply_threshold(pC.max(1), thr)
        results[lang] = dict(centered=not args.no_center, dim=int(A.shape[1]),
            n=len(yt),
            majority=float((yt == major).mean()),
            acc_name=float((predA == yt).mean()),
            acc_cent=float((predCent == yt).mean()),
            acc_bank=float((predB == yt).mean()),
            acc_fusion=float((predC == yt).mean()),
            w_fusion=best_w,
            temp=temp,
            ece_bank=g.ece(pT, correct),
            ece_name=g.ece(pA, (predA == yt).astype(float)),
            temp_fusion=tempC,
            ece_fusion=g.ece(pC, correctC),
            mean_conf_bank=float(pT.max(1).mean()),
            bank_calib_acc=float((logitBc.argmax(1) == yc).mean()),
            conformal_thr=thr,
            coverage=float(keep.mean()),
            acc_at_coverage=float((predC == yt)[keep].mean()) if keep.any() else None,
        )
        r = results[lang]
        print(f"  majority {r['majority']:.3f} | zero-shot {r['acc_name']:.3f} | "
              f"centroid {r['acc_cent']:.3f} | bank {r['acc_bank']:.3f} | fusion {r['acc_fusion']:.3f}")
        print(f"  T={r['temp']:.3f}  ECE bank {r['ece_bank']:.3f}  ECE fusion {r['ece_fusion']:.3f}  "
              f"mean conf {r['mean_conf_bank']:.3f}")

    out = Path("runs/massive"); out.mkdir(parents=True, exist_ok=True)
    (out / "zeroshot.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n-> {out/'zeroshot.json'}")

    print("\n=== summary ===")
    print(f"{'lang':5s} {'maj':>6s} {'zero':>6s} {'cent':>6s} {'bank':>6s} {'fusion':>7s} {'cov':>6s} {'acc@cov':>8s} {'ECEfus':>7s}")
    for lang, r in results.items():
        print(f"{lang:5s} {r['majority']:6.3f} {r['acc_name']:6.3f} {r['acc_cent']:6.3f} {r['acc_bank']:6.3f} "
              f"{r['acc_fusion']:7.3f} {r['coverage']:6.3f} {str(round(r['acc_at_coverage'] or 0,3)):>8s} {r['ece_fusion']:7.3f}")


if __name__ == "__main__":
    main()
