"""Head-to-head: this engine vs Sarvam Prism, identical items, identical options.

Both systems get the same 600 held-out MASSIVE utterances per language and the
same 60 option descriptions. Nothing is tuned on test.

Two of our conditions are reported, because they answer different questions:

  zero-shot   option names only. The fair fight: Prism also gets only names.
  bank        + 16 labelled examples per option. Our real deployment, but it
              uses data Prism was not given - labelled as such, never merged.

Prism's published claims that this can check directly:
  71.8 average / 82.5 Indian languages   -> accuracy on MASSIVE hi/bn
  order invariance                        -> reversed-option probe
  error at >=90% confidence               -> same metric on both

    SARVAM_API_KEY=... PARAM_API_KEY=... python3 eval3.py --n 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import geometry as g
import improve
import prism
from embedder import EmbedderConfig, HttpEmbedder, VectorCache


def standardise(z: np.ndarray) -> np.ndarray:
    """Per-item logit standardisation before softmax.

    Cosine logits over 60 options differ by ~0.01, so temperature alone cannot
    reach a calibrated confidence: at the smallest sensible T the model is still
    under-confident (0.47 claimed for 0.85 actual). Standardising removes the
    scale so T controls sharpness and nothing else.
    """
    mu = z.mean(axis=1, keepdims=True)
    sd = z.std(axis=1, keepdims=True) + 1e-9
    return (z - mu) / sd


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    ok = (pred == y).astype(float)
    conf = probs.max(1)
    hi = conf >= 0.90
    return {
        "acc": float(ok.mean()),
        "ece": g.ece(probs, ok),
        "mean_conf": float(conf.mean()),
        "cov90": float(hi.mean()),
        "err90": float(1 - ok[hi].mean()) if hi.any() else None,
        "n": int(len(y)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/massive")
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-bank", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    ap.add_argument("--out", default="runs/eval3")
    args = ap.parse_args()

    d = Path(args.data)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    lidx = {l: i for i, l in enumerate(labels)}
    names = {l: l.replace("_", " ") for l in labels}
    instr = "Which of these best describes what the user wants?"

    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    A = emb.encode_query([names[l] for l in labels])

    results: dict[str, dict] = {}
    all_rows: list[dict] = []
    for lang in args.langs:
        train = improve.read(d / f"{lang}.train.jsonl")
        test = improve.read(d / f"{lang}.test.jsonl")[: args.n]
        bank, calib = improve.split(train, labels, args.n_bank, 8)
        Xb = emb.encode_doc([r["text"] for r in bank])
        Xc = emb.encode_doc([r["text"] for r in calib])
        Xt = emb.encode_doc([r["text"] for r in test])
        yb = np.array([lidx[r["label"]] for r in bank])
        yc = np.array([lidx[r["label"]] for r in calib])
        yt = np.array([lidx[r["label"]] for r in test])

        cents = np.stack([g.centroid(Xb[yb == i]) if (yb == i).any() else A[i]
                          for i in range(len(labels))])
        # temperature on calibration only
        zc = standardise(Xc @ cents.T)
        zt = standardise(Xt @ cents.T)
        temp = g.fit_temperature(list(zc), list(yc))
        ours_bank = np.stack([g.softmax(z, temp) for z in zt])
        zc0 = standardise(Xc @ A.T)
        zt0 = standardise(Xt @ A.T)
        temp0 = g.fit_temperature(list(zc0), list(yc))
        ours_zero = np.stack([g.softmax(z, temp0) for z in zt0])

        print(f"[{lang}] querying Prism on {len(test)} items ...", flush=True)
        items = [(r["text"], names) for r in test]
        raw = prism.batch_choice(items, instr, workers=args.workers)
        errs = sum(1 for r in raw if not r or "error" in r)
        probs_p = np.zeros((len(test), len(labels)))
        for i, r in enumerate(raw):
            if not r or "error" in r:
                probs_p[i] = 1.0 / len(labels)  # neutral, and counted as a failure
                continue
            for k, v in r["probabilities"].items():
                probs_p[i, lidx[k]] = float(v)

        m_our_bank = metrics(ours_bank, yt)
        m_our_zero = metrics(ours_zero, yt)
        m_prism = metrics(probs_p, yt)

        # paired McNemar (bank vs prism)
        a_ok = ours_bank.argmax(1) == yt
        b_ok = probs_p.argmax(1) == yt
        b01 = int((a_ok & ~b_ok).sum())
        b10 = int((~a_ok & b_ok).sum())
        from scipy.stats import binomtest

        p = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if (b01 + b10) else 1.0

        results[lang] = {
            "prism_failures": errs,
            "ours_zero": m_our_zero,
            "ours_bank": m_our_bank,
            "prism": m_prism,
            "mcnemar": {"ours_only": b01, "prism_only": b10, "p": float(p)},
        }
        print(f"  zero-shot {m_our_zero['acc']:.3f} | bank {m_our_bank['acc']:.3f} | "
              f"prism {m_prism['acc']:.3f}  (prism fails {errs})")
        print(f"  ECE: ours {m_our_bank['ece']:.3f} prism {m_prism['ece']:.3f} | "
              f"@90%: ours {m_our_bank['err90']} prism {m_prism['err90']}")
        for i in range(len(test)):
            all_rows.append({"lang": lang, "gold": int(yt[i]),
                             "ours": int(ours_bank[i].argmax()),
                             "prism": int(probs_p[i].argmax()),
                             "ours_conf": float(ours_bank[i].max()),
                             "prism_conf": float(probs_p[i].max())})

    print("\n=== summary (identical items) ===")
    print(f"{'lang':5s} {'ours_zero':>10s} {'ours_bank':>10s} {'prism':>8s} "
          f"{'ECE ours':>9s} {'ECE prism':>10s} {'err@90 ours':>12s} {'err@90 prism':>13s}")
    for lang in args.langs:
        r = results[lang]
        print(f"{lang:5s} {r['ours_zero']['acc']:10.3f} {r['ours_bank']['acc']:10.3f} "
              f"{r['prism']['acc']:8.3f} {r['ours_bank']['ece']:9.3f} {r['prism']['ece']:10.3f} "
              f"{str(round(r['ours_bank']['err90'] or 0, 3)):>12s} "
              f"{str(round(r['prism']['err90'] or 0, 3)):>13s}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eval3.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(all_rows), encoding="utf-8")
    print(f"\nprism usage: {prism.stats()}")
    print(f"-> {out/'eval3.json'}")


if __name__ == "__main__":
    main()
