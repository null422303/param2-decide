"""Per-(question x language) conformal thresholds for the geometry engine.

`engine.load_tau` reads a tau.json but nothing wrote one, so `routing_enabled`
was always false. This computes tau from a labelled calibration split by
risk-coverage (1705.08500): the lowest confidence whose accepted set stays
within the error budget alpha.

    python3 calibrate_geometry.py --langs en hi bn --alpha 0.1 --out runs/massive/tau.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

import geometry as g
import improve
from bank import Bank, Question
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
from engine import GeometryDecider


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--n-bank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="runs/massive/tau.json")
    ap.add_argument("--config", default="configs/bharatgen.toml")
    args = ap.parse_args()

    d = Path("data/massive")
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))

    tau_out: dict[str, float] = {}
    for lang in args.langs:
        train = improve.read(d / f"{lang}.train.jsonl")
        test = improve.read(d / f"{lang}.test.jsonl")[: args.n_test]
        bank, _ = improve.split(train, labels, args.n_bank, 8)
        crit = {l: [r["text"] for r in bank if r["label"] == l] for l in labels}
        q = Question(id="intent", type="choice", instructions="Which intent?", criteria=crit)
        dec = GeometryDecider(Bank(questions={"intent": q}), emb)
        confs, ok = [], []
        for r in test:
            a = dec.decide(r["text"], {"intent": q})["answers"]["intent"]
            confs.append(a["confidence"])
            ok.append(a["choice"] == r["label"])
        t = g.selective_threshold(np.array(confs), np.array(ok, dtype=float), args.alpha)
        keep = (np.array(confs) >= t) if t is not None else np.zeros(len(confs), bool)
        tau_out[f"intent|{lang}"] = float(t) if t is not None else 0.0
        print(f"{lang}: acc {np.mean(ok)*100:.1f}%  tau {tau_out[f'intent|{lang}']:.3f}  "
              f"coverage {keep.mean()*100:.1f}%  acc@kept {np.mean(np.array(ok)[keep])*100 if keep.any() else 0:.1f}%",
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(tau_out, indent=1), encoding="utf-8")
    print(f"-> {args.out}")

if __name__ == "__main__":
    main()
