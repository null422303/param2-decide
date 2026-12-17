"""Dimension and centering sweep on MASSIVE, all languages.

probe.py claimed 2048->256 costs nothing; that was 6 coarse concepts. At 60
fine-grained intents the picture differs, so this is measured per language, with
and without centering, from a single 2048-d embedding pass per language.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
import improve

ap = argparse.ArgumentParser()
ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
ap.add_argument("--dims", nargs="+", type=int, default=[2048, 1024, 512, 256, 128])
args = ap.parse_args()

d = Path("data/massive")
labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
lidx = {l: i for i, l in enumerate(labels)}
cfg = EmbedderConfig.from_toml("configs/bharatgen.toml"); cfg.dimensions = 2048; cfg.dim = 2048
emb = HttpEmbedder(cfg, VectorCache("cache/vectors.sqlite"))
A0 = emb.encode_query([l.replace("_", " ") for l in labels])

out = {}
print(f"{'lang':4s} {'dim':>5s} {'raw':>6s} {'centered':>9s} {'names':>6s}")
for lang in args.langs:
    train = improve.read(d / f"{lang}.train.jsonl"); test = improve.read(d / f"{lang}.test.jsonl")
    bank, _ = improve.split(train, labels, 16, 8)
    Xb0 = emb.encode_doc([r["text"] for r in bank]); Xt0 = emb.encode_doc([r["text"] for r in test])
    yb = np.array([lidx[r["label"]] for r in bank]); yt = np.array([lidx[r["label"]] for r in test])
    res = {}
    for dim in args.dims:
        tr = lambda M: M[:, :dim] / np.linalg.norm(M[:, :dim], axis=1, keepdims=True)
        a, b, t = tr(A0), tr(Xb0), tr(Xt0)
        cents = np.stack([g.centroid(b[yb == i]) if (yb == i).any() else a[i] for i in range(len(labels))])
        raw = float(((t @ cents.T).argmax(1) == yt).mean())
        cen = g.Centerer().fit(np.vstack([a, b]))
        az, bz, tz = cen.transform(a), cen.transform(b), cen.transform(t)
        cz = np.stack([g.centroid(bz[yb == i]) if (yb == i).any() else az[i] for i in range(len(labels))])
        cacc = float(((tz @ cz.T).argmax(1) == yt).mean())
        nm = float(((tz @ az.T).argmax(1) == yt).mean())
        res[str(dim)] = dict(raw=raw, centered=cacc, names=nm)
        print(f"{lang:4s} {dim:5d} {raw:6.3f} {cacc:9.3f} {nm:6.3f}")
    out[lang] = res
    best = max(res, key=lambda k: max(res[k]["raw"], res[k]["centered"]))
    print(f"     -> best {best} ({max(res[best]['raw'], res[best]['centered']):.3f})\n")
Path("runs/improve").mkdir(parents=True, exist_ok=True)
Path("runs/improve/dimcurve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
