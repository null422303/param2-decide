"""Zero-shot news-headline classification, covering mr, gu, ta, te, ml (inltkh).

Fills the languages MASSIVE does not cover: Marathi (mr) and Gujarati (gu).
Class names come from the dataset's ClassLabel, embedded with the same template
ensemble used elsewhere.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/lang_news"); OUT.mkdir(exist_ok=True)
TEMPLATES = ["{d}", "the headline is about {d}", "news about {d}", "this article is about {d}"]

def emb_sliced(emb, texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got=[]
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
    V=np.vstack(got); np.save(f, V); return V

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["mr", "gu"])
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    from datasets import load_dataset
    print(f"{'lang':5s} {'classes':>7s} {'n':>4s} {'zero-shot':>10s} {'skill':>7s}")
    for lang in args.langs:
        ds = load_dataset("ai4bharat/indic_glue", f"inltkh.{lang}")
        tr, te = ds["train"], ds["test"]
        feat = tr.features["label"]
        names = [str(x) for x in feat.names]
        # keep only labels that occur
        present = sorted({int(x) for x in tr["label"]})
        labels = [names[i] for i in present]
        K = len(labels)
        idx = np.random.default_rng(0).permutation(len(te))[:args.n]
        texts = [te[int(i)]["text"] for i in idx]
        Q = emb_sliced(emb, texts, f"Q_{lang}")
        yq = np.array([present.index(int(te[int(i)]["label"])) for i in idx])
        # template anchors over the present labels
        A = emb_sliced(emb, [t.format(d=n) for t in TEMPLATES for n in labels], f"A_{lang}")
        A = A.reshape(len(TEMPLATES), K, -1).mean(0)
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        acc = float(((Q @ A.T).argmax(1) == yq).mean())
        skill = (acc - 1 / K) / (1 - 1 / K) * 100
        print(f"{lang:5s} {K:7d} {args.n:4d} {acc*100:9.1f}% {skill:7.1f}", flush=True)

if __name__ == "__main__":
    main()
