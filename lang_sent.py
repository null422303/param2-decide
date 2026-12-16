"""Zero-shot sentiment on Assamese / Oriya (mteb/IndicSentiment)."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/lang_sent"); OUT.mkdir(exist_ok=True)
TEMPLATES = ["{d} sentiment", "the review is {d}", "a {d} review", "this review is {d}"]

def emb_sliced(emb, texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got = []
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
    V = np.vstack(got); np.save(f, V); return V

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["as"])
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    from datasets import load_dataset
    for lang in args.langs:
        ds = load_dataset("mteb/IndicSentiment", lang)
        sp = ds["test"] if "test" in ds else ds[list(ds)[0]]
        labels = sorted({str(x) for x in sp["LABEL"]})
        idx = np.random.default_rng(0).permutation(len(sp))[: args.n]
        texts = [sp[int(i)]["INDIC REVIEW"] for i in idx]
        Q = emb_sliced(emb, texts, f"Q_{lang}")
        yq = np.array([labels.index(str(sp[int(i)]["LABEL"])) for i in idx])
        K = len(labels)
        A = emb_sliced(emb, [t.format(d=lab.lower()) for t in TEMPLATES for lab in labels], f"A_{lang}")
        A = A.reshape(len(TEMPLATES), K, -1).mean(0)
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        acc = float(((Q @ A.T).argmax(1) == yq).mean())
        print(f"{lang}: labels={labels} acc={acc*100:.1f}% skill={(acc-1/K)/(1-1/K)*100:.1f}", flush=True)

if __name__ == "__main__":
    main()
