"""Punjabi / Oriya news classification (IndicNLPNewsClassification).

Labels are integer ids; the class names come from the AI4Bharat README table:
  pa: business, entertainment, sports, politics
  ori: business, crime, entertainment, sports
Order is assumed to equal the id order; a test that scores near chance would
disprove that, so the numbers are self-checking.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/lang_news2"); OUT.mkdir(exist_ok=True)
CLASSES = {
    "pa": ["business", "entertainment", "sports", "politics"],
    "ori": ["business", "crime", "entertainment", "sports"],
    "gu": ["business", "entertainment", "sports"],
    "mr": ["entertainment", "lifestyle", "sports"],
}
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["pa", "or"])
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    from datasets import load_dataset
    for lang in args.langs:
        ds = load_dataset("mteb/IndicNLPNewsClassification", lang)
        te = ds["test"]
        names = CLASSES[lang]; K = len(names)
        idx = np.random.default_rng(0).permutation(len(te))[:args.n]
        texts = [te[int(i)]["text"] for i in idx]
        Q = emb_sliced(emb, texts, f"Q_{lang}")
        yq = np.array([int(te[int(i)]["label"]) for i in idx])
        A = emb_sliced(emb, [t.format(d=n) for t in TEMPLATES for n in names], f"A_{lang}")
        A = A.reshape(len(TEMPLATES), K, -1).mean(0)
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        acc = float(((Q @ A.T).argmax(1) == yq).mean())
        print(f"{lang}: K={K} n={args.n} acc={acc*100:.1f}% skill={(acc-1/K)/(1-1/K)*100:.1f}", flush=True)

if __name__ == "__main__":
    main()
