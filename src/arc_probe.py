"""Linear probe on frozen embeddings, with enough train data.

Earlier attempt used 150 ARC train questions -> 600 rows for 1024 dims -> overfit
(skill 2.7). ARC train has 2251 questions (9004 rows). This scales it up.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
import di_all, mcq_fewshot

OUT = Path("runs/arcprobe"); OUT.mkdir(exist_ok=True)

def emb_cached(emb, texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got = []
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
        print(f"{name} {min(i+256,len(texts))}/{len(texts)}", flush=True)
    V = np.vstack(got); np.save(f, V); return V

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=600)
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    train = mcq_fewshot.load_split("arc_easy", args.n_train, "train")
    S = emb_cached(emb, [it["state"] for it in train], f"S{args.n_train}")
    O = emb_cached(emb, [t for it in train for t in it["opts"].values()], f"O{args.n_train}")
    print("embedded", S.shape, O.shape)

if __name__ == "__main__":
    main()
