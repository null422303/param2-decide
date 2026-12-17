"""Extend the BANKING77 bank to 128/class (train has ~130/class)."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/b77"); OUT.mkdir(exist_ok=True)
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
from datasets import load_dataset
ds = load_dataset("PolyAI/banking77"); tr = ds["train"]
rng = np.random.default_rng(0); by = {}
for i, l in enumerate(tr["label"]): by.setdefault(int(l), []).append(i)
picked = []
for c, idx in by.items(): picked += [idx[j] for j in rng.permutation(len(idx))[:128]]
texts = [tr["text"][i] for i in picked]
print(f"need {len(texts)} embeddings (128/class)", flush=True)
for i in range(0, len(texts), 512):
    f = OUT / f"B128.{i}.npy"
    if f.exists(): continue
    v = emb.encode_doc(texts[i:i + 512]); np.save(f, v)
    print(f"  {min(i+512, len(texts))}/{len(texts)}", flush=True)
    if i > 0 and i % 1536 == 0: break   # leave before the timeout
np.save(OUT / "yb128.npy", np.array([int(tr["label"][i]) for i in picked]))
print("done slice pass", flush=True)
