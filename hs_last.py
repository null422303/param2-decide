"""HellaSwag: similarity to the last sentence of the context, on n=300."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/hs"); OUT.mkdir(exist_ok=True)
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def sliced(texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got = []
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
    V = np.vstack(got); np.save(f, V); return V

items = di_all.load_task("hellaswag", 300)
last = [re.split(r"(?<=[.!?])\s+", it["state"].strip())[-1] for it in items]
S = cent(sliced([it["state"] for it in items], "S"))
L = cent(sliced(last, "L"))
O = cent(sliced([t for it in items for t in it["opts"].values()], "O"))
k = 0; okb = []; okl = []
for i, it in enumerate(items):
    m = len(it["opts"]); o = O[k:k+m]; k += m; g = list(it["opts"]).index(it["gold"])
    okb.append((o @ S[i]).argmax() == g); okl.append((o @ L[i]).argmax() == g)
okb = np.array(okb); okl = np.array(okl)
b01 = int((~okb & okl).sum()); b10 = int((okb & ~okl).sum())
print(f"n=300 base {okb.mean():.3f} last-sent {okl.mean():.3f} | wins {b01} loses {b10} McNemar p={binomtest(min(b01,b10),b01+b10).pvalue:.3f}")
