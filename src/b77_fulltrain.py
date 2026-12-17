"""Use the whole BANKING77 train split (10,003 rows) instead of 128/class."""
import numpy as np
from pathlib import Path
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/b77"); OUT.mkdir(exist_ok=True)
from datasets import load_dataset
ds = load_dataset("PolyAI/banking77"); tr = ds["train"]
X = list(tr["text"]); y = np.array([int(v) for v in tr["label"]])
rng = np.random.default_rng(0); by = {}
for i, l in enumerate(y): by.setdefault(l, []).append(i)
picked = []
for c, idx in by.items(): picked += [idx[j] for j in rng.permutation(len(idx))[:128]]
have = set(picked)
rest = [i for i in range(len(X)) if i not in have]
print("already covered:", len(have), "remaining:", len(rest))
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
got = []
for i in range(0, len(rest), 256):
    f = OUT / f"Brest.{i}.npy"
    if f.exists(): got.append(np.load(f)); continue
    v = emb.encode_doc([X[j] for j in rest[i:i+256]]); np.save(f, v); got.append(v)
    print(f"  {min(i+256,len(rest))}/{len(rest)}", flush=True)
R = np.vstack(got); np.save(OUT / "Brest.npy", R)
np.save(OUT / "yrest.npy", y[rest])
print("rest embedded", R.shape)
