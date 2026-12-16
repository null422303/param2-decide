"""The composite vector: embed(question + option) tested on a bigger sample."""
from __future__ import annotations
import numpy as np
from pathlib import Path
import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/qo"); OUT.mkdir(exist_ok=True)
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)

def sliced(texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got = []
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
        print(f"  {name} {min(i+256,len(texts))}/{len(texts)}", flush=True)
    V = np.vstack(got); np.save(f, V); return V

def run(task, n):
    items = di_all.load_task(task, n)
    S = sliced([it["state"] for it in items], f"S_{task}_{n}")
    O = sliced([t for it in items for t in it["opts"].values()], f"O_{task}_{n}")
    QO = sliced([it["state"] + " " + t for it in items for t in it["opts"].values()], f"QO_{task}_{n}")
    S, O, QO = cent(S), cent(O), cent(QO)
    k = 0; b = c = 0; ch = 1 / len(items[0]["opts"])
    for i, it in enumerate(items):
        m = len(it["opts"]); o = O[k:k+m]; qo = QO[k:k+m]; k += m
        g = list(it["opts"]).index(it["gold"])
        base = o @ S[i]
        b += int(base.argmax() == g); c += int((z(base) + z(qo @ S[i])).argmax() == g)
    sk = lambda x: (x / n - ch) / (1 - ch) * 100
    print(f"{task:14s} n={n} base {b/n:.3f} ({sk(b):.1f})  combo {c/n:.3f} ({sk(c):.1f})", flush=True)

if __name__ == "__main__":
    run("arc_easy", 300)
