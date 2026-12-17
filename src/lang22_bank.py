"""Does the example bank generalise across Indic languages? 8 examples/class."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
from datasets import load_dataset

OUT = Path("runs/lang22"); OUT.mkdir(exist_ok=True)
LABELS = json.loads(Path("data/massive/labels.json").read_text(encoding="utf-8"))
NAMES = [l.replace("_", " ") for l in LABELS]
LIDX = {l: i for i, l in enumerate(LABELS)}
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))

def emb_sliced(texts, name):
    f = OUT / f"{name}.npy"
    if f.exists(): return np.load(f)
    got=[]
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists(): got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i+256]); np.save(f2, v); got.append(v)
    V=np.vstack(got); np.save(f, V); return V

for lang in ("kn", "ta"):
    ds = load_dataset("mteb/amazon_massive_intent", lang)
    tr = ds["train"]
    rng = np.random.default_rng(0)
    by = {}
    for i, lab in enumerate(tr["label_text"]): by.setdefault(lab, []).append(i)
    picked=[]
    for lab, idx in by.items():
        picked += [idx[j] for j in rng.permutation(len(idx))[:8]]
    B = emb_sliced([tr["text"][i] for i in picked], f"B_{lang}")
    yb = np.array([LIDX[tr["label_text"][i]] for i in picked])
    Q = np.load(OUT / f"Q_{lang}.npy")
    from datasets import load_dataset as ld
    sp = ds["test"]
    rng_t = np.random.default_rng(0)   # same order as lang22.py used for Q
    idx = rng_t.permutation(len(sp))[:300]
    yq = np.array([LIDX[sp[int(i)]["label_text"]] for i in idx])
    cent=lambda X: X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
    cm=np.stack([np.mean(B[yb==c],0) for c in range(60)]); cm=cent(cm)
    acc=float(((cent(Q)@cm.T).argmax(1)==yq).mean())
    print(f"{lang} bank8: {acc*100:.1f}%  skill {(acc-1/60)/(1-1/60)*100:.1f}", flush=True)
