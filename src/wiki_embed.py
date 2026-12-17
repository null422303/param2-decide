from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/wikicorpus")
chunks = json.loads((OUT / "chunks.json").read_text())["texts"]
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
for i in range(0, len(chunks), 256):
    f = OUT / f"emb_{i}.npy"
    if f.exists(): continue
    v = emb.encode_doc(chunks[i:i+256]); np.save(f, v)
    print(f"{min(i+256,len(chunks))}/{len(chunks)}", flush=True)
print("done", len(list(OUT.glob("emb_*.npy"))), "slices")
