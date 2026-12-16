"""Amazon ESCI (query-product relevance, 4 classes) via datasets-server rows API."""
from __future__ import annotations
import argparse
import httpx
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]
DESC = {"Exact": "the product exactly matches what the shopper asked for",
        "Substitute": "a similar alternative to what the shopper asked for",
        "Complement": "something that goes with what the shopper asked for",
        "Irrelevant": "irrelevant to what the shopper asked for"}
TPL = ["{d}", "this product is {d}", "the product is {d} for the query", "relevance: {d}"]

def fetch(n):
    rows = []
    for off in range(0, n, 100):
        r = httpx.get("https://datasets-server.huggingface.co/rows",
                      params={"dataset": "tasksource/esci", "config": "default",
                              "split": "test", "offset": off, "length": 100}, timeout=60)
        rows += [x["row"] for x in r.json()["rows"]]
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
    rows = fetch(a.n)
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    states = [f"{r['query']}. Product: {r.get('product_title') or ''}" for r in rows]
    gold = [r["esci_label"] for r in rows]
    Q = cent(emb.encode_doc(states))
    T = cent(emb.encode_query([t.format(d=DESC[l]) for t in TPL for l in LABELS]))
    T = cent(T.reshape(len(TPL), len(LABELS), -1).mean(0))
    pred = (Q @ T.T).argmax(1)
    y = np.array([LABELS.index(g) if g in LABELS else -1 for g in gold])
    m = y >= 0
    acc = float((pred[m] == y[m]).mean())
    print(f"ESCI n={int(m.sum())} acc={acc:.3f} skill={(acc-0.25)/(0.75)*100:.1f}")
    print("label dist:", {l: int((y == i).sum()) for i, l in enumerate(LABELS)})

if __name__ == "__main__":
    main()
