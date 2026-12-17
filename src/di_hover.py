"""HoVer claim verification (3-way) via datasets-server."""
from __future__ import annotations
import argparse, httpx
import numpy as np
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

LABELS = ["supports", "not enough information", "refutes"]
DESC = {"supports": "the evidence supports the claim",
        "not enough information": "the evidence does not provide enough information about the claim",
        "refutes": "the evidence refutes the claim"}
TPL = ["{d}", "this claim is {d}", "the evidence is {d}", "{d} the claim"]

def fetch(n):
    rows = []
    for off in range(0, n, 100):
        r = httpx.get("https://datasets-server.huggingface.co/rows",
                      params={"dataset": "Dzeniks/hover-3way", "config": "default",
                              "split": "validation", "offset": off, "length": 100}, timeout=60)
        rows += [x["row"] for x in r.json()["rows"]]
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
    rows = fetch(a.n)
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    states = [f"{r.get('evidence','')} Claim: {r.get('claim','')}" for r in rows]
    gold = np.array([int(r["label"]) for r in rows])
    Q = cent(emb.encode_doc(states))
    T = cent(emb.encode_query([t.format(d=DESC[l]) for t in TPL for l in LABELS]))
    T = cent(T.reshape(len(TPL), len(LABELS), -1).mean(0))
    pred = (Q @ T.T).argmax(1)
    acc = float((pred == gold).mean())
    print(f"HoVer n={len(rows)} acc={acc:.3f} skill={(acc-1/3)/(2/3)*100:.1f}  dist={np.bincount(gold).tolist()}")

if __name__ == "__main__":
    main()
