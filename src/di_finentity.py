"""FinEntity (financial entity sentiment, 3 classes) — zero-shot."""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

LABELS = ["Positive", "Negative", "Neutral"]
DESC = {"Positive": "positive news about this company or entity",
        "Negative": "negative news about this company or entity",
        "Neutral": "neutral news about this company or entity"}
TPL = ["{d}", "this text is {d}", "the sentiment is {d}", "an article that is {d}"]

d = json.loads(Path("/tmp/finentity.json").read_text())
rows = []
for r in d:
    for a in r.get("annotations", []):
        rows.append({"state": f"{r['content']} Entity: {a['value']}", "gold": a["label"]})
print("entity mentions:", len(rows), "dist:", {l: sum(1 for x in rows if x["gold"] == l) for l in LABELS})
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
Q = cent(emb.encode_doc([r["state"] for r in rows]))
T = cent(emb.encode_query([t.format(d=DESC[l]) for t in TPL for l in LABELS]))
T = cent(T.reshape(len(TPL), len(LABELS), -1).mean(0))
pred = (Q @ T.T).argmax(1)
y = np.array([LABELS.index(r["gold"]) if r["gold"] in LABELS else -1 for r in rows])
m = y >= 0
acc = float((pred[m] == y[m]).mean())
f1 = f1_score(y[m], pred[m], average="macro")
print(f"FinEntity n={int(m.sum())} acc={acc:.3f} macro-F1={f1:.3f} chance=0.333 skill={(acc-1/3)/(2/3)*100:.1f}")
