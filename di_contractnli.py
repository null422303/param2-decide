"""ContractNLI (3-way NLI over contracts) — zero-shot on the test subset."""
import zipfile, json
import numpy as np
from collections import Counter
from sklearn.metrics import f1_score
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

z = zipfile.ZipFile("/tmp/cnli.zip")
rows = [json.loads(l) for l in z.read("contract_nli_v1.jsonl").decode().splitlines() if l.strip()]
print("subsets:", Counter(r["subset"] for r in rows))
rows = [r for r in rows if r["subset"] == "test"] or rows[:123]
print("n test:", len(rows), Counter(r["label"] for r in rows))

LABELS = ["entailment", "neutral", "contradiction"]
TPL = ["{d}", "the hypothesis is {d} by the premise", "this is {d}", "{d} by the contract text"]
emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
states = [f"{r['premise']}\nHypothesis: {r['hypothesis']}" for r in rows]
Q = cent(emb.encode_doc(states))
T = cent(emb.encode_query([t.format(d=l) for t in TPL for l in LABELS]))
T = cent(T.reshape(len(TPL), len(LABELS), -1).mean(0))
pred = (Q @ T.T).argmax(1)
y = np.array([LABELS.index(r["label"]) for r in rows])
acc = float((pred == y).mean())
f1 = f1_score(y, pred, average="macro")
print(f"ContractNLI n={len(rows)} acc={acc:.3f} macro-F1={f1:.3f} skill={(acc-1/3)/(2/3)*100:.1f}")
