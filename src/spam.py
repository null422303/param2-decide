"""Can it do spam filtering? SMS Spam Collection (ucirvine/sms_spam).

Binary `choice`: spam vs ham. Measured in three conditions:
  zero-shot (templates only)  - the Jev-style contract, no examples
  bank 16/class               - a caller-supplied reference bank
  bank 64/class
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

LABELS = ["ham", "spam"]
TPL = ["this message is {d}", "{d}", "a {d} text message", "the message is {d}", "classify as {d}"]

def main():
    from datasets import load_dataset
    ds = load_dataset("ucirvine/sms_spam")["train"]
    X = list(ds["sms"]); y = np.array([int(v) for v in ds["label"]])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    test_idx = perm[:500]; pool = perm[500:]
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    cent = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)

    T = emb.encode_query([t.format(d=l) for t in TPL for l in LABELS])
    T = T.reshape(len(TPL), 2, -1).mean(0); T = cent(T)
    Q = cent(emb.encode_doc([X[i] for i in test_idx]))
    yt = y[test_idx]
    pred = (Q @ T.T).argmax(1)
    print(f"zero-shot : acc {accuracy_score(yt,pred):.3f}  spam-F1 {f1_score(yt,pred,pos_label=1):.3f}")

    for per in (16, 64):
        bank_idx = []
        for c in (0, 1):
            idx = [i for i in pool if y[i] == c]
            bank_idx += list(rng.choice(idx, size=per, replace=False))
        B = cent(emb.encode_doc([X[i] for i in bank_idx]))
        yb = y[bank_idx]
        # max-exemplar per class
        S = Q @ B.T
        s_ham = S[:, yb == 0].max(1); s_spam = S[:, yb == 1].max(1)
        pred = (s_spam > s_ham).astype(int)
        print(f"bank {per:2d}/class: acc {accuracy_score(yt,pred):.3f}  spam-F1 {f1_score(yt,pred,pos_label=1):.3f}")

if __name__ == "__main__":
    main()
