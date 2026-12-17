"""Long documents: does a cheap lexical prefilter cut the embedding cost?

A 20k-token document is ~600 sentences; we embed every one and take MaxSim.
Alternative (hybrid sparse->dense, BM25 from Robertson & Zaragoza): score the
sentences with a lexical retrieval pass against the candidate statements, keep
the top-k, embed only those. If the decisive clause survives the filter, the
answer is the same and the number of embedding calls falls ~20x.

    python3 prefilter.py --n-docs 3 --doc-tokens 6000 --k 30
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
import numpy as np

from docs import fetch, build_body, plant, units, AMOUNTS, HECTARES, CLAUSES, ARTICLES
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

def bm25_scores(sents, query, k1=1.5, b=0.75):
    toks = [s.lower().split() for s in sents]
    N = len(toks); avg = sum(len(t) for t in toks) / max(N, 1)
    df = {}
    for t in toks:
        for w in set(t): df[w] = df.get(w, 0) + 1
    qw = [w for w in query.lower().split() if w not in ("the", "a", "is", "of", "to", "and")]
    out = np.zeros(N)
    for w in qw:
        idf = math.log(1 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
        for i, t in enumerate(toks):
            f = t.count(w)
            if f:
                out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=3)
    ap.add_argument("--doc-tokens", type=int, default=6000)
    ap.add_argument("--k", type=int, nargs="+", default=[10, 30])
    args = ap.parse_args()

    arts = [fetch(t, Path("data/wiki")) for t in ARTICLES]
    arts = [a for a in arts if len(a) > 5000]
    rng = random.Random(3)
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))

    docs = []
    for i in range(args.n_docs):
        kind = ["amount", "eligibility", "exclusion"][i % 3]
        body = build_body(arts, rng, args.doc_tokens)
        amt, ha = rng.choice(AMOUNTS), rng.choice(HECTARES)
        clause = CLAUSES[kind].format(amt=amt, ha=ha)
        docs.append((plant(body, clause, [0.1, 0.5, 0.9][i % 3]), kind, amt, ha))

    cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    Q = emb.encode_query(
        [f"The one-time assistance payable to each eligible beneficiary is {a}." for a in AMOUNTS]
        + [f"Only farmers holding less than {h} hectares of irrigated land are eligible." for h in HECTARES]
        + ["Any applicant who is a permanent government employee is excluded."])

    tot_all = tot_sel = 0; correct_full = correct_pre = 0
    for di, (text, kind, amt, ha) in enumerate(docs):
        sents = units(text, 40)
        if kind == "amount":
            cands = Q[: len(AMOUNTS)]; gold = AMOUNTS.index(amt)
            qtext = f"The one-time assistance payable to each eligible beneficiary is {amt}."
        elif kind == "eligibility":
            cands = Q[len(AMOUNTS): len(AMOUNTS) + len(HECTARES)]; gold = HECTARES.index(ha)
            qtext = f"Only farmers holding less than {ha} hectares are eligible."
        else:
            cands = Q[-1:]; gold = 0; qtext = "permanent government employee is excluded"
        U = cent(emb.encode_doc(sents)); tot_all += len(sents)
        S = U @ cands.T
        ok_full = int(S.max(0).argmax() == gold) if len(cands) > 1 else None
        for k in args.k:
            idx = np.argsort(-bm25_scores(sents, qtext))[:k]
            Uk = cent(emb.encode_doc([sents[i] for i in idx])); tot_sel += len(idx)
            Sk = Uk @ cands.T
            ok_pre = int(Sk.max(0).argmax() == gold) if len(cands) > 1 else None
            if k == args.k[-1]:
                print(f"  doc{di} {kind:11s} sentences={len(sents):4d} kept={len(idx):3d} "
                      f"full_ok={ok_full} prefilter_ok={ok_pre} gold_in_topk={gold in [0]}")
        if kind == "amount":
            correct_full += int(S.max(0).argmax() == gold)
            idx = np.argsort(-bm25_scores(sents, qtext))[:args.k[-1]]
            Uk = cent(emb.encode_doc([sents[i] for i in idx]))
            correct_pre += int((Uk @ cands.T).max(0).argmax() == gold)
    print(f"embedded: full {tot_all} units vs prefilter {tot_sel} ({tot_all/max(tot_sel,1):.1f}x fewer)")

if __name__ == "__main__":
    main()
