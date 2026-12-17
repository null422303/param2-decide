"""Does chunk-MaxSim fix the 2048-token wall? (H3, H4)

The encoder sees 2048 tokens, so a 30k-token document cannot be embedded whole.
Three retrieval granularities are compared on the same documents:

  head     first ~1400 tokens, one vector. The naive API approach.
  chunk    ~400-token chunks, max cosine. What everyone builds first.
  small    ~150-token chunks, max cosine.
  sent     sentence-level units (~40 tokens), max cosine.

Candidates are scored as NLI-style *hypotheses* (2312.17543), not as bare
option strings: a 4-word clause inside a 400-token chunk is 4% of that chunk's
vector, and a bare "₹47,500" carries almost no signal on its own. So every
candidate is a full declarative sentence, and its score is the best-matching
unit in the document.

Justification is checked by exact string match against the winning unit - that
is H4, and it is what makes a decision auditable.

    python3 docs.py --n-docs 8 --doc-tokens 12000
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache, est_tokens

ARTICLES = [
    "Agriculture in India", "Economy of India", "Indian Railways", "Monsoon",
    "Wheat", "Rice", "Irrigation in India", "Soil salinity",
    "Green Revolution in India", "Punjab, India", "Maharashtra", "West Bengal",
    "Uttar Pradesh", "Kharif crop", "Fertilizer", "Land reform in India",
]
AMOUNTS = ["₹47,500", "₹12,300", "₹91,000", "₹8,750", "₹63,200", "₹25,400"]
HECTARES = [1, 2, 2.5, 5]
KINDS = ["amount", "eligibility", "exclusion", "amendment", "none"]

CLAUSES = {
    "amount": "Clause 7.1: The one-time assistance payable to each eligible beneficiary under this scheme is {amt}.",
    "eligibility": "Clause 4.2: Only farmers holding less than {ha} hectares of irrigated land are eligible for this scheme.",
    "exclusion": "Clause 5.4: Any applicant who is a permanent government employee is excluded from this scheme.",
    "amendment": "Clause 11 (amendment): Clause 7.1 is superseded with immediate effect; the assistance is now {amt}.",
}
GRAN = {"chunk": 400, "small": 150, "sent": 40}


def fetch(title: str, cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (re.sub(r"[^a-z0-9]+", "_", title.lower()) + ".txt")
    if f.exists():
        return f.read_text(encoding="utf-8")
    import httpx

    r = httpx.get("https://en.wikipedia.org/w/api.php",
                  params={"action": "query", "prop": "extracts", "explaintext": "1",
                          "format": "json", "titles": title, "redirects": "1"},
                  headers={"User-Agent": "param2-decide-research/1.0"}, timeout=60)
    text = next(iter(r.json()["query"]["pages"].values())).get("extract", "")
    f.write_text(text, encoding="utf-8")
    return text


def units(text: str, max_tok: int, overlap: float = 0.0) -> list[str]:
    if max_tok <= 45:  # sentence mode
        out = []
        for para in text.split("\n"):
            for s in re.split(r"(?<=[.!?])\s+", para.strip()):
                if len(s) > 20:
                    out.append(s)
        return out
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    out, cur, n = [], [], 0
    for p in paras:
        t = est_tokens(p)
        if n + t > max_tok and cur:
            out.append("\n".join(cur))
            cur = cur[-1:] if overlap > 0 else []
            n = sum(est_tokens(x) for x in cur)
        cur.append(p)
        n += t
    if cur:
        out.append("\n".join(cur))
    return out


def build_body(arts, rng, target):
    parts, n = [], 0
    while n < target:
        a = arts[rng.randrange(len(arts))]
        parts.append(a)
        n += est_tokens(a)
    return "\n".join(parts)


def plant(doc, clause, depth):
    paras = doc.split("\n")
    for i in range(int(depth * len(paras)), len(paras)):
        if len(paras[i].strip()) > 40:
            paras.insert(i, clause)
            return "\n".join(paras)
    return doc + "\n" + clause


def head(text, max_tokens=1400):
    n, out = 0, []
    for w in text.split():
        n += est_tokens(w + " ")
        if n > max_tokens:
            break
        out.append(w)
    return " ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=8)
    ap.add_argument("--doc-tokens", type=int, default=12000)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--thr", type=float, default=0.0)
    args = ap.parse_args()

    arts = [a for a in (fetch(t, Path("data/wiki")) for t in ARTICLES) if len(a) > 5000]
    rng = random.Random(args.seed)
    docs, meta = [], []
    for i in range(args.n_docs):
        kind = KINDS[i % len(KINDS)]
        depth = [0.08, 0.35, 0.6, 0.9][i % 4]
        body = build_body(arts, rng, args.doc_tokens)
        amt, ha = rng.choice(AMOUNTS), rng.choice(HECTARES)
        if kind != "none":
            body = plant(body, CLAUSES[kind].format(amt=amt, ha=ha), depth)
        docs.append(body)
        meta.append({"i": i, "kind": kind, "depth": depth, "amt": amt, "ha": ha,
                     "tokens": est_tokens(body)})
    print(f"{len(docs)} docs, {np.mean([m['tokens'] for m in meta])/1000:.1f}k tok mean, "
          f"{max(m['tokens'] for m in meta)/1000:.1f}k max")

    # candidate hypotheses: full declaratives, one per option
    queries = []
    for m in meta:
        i, kind = m["i"], m["kind"]
        if kind in ("amount", "amendment"):
            opts = [m["amt"]] + [a for a in AMOUNTS if a != m["amt"]][:3]
            random.Random(i).shuffle(opts)
            queries.append({"doc": i, "type": "choice", "q": "How much assistance is payable per beneficiary?",
                            "cands": {o: f"The one-time assistance payable to each eligible beneficiary is {o}." for o in opts},
                            "gold": m["amt"], "needle": m["amt"]})
        elif kind == "eligibility":
            queries.append({"doc": i, "type": "noul", "q": "Is eligibility limited by land holding size?",
                            "cands": {"yes": f"Only farmers holding less than {m['ha']} hectares of irrigated land are eligible.",
                                      "no": "There is no limit on land holding size for eligibility."},
                            "gold": "yes", "needle": f"{m['ha']} hectares"})
        elif kind == "exclusion":
            queries.append({"doc": i, "type": "noul", "q": "Are permanent government employees excluded?",
                            "cands": {"yes": "Any applicant who is a permanent government employee is excluded.",
                                      "no": "Permanent government employees are eligible to apply."},
                            "gold": "yes", "needle": "permanent government employee"})
        else:
            queries.append({"doc": i, "type": "noul", "q": "Are permanent government employees excluded?",
                            "cands": {"yes": "Any applicant who is a permanent government employee is excluded.",
                                      "no": "Permanent government employees are eligible to apply."},
                            "gold": "no", "needle": "permanent government employee"})

    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    H = emb.encode_doc([head(d) for d in docs])
    U: dict[str, tuple[np.ndarray, list[int]]] = {}
    for name, tok in GRAN.items():
        flat, owner = [], []
        for i, d in enumerate(docs):
            for x in units(d, tok):
                flat.append(x)
                owner.append(i)
        print(f"embedding {len(flat):5d} '{name}' units ...", flush=True)
        U[name] = (emb.encode_doc(flat), owner, flat)

    hyp_texts = [t for q in queries for t in q["cands"].values()]
    Q = emb.encode_query(hyp_texts)

    corpus = np.vstack([H, Q] + [M for M, _, _ in U.values()])
    cen = g.Centerer().fit(corpus)
    H, Q = cen.transform(H), cen.transform(Q)
    U = {k: (cen.transform(M), o, f) for k, (M, o, f) in U.items()}

    off = 0
    qoff = []
    for q in queries:
        qoff.append((off, len(q["cands"])))
        off += len(q["cands"])
    masks = {k: {} for k in U}
    for k, (M, owner, _f) in U.items():
        arr = np.array(owner)
        for i in range(len(docs)):
            masks[k][i] = np.where(arr == i)[0]

    rows = []
    for qi, q in enumerate(queries):
        i = q["doc"]
        base, n = qoff[qi]
        names = list(q["cands"])
        for cond in ["head"] + list(GRAN):
            sc = {}
            for k, name in enumerate(names):
                v = Q[base + k]
                if cond == "head":
                    sc[name] = float(H[i] @ v)
                else:
                    M, _o, _f = U[cond]
                    idx = masks[cond][i]
                    sc[name] = float(np.max(M[idx] @ v))
            pred = max(sc, key=sc.get)
            ok = pred == q["gold"]
            # H4: does the winning unit contain the decisive string verbatim?
            if cond == "head":
                hit = q["needle"].lower() in head(docs[i]).lower()
            else:
                idx = masks[cond][i]
                best = int(idx[np.argmax(U[cond][0][idx] @ Q[base + names.index(pred)])])
                unit_text = U[cond][2][best] if cond != "head" else ""
                hit = q["needle"].lower() in unit_text.lower()
            rows.append({"cond": cond, "kind": meta[i]["kind"], "depth": meta[i]["depth"],
                         "type": q["type"], "ok": bool(ok), "hit": bool(hit)})

    print(f"\n{'granularity':12s} {'n':>3s} {'acc':>6s} {'choice':>7s} {'noul':>6s} {'justified':>10s}")
    for cond in ["head"] + list(GRAN):
        rs = [r for r in rows if r["cond"] == cond]
        ch = [r["ok"] for r in rs if r["type"] == "choice"]
        no = [r["ok"] for r in rs if r["type"] == "noul"]
        print(f"{cond:12s} {len(rs):3d} {np.mean([r['ok'] for r in rs]):6.3f} "
              f"{np.mean(ch) if ch else 0:7.3f} {np.mean(no) if no else 0:6.3f} "
              f"{np.mean([r['hit'] for r in rs]):10.3f}")

    print("\naccuracy by needle depth:")
    for d in (0.08, 0.35, 0.6, 0.9):
        line = f"  depth {d:4.2f}"
        for cond in ["head"] + list(GRAN):
            rs = [r["ok"] for r in rows if r["cond"] == cond and r["depth"] == d]
            if rs:
                line += f"  {cond}={np.mean(rs):.2f}"
        print(line)

    out = Path("runs/docs"); out.mkdir(parents=True, exist_ok=True)
    (out / "docs.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
    print(f"\n-> {out/'docs.json'}")


if __name__ == "__main__":
    main()
