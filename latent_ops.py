"""Do the "latent space reasoning" operators actually work?

The Gemini thread proposed: negation by projection, OR-gates by subspace span,
multi-hop traversal by residual vector addition, and diffusion on a clause graph.
Each is testable with a small controlled corpus and no training. This script
tests them and reports the numbers, including when they fail.

    project_out   remove a nuisance direction (rain) and see whether nuisance
                  clauses stop matching - the real question, not "can a vector
                  be orthogonalised" (which is trivially true)
    basis_score   OR over conditions: does the item match ANY accepted pattern
    hop           A -> B -> C: can two vector additions reach a fact that has no
                  lexical overlap with the query?
    diffuse       personalised PageRank over a clause graph

    PARAM_API_KEY=... python3 latent_ops.py
"""

from __future__ import annotations

import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

CASES = [
    ("Heavy rain destroyed my standing crop last week.", "rain"),
    ("The district recorded 240 mm of rainfall in July.", "rain"),
    ("Hailstorm damage was reported across three villages.", "weather"),
    ("Flood water entered the fields after the storm.", "weather"),
    ("My crop failed because of a pest attack.", "pest"),
    ("Locust swarms reached the district in August.", "pest"),
]

# nuisance clauses compete with the target; each shares a theme with the query
TARGET = "Relief is payable to farmers whose crops are not covered by insurance."
NUISANCE = [
    "Rainfall in the district exceeded the seasonal average.",
    "The monsoon forecast predicts heavy rain next week.",
    "Insurance companies reported a rise in crop claims.",
    "Weather stations recorded a hailstorm in three districts.",
    "Pest control officers inspected the affected fields.",
]

CHAINS = [
    ("a small farmer", "Small farmers belong to the marginal category.",
     "The marginal category qualifies for interest subvention."),
    ("a tenant cultivator", "Tenant cultivators are classified as landless labour.",
     "Landless labour qualifies for a wage support payment."),
    ("a woman farmer", "Women farmers are enrolled as joint account holders.",
     "Joint account holders qualify for an additional top-up grant."),
    ("a dairy farmer", "Dairy farmers are registered as allied activity units.",
     "Allied activity units qualify for a fodder subsidy."),
    ("a migrant worker", "Migrant workers are listed as unorganised sector workers.",
     "Unorganised sector workers qualify for a registration benefit."),
    ("a fisher", "Fishers are enrolled under the coastal livelihood register.",
     "The coastal livelihood register qualifies for boat insurance support."),
]


def rank(scores: np.ndarray, target_idx: int) -> int:
    return int(np.where(np.argsort(-scores) == target_idx)[0][0]) + 1


def main() -> None:
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"),
                       VectorCache("cache/vectors.sqlite"))
    Q = emb.encode_query([c[0] for c in CASES])
    T = emb.encode_query([TARGET])
    N = emb.encode_query(NUISANCE)
    themes = [c[1] for c in CASES]
    vectors = {t: emb.encode_query([f"the topic of {t}"])[0] for t in set(themes)}
    mu = np.vstack([Q, T, N, np.stack(list(vectors.values()))]).mean(0)

    def cen(x):
        z = x - mu
        return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9)

    Q, T, N = cen(Q), cen(T), cen(N)
    vectors = {k: cen(v) for k, v in vectors.items()}

    print("=== project_out: demote nuisance clauses before ranking the target ===")
    print(f"{'query':50s} {'raw':>4s} {'theme':>6s} {'nuis':>5s}")
    r_raw, r_theme, r_nuis = [], [], []
    u_nuis = g.centroid(N)  # what all distractors share
    for i, (q, theme) in enumerate(zip(Q, themes)):
        cand = np.vstack([T, N])
        rr = rank(cand @ q, 0)
        rt = rank(cand @ g.project_out(q, vectors[theme]), 0)
        rn = rank(cand @ g.project_out(q, u_nuis), 0)
        r_raw.append(rr); r_theme.append(rt); r_nuis.append(rn)
        print(f"{CASES[i][0][:48]:50s} {rr:4d} {rt:6d} {rn:5d}")
    print(f"  mean rank  raw {np.mean(r_raw):.2f} | theme {np.mean(r_theme):.2f} | "
          f"nuisance-centroid {np.mean(r_nuis):.2f}   (1 = best of 6)")

    print("\n=== basis_score: OR over conditions vs a single centroid ===")
    conds = emb.encode_query(["a small farmer", "a tenant cultivator", "a woman farmer"])
    outside = emb.encode_query(["a large commercial sugar mill"])
    conds, outside = cen(conds), cen(outside)
    c1 = g.centroid(conds)
    for name, v in (("in-span (small farmer)", conds[0]), ("out-of-span (sugar mill)", outside[0])):
        print(f"  {name:26s} basis={g.basis_score(v, conds):.3f}  centroid={float(v @ c1):.3f}")

    print("\n=== hop: can two vector additions reach a lexically disjoint fact? ===")
    qs = emb.encode_query([c[0] for c in CHAINS])
    b = emb.encode_query([c[1] for c in CHAINS])
    c = emb.encode_query([c[2] for c in CHAINS])
    all_ = np.vstack([qs, b, c])
    mu2 = all_.mean(0)
    qs, b, c = cen(qs), cen(b), cen(c)
    F = np.vstack([qs, b, c])
    print(f"{'query':26s} {'direct':>7s} {'hop1':>6s} {'hop2':>6s} {'oracle':>7s}")
    d0, d1, d2, d_or = [], [], [], []
    for i in range(len(CHAINS)):
        r0 = rank(c @ qs[i], i)
        # non-oracle traversal: retrieve from ALL facts, no gold intermediate
        v = qs[i]
        ranks = []
        for _ in range(2):
            top = np.argsort(-(F @ v))[:3]
            v = g.unit(v + 0.8 * g.centroid(F[top]))
            ranks.append(rank(c @ v, i))
        # oracle upper bound: add the correct intermediate fact directly
        v_or = g.unit(qs[i] + 0.8 * b[i])
        r_or = rank(c @ v_or, i)
        d0.append(r0); d1.append(ranks[0]); d2.append(ranks[1]); d_or.append(r_or)
        print(f"{CHAINS[i][0]:26s} {r0:7d} {ranks[0]:6d} {ranks[1]:6d} {r_or:7d}")
    print(f"  mean rank direct {np.mean(d0):.2f} | hop1 {np.mean(d1):.2f} | hop2 {np.mean(d2):.2f} | "
          f"oracle {np.mean(d_or):.2f}  (lower better, n={len(d0)})")
    print("  hop columns retrieve from the corpus only; 'oracle' adds the gold")
    print("  intermediate and is an upper bound, not a result.")

    print("\n=== diffuse: activation spread over a clause graph ===")
    F = np.vstack([qs, b, c])
    W = g.diffusion_matrix(F, k=3)
    act = g.diffuse(qs[0], F, W, beta=0.85, iters=4)
    top = np.argsort(-act)[:5]
    label = lambda j: ("Q" if j < len(qs) else "B" if j < 2 * len(qs) else "C") + str(j % len(qs))
    print("  top-5 activated nodes:", [label(int(j)) for j in top])
    print(f"  correct C0 in top-5: {'yes' if 2 * len(qs) in top else 'no'}")


if __name__ == "__main__":
    main()
