"""Decision by geometry. No trained network, no gradients, no second model.

Everything here is linear algebra, sorting, and counting. That is not a
limitation to apologise for - the rule "Param 2 Embedding is the only AI model"
is satisfied by construction, and every constant is inspectable.

Measured facts this module is built around (`probe.py`):
  * raw embeddings are anisotropic: mean unrelated cosine 0.597. Thresholding on
    a raw cosine is meaningless because unrelated p99 (0.718) exceeds the
    same-concept minimum (0.657). Centering fixes it: -0.021, gap +0.697.
  * MRL to 256 dims costs nothing (gap 0.276 -> 0.291).
  * rubric levels project monotonically on an axis: -0.43, -0.20, -0.07, +0.43.

These are the eight operators. A decision is a written program over them, so it
can be replayed and audited line by line.

    1 center      v <- (v - mu) / ||v - mu||          (removes the common cone)
    2 centroid    c_k = mean(prototypes_k), unit norm
    3 maxsim      score(q, doc) = max_j cos(q, chunk_j)   [2004.12832 ColBERT]
    4 project_out negation: remove the excluded direction   [Gram-Schmidt]
    5 basis_score OR-gate: ||Q^T v|| over an orthonormal basis of conditions
    6 axis        signed position on an ordinal direction (routine -> critical)
    7 hop         residual traversal through a corpus (vector chain-of-thought)
    8 diffuse     personalised PageRank over a clause graph (indirect evidence)

Readouts turn scores into the three primitives: choice (softmax over options),
noul (two-sided contrast), score (monotone level distribution over the axis).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- 1
class Centerer:
    """All-but-the-top, in its simplest useful form.

    The anisotropy measurement (0.597) says the vectors share a dominant
    direction. Subtracting the corpus mean removes it. Optionally also removes
    the top principal directions, which is the "all-but-the-top" variant of
    1711.11211; kept off by default because one-free-parameter wins are less
    likely to be luck on small corpora.
    """

    def __init__(self) -> None:
        self.mu: np.ndarray | None = None

    def fit(self, V: np.ndarray) -> "Centerer":
        self.mu = V.mean(axis=0, keepdims=True)
        return self

    def transform(self, V: np.ndarray) -> np.ndarray:
        if self.mu is None:
            raise RuntimeError("Centerer not fitted")
        Z = V - self.mu
        return Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + EPS)


def unit(V: np.ndarray) -> np.ndarray:
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + EPS)


# --------------------------------------------------------------------------- 2
def centroid(V: np.ndarray) -> np.ndarray:
    """Mean of prototypes, unit norm. The cheapest classifier that works."""
    if V.ndim == 1:
        return unit(V)
    return unit(V.mean(axis=0))


# --------------------------------------------------------------------------- 3
def maxsim(q: np.ndarray, chunks: np.ndarray) -> float:
    """ColBERT-style late interaction: one premise, its single best chunk.

    A mean over chunks would average a decisive clause with twelve irrelevant
    ones. The max is why a 32k document can be searched without a 32k window.
    """
    return float(np.max(chunks @ q))


def maxsim_per_premise(premises: np.ndarray, chunks: np.ndarray) -> np.ndarray:
    return np.max(premises @ chunks.T, axis=1)


# --------------------------------------------------------------------------- 4
def project_out(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Remove the component of v along u, then renormalise.

    This is the only way cosine similarity can express "A but NOT B": after
    projecting out 'insured', a query for 'crop loss, not insured' stops being
    dragged toward insurance clauses by lexical overlap.
    """
    u = unit(u)
    return unit(v - float(v @ u) * u)


def orthogonalize(V: np.ndarray) -> np.ndarray:
    """Orthonormal basis of a set of condition vectors (QR, economy)."""
    Q, R = np.linalg.qr(V.T)
    keep = np.abs(np.diag(R)) > 1e-8
    return Q[:, keep].T


# --------------------------------------------------------------------------- 5
def basis_score(v: np.ndarray, conditions: np.ndarray) -> float:
    """OR-gate: how much of v lies in the span of the valid conditions.

    ||Q^T v|| is large when v satisfies *any* combination of the conditions and
    small when it lies outside their subspace entirely - which is what 'does
    this case match any accepted pattern' means geometrically.
    """
    Q = orthogonalize(conditions)
    return float(np.linalg.norm(Q @ v))


def and_gate(ps: np.ndarray) -> float:
    """Conjunction as a product: one failed condition vetoes the decision."""
    return float(np.prod(np.clip(ps, 0.0, 1.0)))


# --------------------------------------------------------------------------- 6
def axis(V: np.ndarray, low: int = 0, high: int | None = None) -> np.ndarray:
    """Unit direction from the lowest rubric level to the highest."""
    high = len(V) - 1 if high is None else high
    d = V[high] - V[low]
    return d / (np.linalg.norm(d) + EPS)


def axis_position(v: np.ndarray, levels: np.ndarray) -> float:
    """Signed position of v relative to the level anchors, scaled to [0, n-1]."""
    d = axis(levels)
    pos = levels @ d
    lo, hi = float(pos.min()), float(pos.max())
    if hi - lo < EPS:
        return 0.0
    return float((v @ d - lo) / (hi - lo)) * (len(levels) - 1)


def level_distribution(v: np.ndarray, levels: np.ndarray, sigma: float = 0.35) -> np.ndarray:
    """Probabilities over ordered levels from axis distance.

    A Gaussian kernel over each level's position on the axis. sigma is in units
    of 'levels', so 0.35 means neighbouring levels overlap substantially - the
    model is allowed to be uncertain between 2 and 3, which an argmax forbids.
    """
    d = axis(levels)
    pos = levels @ d
    lo, hi = float(pos.min()), float(pos.max())
    if hi - lo < EPS:
        p = np.ones(len(levels)) / len(levels)
        return p
    x = (float(v @ d) - lo) / (hi - lo) * (len(levels) - 1)
    z = (x - np.arange(len(levels))) / sigma
    p = np.exp(-0.5 * z * z)
    return p / p.sum()


# --------------------------------------------------------------------------- 7
def hop(
    v: np.ndarray,
    facts: np.ndarray,
    labels: np.ndarray | None = None,
    k: int = 5,
    alpha: float = 0.6,
    hops: int = 2,
    terminal: np.ndarray | None = None,
    terminal_tol: float = 0.55,
) -> tuple[np.ndarray, list[int]]:
    """Residual traversal: v <- normalize(v + alpha * mean(top-k facts)).

    Vector chain-of-thought without a generator. Each hop pulls the state toward
    the evidence it retrieved while keeping the original goal (the residual),
    so 'symptom -> scheme -> penalty' can be bridged in two additions. Stops
    early when the state is close enough to a terminal decision anchor.
    """
    path: list[int] = []
    for _ in range(hops):
        sims = facts @ v
        top = np.argsort(-sims)[:k]
        path.extend(int(i) for i in top[:1])
        v = unit(v + alpha * centroid(facts[top]))
        if terminal is not None and float(np.max(terminal @ v)) >= terminal_tol:
            break
    return v, path


# --------------------------------------------------------------------------- 8
def diffusion_matrix(F: np.ndarray, k: int = 8) -> np.ndarray:
    """Row-normalised top-k cosine graph over facts (personalised PageRank)."""
    S = F @ F.T
    np.fill_diagonal(S, -np.inf)
    W = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :k]
    rows = np.arange(len(F))[:, None]
    W[rows, idx] = np.clip(S[rows, idx], 0, None)
    W /= W.sum(axis=1, keepdims=True) + EPS
    return W


def diffuse(v: np.ndarray, F: np.ndarray, W: np.ndarray, beta: float = 0.85, iters: int = 4) -> np.ndarray:
    """Seed activation from v, propagate over the graph, return node scores.

    Surfaces 2-3 hop conclusions that share no wording with the query: the
    activation flows through the graph rather than through the text.
    """
    s0 = np.clip(F @ v, 0, None)
    if s0.sum() < EPS:
        return s0
    s = s0 / s0.sum()
    for _ in range(iters):
        s = (1 - beta) * s0 + beta * (W.T @ s)
    return s


# --------------------------------------------------------------------------- 9
def knn_logits(
    v: np.ndarray,
    bank: np.ndarray,
    bank_labels: np.ndarray,
    n_classes: int,
    k: int = 16,
    tau: float = 0.05,
) -> np.ndarray:
    """Nonparametric class scores: a soft k-NN vote.

    score_c = log sum_{i in top-k, y_i = c} exp(sim_i / tau)

    This is the 'reference bank' the rules explicitly bless. It needs no fitted
    parameters beyond two disclosed integers (k, tau).
    """
    sims = bank @ v
    top = np.argsort(-sims)[:k]
    out = np.full(n_classes, -np.inf)
    for i in top:
        c = int(bank_labels[i])
        val = float(sims[i]) / tau
        out[c] = np.logaddexp(out[c], val) if np.isfinite(out[c]) else val
    # classes outside the top-k get a finite floor: -inf would poison any
    # downstream standardisation or temperature fit
    finite = out[np.isfinite(out)]
    floor = (finite.min() - 5.0) if finite.size else -5.0
    return np.where(np.isfinite(out), out, floor)


# -------------------------------------------------------------------------- 10
def softmax(z: np.ndarray, tau: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / tau
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fit_temperature(logits: list[np.ndarray], y: list[int]) -> float:
    """One scalar, fitted by minimising NLL on held-out logits (1706.04599).

    A bounded 1-D search on log(t) rather than a grid: the optimum moved outside
    the old grid when the embedding dimension changed, which showed up as ECE
    jumping from 0.05 to 0.18 with no code change to the calibration itself.
    """
    from scipy.optimize import minimize_scalar

    Z = [np.asarray(z, dtype=np.float64) for z in logits]
    Y = np.asarray(y)

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        total = 0.0
        for z, yi in zip(Z, Y):
            q = z / t
            q = q - q.max()
            e = np.exp(q)
            total -= float(np.log(max(e[yi] / e.sum(), 1e-12)))
        return total / len(Z)

    # A temperature fitted on a handful of items saturates: with 12 calibration
    # samples the optimiser drives t to the bound and confidence goes to 1.0
    # regardless of accuracy, which *raises* ECE. Refuse to pretend.
    if len(Y) < 30:
        return 1.0
    r = minimize_scalar(nll, bounds=(-3.0, 3.4), method="bounded",  # t in [0.05, 30]
                        options={"xatol": 1e-3})
    return float(np.exp(r.x))


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error on the top label."""
    conf = probs.max(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        total += m.sum() * abs(correct[m].mean() - conf[m].mean())
    return float(total / n)


def selective_threshold(scores: np.ndarray, correct: np.ndarray, alpha: float) -> float | None:
    """Risk-coverage optimum (1705.08500 Selective Classification).

    Sweep the acceptance threshold down the score order and keep the lowest
    threshold whose *empirical error on the accepted set* is within alpha. That
    maximises coverage subject to a risk budget - which is what a gate is for.
    Returns None when even the single highest-confidence item is wrong more
    often than alpha allows, i.e. the model cannot honestly reject anything.
    """
    if len(scores) == 0:
        return None
    order = np.argsort(-scores)
    s, c = scores[order], correct[order].astype(float)
    best_t, best_cov = None, -1.0
    for i in range(len(s)):
        err = 1.0 - c[: i + 1].mean()
        if err <= alpha:
            cov = (i + 1) / len(s)
            if cov > best_cov:
                best_t, best_cov = float(s[i]), cov
    return best_t


def apply_threshold(scores: np.ndarray, thr: float | None) -> np.ndarray:
    if thr is None:
        return np.zeros(len(scores), dtype=bool)
    return scores >= thr
