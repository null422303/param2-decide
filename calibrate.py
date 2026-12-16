"""Calibration and the confidence contract.

Papers
------
1706.04599  On Calibration of Modern Neural Networks
    Temperature scaling: one parameter, fitted post-hoc, fixes most of the
    over-confidence. Fitted here per (family x primitive x language), because
    a single global T hides exactly the language that is lying.
2306.04590  Proximity-Informed Calibration
    Calibration error is not uniform over the input space - it varies by region.
    "Region" in our setting is the language and the question family.
2107.07511  A Gentle Introduction to Conformal Prediction
    Distribution-free finite-sample guarantee: pick the threshold so that
    P(error | confidence >= tau) <= alpha. This is a *guarantee about groups*,
    not about a single answer - which is the only kind that survives a
    multilingual deployment.
    Exchangeability breaks across languages, so we use Mondrian (per-group)
    calibration instead of pooling everything.
2307.02764  When Does Confidence-Based Cascade Deferral Suffice?
    Max-softmax is a safe deferral signal only when it is calibrated and class
    difficulties do not differ wildly. Hence: calibrate first, then trust tau.

What "confidence" means here
----------------------------
Exactly what the Decoice / System One docs say it is: the maximum probability
after temperature scaling. Not a separate head - a re-scaled probability, plus a
conformal threshold that turns it into an actionable routing rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# temperature
# ---------------------------------------------------------------------------


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    """p^(1/T) renormalised - equivalent to scaling logits by 1/T."""
    T = max(float(T), 1e-3)
    z = np.log(np.clip(probs, 1e-12, None)) / T
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def fit_temperature(probs: np.ndarray, correct: np.ndarray, grid: np.ndarray | None = None) -> float:
    """Pick T minimising NLL on held-out data. One scalar, no gradient needed."""
    grid = grid if grid is not None else np.geomspace(0.3, 5.0, 60)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    best, best_nll = 1.0, np.inf
    for T in grid:
        p = np.clip(probs ** (1.0 / T), 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True) if p.ndim > 1 else p
        pc = p[np.arange(len(correct)), correct] if p.ndim > 1 else p
        nll = -np.log(np.clip(pc, 1e-12, None)).mean()
        if nll < best_nll:
            best, best_nll = float(T), nll
    return best


# ---------------------------------------------------------------------------
# conformal (Mondrian / per-group)
# ---------------------------------------------------------------------------


@dataclass
class Conformal:
    """Split-conformal threshold on (1 - confidence), per group.

    Calibration set in, threshold out. Then:

        confidence >= tau(group)   =>   P(wrong) <= alpha

    with a finite-sample correction of ceil((n+1)(1-alpha))/n.
    """

    alpha: float = 0.05
    tau: dict[str, float] = None  # group -> threshold
    fallback: float = 0.99

    def fit(self, groups: list[str], conf: np.ndarray, correct: np.ndarray) -> "Conformal":
        self.tau = {}
        n_total = len(conf)
        for g in sorted(set(groups)):
            m = np.array([x == g for x in groups])
            n = int(m.sum())
            if n < 8:  # too few to say anything honest
                continue
            scores = 1.0 - conf[m]  # nonconformity
            q = np.ceil((n + 1) * (1 - self.alpha)) / n
            q = min(q, 1.0)
            tau = float(np.quantile(scores, q))
            self.tau[g] = float(1.0 - tau)
        if not self.tau:
            # global fallback, labelled loudly
            q = min(np.ceil((n_total + 1) * (1 - self.alpha)) / n_total, 1.0)
            self.tau["global"] = float(1.0 - np.quantile(1.0 - conf, q))
        return self

    def threshold(self, group: str) -> float:
        return self.tau.get(group, self.tau.get(group.split("|")[-1], self.tau.get("global", self.fallback)))

    def coverage(self, groups, conf, correct) -> dict[str, dict]:
        """Empirical coverage per group: guaranteed >= 1-alpha if exchangeable."""
        out = {}
        for g in sorted(set(groups)):
            m = np.array([x == g for x in groups])
            t = self.threshold(g)
            keep = m & (conf >= t)
            out[g] = {
                "n": int(m.sum()),
                "kept": int(keep.sum()),
                "acc_when_kept": float(correct[keep].mean()) if keep.any() else float("nan"),
                "tau": t,
            }
        return out


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1) if probs.ndim > 1 else probs
    hit = correct.astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        total += abs(conf[m].mean() - hit[m].mean()) * m.mean()
    return float(total)


def brier(probs: np.ndarray, correct: np.ndarray) -> float:
    """Multiclass Brier. Requires one option count, so call it per question id."""
    if probs.ndim == 1:
        return float(np.mean((probs - correct) ** 2))
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(correct)), correct] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def brier_top(conf: np.ndarray, correct: np.ndarray) -> float:
    """Top-label Brier: (confidence - hit)^2. Option-count agnostic."""
    return float(np.mean((np.asarray(conf, dtype=np.float64) - np.asarray(correct, dtype=np.float64)) ** 2))


def ece_top(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Top-label ECE, for mixing question types with different option counts."""
    return ece(np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=np.float64), bins=bins)
