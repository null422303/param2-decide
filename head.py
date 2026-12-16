"""One shared pairwise scorer, three readouts.

Papers
------
2404.12365  FastFit
    Score each (question, option) *pair* with a shared function instead of
    training one class per label. Works when classes are many and semantically
    similar (their motivating case), and it is the only design that lets a new
    option be added at inference by embedding it - no retrain.
1901.07884  CORAL  - rank-consistent ordinal regression via shared weights and
                     ordered biases. The `score` primitive needs this shape.
2111.08851  CORN   - conditional probabilities P(Y>k | Y>k-1) multiplied, which
                     is monotone by construction. We use its readout: cumulative
                     probabilities are repaired with an isotonic cummin so a
                     softmax can never say P(Y>3) > P(Y>2).

Why one scorer for all three primitives
---------------------------------------
`noul` is a choice over {false, true}; `score` is a choice over ordered levels.
Collapsing them means one parameter set, one training loop, one feature builder,
and probabilities that are always distributions rather than ad-hoc sigmoids.

Structure
---------
    phi(s, stats, q, o)  ->  f = v . tanh(W phi + b)        (shared scorer)
    choice : softmax over { f(o_k) }
    noul   : softmax over { f(false), f(true) }             -> noul = p(true)
    score  : softmax over { f(L_k) } -> cummin repair -> expected level
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from bank import Bank, Question, Target, read_jsonl
from embedder import Embedder, _unit
from field import FieldPooler, FieldState

PAIR_DIMS = 64
N_STATS = 5
FEAT_VERSION = 2


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


def feature_dim(dim: int) -> int:
    return 3 + min(PAIR_DIMS, dim) + N_STATS


def build_features(s: np.ndarray, stats: np.ndarray, q: np.ndarray, o: np.ndarray, dim: int) -> np.ndarray:
    """phi: relationships between the three vectors, plus field diagnostics."""
    k = min(PAIR_DIMS, dim)
    return np.concatenate(
        [
            np.array(
                [
                    float(s @ o),  # is this option near the state at all
                    float(s @ q),  # is the state near the question
                    float(q @ o),  # is this option near the question
                ],
                dtype=np.float32,
            ),
            (s[:k] * o[:k]).astype(np.float32),  # shared Matryoshka subspace
            stats.astype(np.float32),
        ]
    )


# ---------------------------------------------------------------------------
# shared scorer + adam
# ---------------------------------------------------------------------------


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


@dataclass
class SharedScorer:
    hidden: int = 64

    def init(self, fdim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W = (rng.normal(size=(fdim, self.hidden)) * 0.1 / np.sqrt(fdim)).astype(np.float32)
        self.b = np.zeros(self.hidden, dtype=np.float32)
        self.v = (rng.normal(size=self.hidden) * 0.1).astype(np.float32)

    def forward(self, PHI: np.ndarray) -> np.ndarray:
        self._tanh = np.tanh(PHI @ self.W + self.b)
        return self._tanh @ self.v

    def backward(self, PHI: np.ndarray, df: np.ndarray) -> dict[str, np.ndarray]:
        dz = df[:, None] * self.v[None, :] * (1.0 - self._tanh**2)
        return {"W": PHI.T @ dz, "b": dz.sum(axis=0), "v": df @ self._tanh}

    def params(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b, "v": self.v}


class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3, betas=(0.9, 0.999)):
        self.lr, self.betas = lr, betas
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.betas
        for k in params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - b1**self.t)
            vhat = self.v[k] / (1 - b2**self.t)
            params[k] -= (self.lr * mhat / (np.sqrt(vhat) + 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# readouts
# ---------------------------------------------------------------------------


def repair_monotone(p: np.ndarray) -> np.ndarray:
    """CORN-style cumulative repair on an ordered level distribution.

    Guarantees P(Y>k) non-increasing in k, so the expected level is coherent.
    Returns the 1-D normalised probabilities.
    """
    cum = np.cumsum(p[::-1])[::-1]  # P(Y >= k)
    cum = np.minimum.accumulate(cum)  # isotonic down-step
    out = -np.diff(np.concatenate([cum, [0.0]]))
    out = np.clip(out, 1e-9, None)
    return out / out.sum()


def readout(q: Question, f: np.ndarray) -> dict:
    p = _softmax(f.astype(np.float64))
    if q.type == "score":
        p = repair_monotone(p)
        expected = float(np.dot(np.arange(len(p)), p))
        top = int(np.argmax(p))
        return {
            "type": "score",
            "score": expected,
            "probabilities": {q.options()[i]: float(p[i]) for i in range(len(p))},
            "confidence": float(p[top]),
        }
    if q.type == "noul":
        order = q.options()  # ["false","true"]
        return {
            "type": "noul",
            "noul": float(p[1]),
            "probabilities": {order[i]: float(p[i]) for i in range(2)},
            "confidence": float(max(p[0], p[1])),
        }
    top = int(np.argmax(p))
    return {
        "type": "choice",
        "choice": q.options()[top],
        "probabilities": {q.options()[i]: float(p[i]) for i in range(len(p))},
        "confidence": float(p[top]),
    }


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


@dataclass
class Model:
    bank: Bank
    dim: int
    fdim: int
    scorer: SharedScorer
    temperature: dict[str, float] = field(default_factory=dict)  # group -> T
    tau: dict[str, float] = field(default_factory=dict)  # group -> conformal threshold
    meta: dict = field(default_factory=dict)

    # -- inference ----------------------------------------------------------

    def scores(self, s: np.ndarray, stats: np.ndarray, qv: np.ndarray, q: Question) -> np.ndarray:
        opts = q.options()
        PHI = np.stack([build_features(s, stats, qv, self._opt_vec(q, o), self.dim) for o in opts])
        return self.scorer.forward(PHI)

    def _opt_vec(self, q: Question, opt: str) -> np.ndarray:
        if not hasattr(self, "_opt_cache"):
            self._opt_cache: dict[tuple[str, str], np.ndarray] = {}
        key = (q.id, opt)
        if key not in self._opt_cache:
            emb = getattr(self, "_embedder", None)
            if emb is None:
                raise RuntimeError("option vectors not attached; call Model.attach_options(embedder)")
            # A new option at inference time: embed it, no retrain (2404.12365).
            self._opt_cache[key] = emb.encode_doc([q.option_text(opt)])[0]
        return self._opt_cache[key]

    def attach_options(self, embedder: Embedder, bank: Bank | None = None) -> None:
        self._embedder = embedder
        bank = bank or self.bank
        cache: dict[tuple[str, str], np.ndarray] = {}
        for q in bank:
            texts = [q.option_text(o) for o in q.options()]
            vecs = embedder.encode_doc(texts)
            for o, v in zip(q.options(), vecs):
                cache[(q.id, o)] = v
        self._opt_cache = cache

    def group(self, q: Question, lang: str) -> str:
        """Calibration region (2306.04590): the finest slice that has data."""
        return f"{q.id}|{lang}"

    def temperature_for(self, q: Question, lang: str) -> float:
        for key in (self.group(q, lang), f"{q.type}|{lang}", f"{q.id}", q.type, "global"):
            if key in self.temperature:
                return self.temperature[key]
        return 1.0

    def predict(self, state_vec, stats, qv, q: Question, lang: str = "en") -> dict:
        f = self.scores(state_vec, stats, qv, q)
        g = self.group(q, lang)
        T = self.temperature_for(q, lang)
        ans = readout(q, f / max(T, 1e-3))
        ans["qid"] = q.id
        ans["lang"] = lang
        return ans

    # -- persistence --------------------------------------------------------

    def save(self, out_dir: str | Path) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / "scorer.npz", W=self.scorer.W, b=self.scorer.b, v=self.scorer.v
        )
        self.bank.save(d / "bank.json")
        (d / "model.json").write_text(
            json.dumps(
                {
                    "dim": self.dim,
                    "fdim": self.fdim,
                    "hidden": self.scorer.hidden,
                    "temperature": self.temperature,
                    "tau": self.tau,
                    "meta": self.meta,
                    "feat_version": FEAT_VERSION,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, out_dir: str | Path) -> "Model":
        d = Path(out_dir)
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        if meta.get("feat_version") != FEAT_VERSION:
            raise RuntimeError("feature layout changed; retrain")
        z = np.load(d / "scorer.npz")
        sc = SharedScorer(hidden=meta["hidden"])
        sc.W, sc.b, sc.v = z["W"], z["b"], z["v"]
        return cls(
            bank=Bank.load(d / "bank.json"),
            dim=meta["dim"],
            fdim=meta["fdim"],
            scorer=sc,
            temperature=meta.get("temperature", {}),
            tau=meta.get("tau", {}),
            meta=meta.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


@dataclass
class TrainCfg:
    epochs: int = 6
    lr: float = 3e-3
    hidden: int = 64
    seed: int = 0
    instruction_conditioned: bool = False
    verbose: bool = True


def _field_for(cfg, pooler, embedder, text, lang, q, bank):
    instr = bank.instruction_for(q) if cfg.instruction_conditioned else None
    return pooler.build(text, lang=lang, instruction=instr)


def train(
    targets_path: str | Path,
    bank: Bank,
    embedder: Embedder,
    pooler: FieldPooler,
    cfg: TrainCfg = TrainCfg(),
    states_path: str | Path | None = None,
) -> Model:
    """Fit the shared scorer on teacher distributions.

    Every example contributes one listwise objective over its option set:
    cross-entropy against the teacher's *distribution*, which is why ``score``
    can be fit without the levels being hard-labelled.
    """
    if states_path is None:
        states_path = Path(targets_path).parent / "states.jsonl"
    states = {s["id"]: s for s in read_jsonl(states_path)}
    rows = [Target.from_json(d) for d in read_jsonl(targets_path)]

    dim = embedder.dim
    fdim = feature_dim(dim)
    sc = SharedScorer(hidden=cfg.hidden)
    sc.init(fdim, seed=cfg.seed)
    opt = Adam(sc.params(), lr=cfg.lr)

    # cache field states (and, when instruction-conditioned, per (state,q))
    cache: dict[tuple[str, str | None], FieldState] = {}
    examples = []
    for t in rows:
        q = bank[t.qid]
        if t.state_id not in states:
            continue
        key = (t.state_id, bank.instruction_for(q) if cfg.instruction_conditioned else None)
        if key not in cache:
            cache[key] = pooler.build(states[t.state_id]["text"], lang=t.lang, instruction=key[1])
        fs = cache[key]
        qv = embedder.encode_query([q.instructions])[0]
        opv = embedder.encode_doc([q.option_text(o) for o in q.options()])
        s_vec, stats = pooler.represent(fs, qv)
        examples.append((t, q, fs, qv, opv, s_vec, stats))

    if not examples:
        raise RuntimeError("no training examples; check states/targets alignment")

    for ep in range(cfg.epochs):
        rng = np.random.default_rng(cfg.seed + ep)
        order = rng.permutation(len(examples))
        total = 0.0
        for i in order:
            t, q, fs, qv, opv, s_vec, stats = examples[i]
            K = len(opv)
            PHI = np.stack([build_features(s_vec, stats, qv, opv[k], dim) for k in range(K)])
            f = sc.forward(PHI)
            y = np.asarray(t.normalised(), dtype=np.float32)
            if len(y) != K:
                continue
            p = _softmax(f.astype(np.float64)).astype(np.float32)
            total += float(-(y * np.log(p + 1e-12)).sum())
            opt.step(sc.params(), sc.backward(PHI, (p - y).astype(np.float32)))
        if cfg.verbose:
            print(f"  epoch {ep + 1}/{cfg.epochs}  ce={total / max(1, len(examples)):.4f}")

    model = Model(bank=bank, dim=dim, fdim=fdim, scorer=sc, meta={"cfg": cfg.__dict__})
    model.attach_options(embedder, bank)
    return model
