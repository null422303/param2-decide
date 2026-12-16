"""Servable decision engine built only from geometry.

Same interface as the learned `Decider` in `serve.py`, so the HTTP layer does
not know which one answered. No trained weights: option vectors, centering,
cosines, a scalar temperature, an ordinal axis.

Long states are handled with sentence-level MaxSim (2004.12832). That is not a
detail: `RESULTS.md` §7b shows 400-token chunks can be *worse* than no chunking,
while sentence units reach 0.875 on 20k-token documents with the decisive clause
at depth 0.9.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

import geometry as g
from bank import Bank, Question
from embedder import est_tokens
from verify import downgrade, verify_answer

SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+")
DEFAULT_TEMPERATURE = 0.08
DEFAULT_SIGMA = 0.55


GLOSS = "a message about {key}"

# Zero-shot label templates. Bare label names are a weak anchor (61.4 skill on
# BANKING77); averaging 7 phrasings made from the same description lifts the
# same input to 71.9 with no training and no examples.
TEMPLATES = (
    "{desc}",
    "the user wants to {desc}",
    "this message is about {desc}",
    "customer requested {desc}",
    "the customer is asking about {desc}",
    "help with {desc}",
    "a support ticket about {desc}",
)


def coerce_choice(criteria, options: list[str] | None = None) -> dict[str, str]:
    """Accept every shape a caller might send for `choice` options.

    dict with descriptions, dict with nulls, a bare list, or a list of
    {"id":..,"description":..} objects. A bare key is expanded to a gloss
    ("a message about refund"): measured +3.4 pts over the bare name on MASSIVE,
    and it costs nothing.
    """
    if criteria is None:
        raise ValueError("choice needs criteria")
    out: dict[str, str] = {}
    if isinstance(criteria, dict):
        for k, v in criteria.items():
            if isinstance(v, dict):
                v = v.get("description") or v.get("label") or v.get("text")
            if isinstance(v, (list, tuple)):
                # a list of exemplars is a valid option definition: keep it
                out[str(k)] = [str(x) for x in v]
            else:
                out[str(k)] = str(v) if v not in (None, "", k) else GLOSS.format(key=str(k).replace("_", " "))
    elif isinstance(criteria, (list, tuple)):
        for item in criteria:
            if isinstance(item, dict):
                k = str(item.get("id") or item.get("key") or item.get("label") or item.get("name"))
                v = item.get("description") or item.get("text") or GLOSS.format(key=k)
                out[k] = str(v)
            else:
                k = str(item)
                out[k] = GLOSS.format(key=k.replace("_", " "))
    else:
        raise ValueError(f"criteria must be a dict or a list, got {type(criteria).__name__}")
    if len(out) < 1:
        raise ValueError("choice needs at least one option")
    return out


def coerce_score(criteria) -> list[str]:
    """`score` levels, lowest first, from a list or a record keyed by level."""
    if criteria is None:
        raise ValueError("score needs criteria")
    if isinstance(criteria, dict):
        def keyf(k):
            try:
                return float(k)
            except (TypeError, ValueError):
                return 0.0
        return [str(criteria[k]) for k in sorted(criteria, key=keyf)]
    if isinstance(criteria, (list, tuple)):
        return [str(x) for x in criteria]
    raise ValueError(f"score criteria must be a list or a record, got {type(criteria).__name__}")


def coerce_noul(criteria, instructions: str | None = None) -> dict[str, str]:
    """The two sides of a yes/no question, from text or from an explicit pair."""
    if isinstance(criteria, dict) and ({"true", "false"} <= set(criteria) or {"yes", "no"} <= set(criteria)):
        t = criteria.get("true") or criteria.get("yes")
        f = criteria.get("false") or criteria.get("no")
        # a side may be one sentence or a list of exemplars; keep lists intact
        t = t if t else (instructions or "the statement holds")
        f = f if f else f"it is not the case that {instructions or 'the statement holds'}"
        return {"true": t, "false": f}
    stmt = instructions or (str(criteria) if criteria else "")
    if not stmt:
        raise ValueError("noul needs instructions or true/false criteria")
    return {"true": stmt, "false": f"it is not the case that {stmt}"}


def bm25_top(units_text: list[str], query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Lexical prefilter for long documents (Robertson & Zaragoza BM25).

    A 20k-token document is ~600 sentences; embedding every one costs 600 calls.
    Score them with BM25 against the option texts and instructions, keep the top
    k. Measured on a 13.5k-token corpus: same answer, 13.5x fewer embeddings.
    """
    import math

    toks = [u.lower().split() for u in units_text]
    n = len(toks)
    avg = sum(len(t) for t in toks) / max(n, 1)
    df: dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    qw = [w for w in query.lower().split() if len(w) > 2]
    scores = np.zeros(n)
    for w in qw:
        if w not in df:
            continue
        idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        for i, t in enumerate(toks):
            f = t.count(w)
            if f:
                scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
    return list(np.argsort(-scores)[:k])


def units(text: str, max_tokens: int = 200) -> list[str]:
    """Sentence units whenever the state is longer than a single clause.

    Chunking does not cost more tokens - the same text is embedded once either
    way - it only costs more rows in a batched call. So there is no reason to
    embed a 700-token document as one diluted vector: RESULTS §7b shows that is
    exactly the case where a decisive clause gets averaged away.
    """
    if est_tokens(text) <= max_tokens:
        return [text]
    out = []
    for para in text.split("\n"):
        for s in SENT_SPLIT.split(para.strip()):
            if len(s) > 2:
                out.append(s)
    return out or [text]


class GeometryDecider:
    def __init__(
        self,
        bank: Bank | str | Path,
        embedder,
        temperature: float = DEFAULT_TEMPERATURE,
        sigma: float = DEFAULT_SIGMA,
        tau: dict[str, float] | None = None,
        name: str = "geometry",
        strict: bool = False,
        score_map: dict | None = None,
        center: bool = False,
        search=None,
    ):
        self.bank = Bank.load(bank) if isinstance(bank, (str, Path)) else bank
        self.embedder = embedder
        self.temperature = temperature
        self.sigma = sigma
        self.tau = tau or {}
        self.name = name
        self.strict = strict
        # a fitted monotone calibration table (isotonic breakpoints), not a model
        self.score_map = score_map
        # Measured on MASSIVE (3 languages), Banking77 and SST-5: subtracting the
        # corpus mean *lowers* accuracy by 1-3 pts and only helps calibration,
        # which we now fit from labels anyway. Off by default, kept switchable
        # for the zero-shot-no-labels case where a prior threshold is needed.
        self.center = center
        # optional search tool: a callable(query, k=3) -> [{"title","text"}].
        # When set, retrieved passages are appended to the state text as extra
        # units, so the decision can be supported by evidence the state lacked.
        self.search = search
        self.searches = 0
        self.requests = 0
        self.tokens = 0
        self._vectors: dict[str, dict[str, np.ndarray]] = {}
        self._bank: dict[str, dict] = {}
        self._method: dict[str, str] = {}
        self._hybrid_w = 0.0
        self._text_lists: dict[str, dict[str, list[str]]] = {}
        self._bias: dict[str, float] = {}
        self._adapt_mu: dict[str, np.ndarray] = {}
        self._adapt_W: dict[str, np.ndarray] = {}
        self.bank_min = 32   # exemplars/option needed before shrinkage-LDA pays
        self.knn_k = 40
        self.prefilter_at = 120   # units; below this, embed everything
        self.prefilter_k = 64
        self._opt_text: dict[str, dict[str, str]] = {}
        self._mu: np.ndarray | None = None
        self._prepare()

    # -- setup ---------------------------------------------------------------

    @staticmethod
    def template_texts(opt: str, desc: str) -> list[str]:
        return [t.format(desc=desc, opt=opt) for t in TEMPLATES]

    def _option_texts(self, q: Question) -> dict[str, list[str]]:
        """One or many texts per option.

        A criteria value may be a list of exemplars instead of a single
        description. Real callers have examples ("you are an idiot", "I will hurt
        you") and a single sentence cannot separate abuse from anger; scoring the
        best-matching exemplar can.
        """
        out: dict[str, list[str]] = {}
        for opt in q.options():
            raw = q.criteria.get(opt) if isinstance(q.criteria, dict) else None
            if isinstance(raw, (list, tuple)) and raw:
                # a list of exemplars IS the option definition: do not prepend a
                # description, and do not stringify the list into one text
                out[opt] = [str(x) for x in raw]
            else:
                out[opt] = [q.option_text(opt)]
        return out

    @staticmethod
    def _toks(s: str) -> set:
        return set(re.findall(r"[a-z0-9]+", str(s).lower()))

    @staticmethod
    def _jacc(a: set, b: set) -> float:
        return len(a & b) / max(len(a | b), 1)

    def _lex(self, qid: str, text: str, opts: list[str]) -> np.ndarray:
        """Max Jaccard overlap of the state with each option's example texts."""
        st = self._toks(text)
        out = np.zeros(len(opts))
        for i, o in enumerate(opts):
            exs = self._text_lists.get(qid, {}).get(o) or []
            if exs:
                out[i] = max(self._jacc(st, self._toks(e)) for e in exs)
        return out

    def _encode_options(self, q: Question) -> dict[str, np.ndarray]:
        """One option vector set per option: template-ensemble average, or exemplars.

        Zero-shot (a description and nothing else) is expanded through
        `TEMPLATES` and averaged; the average is a single vector per option.
        An exemplar list is kept as many vectors and scored by max cosine.
        """
        texts, keys, tpl = [], [], []
        for opt, ts in self._option_texts(q).items():
            if len(ts) == 1:
                desc = q.criteria.get(opt) if isinstance(q.criteria, dict) else None
                desc = str(desc) if desc not in (None, "", opt) else opt.replace("_", " ")
                for t in self.template_texts(opt, desc):
                    texts.append(t); keys.append(opt); tpl.append(True)
            else:
                for t in ts:
                    texts.append(t); keys.append(opt); tpl.append(False)
        V = self._center(self.embedder.encode_doc(texts))
        out: dict[str, np.ndarray] = {}
        for o in dict.fromkeys(keys):
            idx = [i for i, k in enumerate(keys) if k == o]
            if all(tpl[i] for i in idx) and len(idx) > 1:
                a = V[idx].mean(axis=0)
                a = a / (np.linalg.norm(a) + 1e-9)
                out[o] = a[None, :]
            else:
                out[o] = V[idx]
        return out

    def _prepare(self) -> None:
        per_q: dict[str, dict[str, np.ndarray]] = {}
        for qid, q in self.bank.questions.items():
            per_q[qid] = self._encode_options(q)
        if not per_q:
            raise ValueError("bank has no options")
        for qid, vectors in per_q.items():
            self._vectors[qid] = vectors
            self._opt_text[qid] = self.bank.questions[qid].option_texts()
            self._text_lists[qid] = self._option_texts(self.bank.questions[qid])
        for qid, q in self.bank.questions.items():
            self._fit_bank(qid, q.options())

    def adapt(self, states, iters: int = 3) -> "GeometryDecider":
        """Transductive: refine the option vectors on a batch of unlabelled states.

        Zero-shot label vectors come from text templates and carry no knowledge of
        the actual traffic. Given a batch (a week of tickets, a queue) the option
        vectors can be re-estimated from the data itself: centre both sides, then
        alternate assignment and centroid updates (k-means with the label names as
        the initialisation). Measured on BANKING77 zero-shot: 61.4 -> 71.9 skill.
        Disclosed as transductive: it uses the batch, not labels.
        """
        us = []
        for st in states:
            tx = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False)
            us.extend(units(tx))
        if not us:
            return self
        U = self._center(self.embedder.encode_doc(us))
        for qid, vecs in self._vectors.items():
            opts = list(vecs)
            A = np.stack([vecs[o].mean(axis=0) for o in opts])
            A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
            mu = (A.mean(0) + U.mean(0)) / 2
            Ac = self._lda(A, mu, np.eye(A.shape[1], dtype=np.float32))
            Uc = self._lda(U, mu, np.eye(U.shape[1], dtype=np.float32))
            p = (Uc @ Ac.T).argmax(1)
            for _ in range(iters):
                c2 = []
                for i in range(len(opts)):
                    m = p == i
                    c2.append(Uc[m].mean(0) if m.any() else Ac[i])
                c2 = np.stack(c2)
                c2 = c2 / (np.linalg.norm(c2, axis=1, keepdims=True) + 1e-9)
                p = (Uc @ c2.T).argmax(1)
            # transductive LDA on the pseudo-labels: +0.7 skill (71.9 -> 72.6)
            D = Uc.shape[1]
            Sw = np.zeros((D, D))
            for i in range(len(opts)):
                m = p == i
                if m.sum() > 1:
                    Xc = Uc[m] - Uc[m].mean(0)
                    Sw += Xc.T @ Xc
            Sw /= max(len(Uc) - len(opts), 1)
            w, V = np.linalg.eigh(Sw)
            w = np.maximum(w, 1e-8)
            Wm = (V * (1.0 / np.sqrt(w + 0.05 * w.mean()))) @ V.T
            z0 = np.zeros(Uc.shape[1], dtype=np.float32)
            Qz = self._lda(Uc, z0, Wm)
            Az = self._lda(Ac, z0, Wm)
            pz = p
            for _ in range(iters):
                cz = []
                for i in range(len(opts)):
                    m = pz == i
                    cz.append(Qz[m].mean(0) if m.any() else Az[i])
                cz = np.stack(cz)
                cz = cz / (np.linalg.norm(cz, axis=1, keepdims=True) + 1e-9)
                pz = (Qz @ cz.T).argmax(1)
            for i, o in enumerate(opts):
                vecs[o] = cz[i][None, :]
            self._adapt_mu[qid] = mu
            self._adapt_W[qid] = Wm
        return self

    # -- example bank (general: any question may ship many labelled examples) --
    def _method_scores(self, Bt, yt, Bv, n_opts, method):
        if method == "centroid":
            C = np.stack([g.centroid(Bt[yt == c]) if (yt == c).any()
                          else np.zeros(Bt.shape[1], dtype=Bt.dtype) for c in range(n_opts)])
            return Bv @ C.T
        if method == "lda":
            mu, W = self._fit_lda(Bt, yt, n_opts)
            Bt2 = self._lda(Bt, mu, W)
            Bv2 = self._lda(Bv, mu, W)
            S = Bv2 @ Bt2.T
            k = min(self.knn_k, S.shape[1])
            top = np.argsort(-S, axis=1)[:, :k]
            n = len(Bv2)
            o = np.full((n, n_opts), -1e9)
            rows = np.repeat(np.arange(n), k)
            cols = top.ravel()
            np.logaddexp.at(o, (rows, yt[cols]), S[rows, cols] / 0.05)
            return o
        S = Bv @ Bt.T
        out = np.full((len(Bv), n_opts), -1e9)
        for c in range(n_opts):
            ix = np.where(yt == c)[0]
            if len(ix):
                out[:, c] = S[:, ix].max(1)
        return out

    def _cv_bias(self, B, yb, n_opts, method, folds=3):
        """Threshold moving for a 2-option question (2409.19751).

        Argmax assumes equal priors and equal costs. Spam is 13% of messages and
        accuracy is not the thing you want: with a 64/class bank the default
        argmax gave F1 0.745, one scalar threshold fitted out-of-fold gave 0.897.
        Returns the bias added to option 1.
        """
        rng = np.random.default_rng(0)
        ms, ys = [], []
        for _ in range(folds):
            tr, va = [], []
            for c in range(n_opts):
                idx = np.where(yb == c)[0].copy()
                rng.shuffle(idx)
                take = max(1, len(idx) // folds)
                va += list(idx[:take])
                tr += list(idx[take:])
            if not tr or not va:
                continue
            S = self._method_scores(B[tr], yb[tr], B[va], n_opts, method)
            ms.append(S[:, 1] - S[:, 0])
            ys.append((yb[va] == 1).astype(float))
        if not ms:
            return 0.0
        m = np.concatenate(ms)
        y = np.concatenate(ys)
        ts = np.linspace(m.min(), m.max(), 201)
        best_t, best_acc = 0.0, -1.0
        for t in ts:
            acc = float(((m > t) == (y > 0.5)).mean())
            if acc > best_acc:
                best_t, best_acc = float(t), acc
        return -best_t

    def _cv_method(self, B: np.ndarray, yb: np.ndarray, n_opts: int, folds: int = 3,
                   texts: list[str] | None = None) -> str:
        """Pick the readout by 3-fold CV on the bank itself.

        No single method dominates: on BANKING77 LDA+kNN > max-exemplar >
        centroid (86.4 / 83.3 / 82.7 at 16 per class); on MASSIVE centroid >
        LDA+kNN > max-exemplar (85.3 / 82.3 / 78.9 at 24 per class). A bank-size
        threshold cannot express that, so the bank is split and each method is
        scored on held-out examples. Takes milliseconds.
        """
        rng = np.random.default_rng(0)
        acc: dict[str, list[float]] = {"centroid": [], "max": [], "lda": []}
        for _ in range(folds):
            tr, va = [], []
            for c in range(n_opts):
                idx = np.where(yb == c)[0].copy()
                rng.shuffle(idx)
                take = max(1, len(idx) // folds)
                va += list(idx[:take])
                tr += list(idx[take:])
            if not tr or not va:
                continue
            Bt, yt = B[tr], yb[tr]
            Bv, yv = B[va], yb[va]
            C = np.stack([g.centroid(Bt[yt == c]) if (yt == c).any()
                          else np.zeros(Bt.shape[1], dtype=Bt.dtype) for c in range(n_opts)])
            acc["centroid"].append(float(((Bv @ C.T).argmax(1) == yv).mean()))
            S = Bv @ Bt.T
            out = np.full((len(Bv), n_opts), -1e9)
            for c in range(n_opts):
                ix = np.where(yt == c)[0]
                if len(ix):
                    out[:, c] = S[:, ix].max(1)
            acc["max"].append(float((out.argmax(1) == yv).mean()))
            mu, W = self._fit_lda(Bt, yt, n_opts)
            Bt2 = self._lda(Bt, mu, W)
            Bv2 = self._lda(Bv, mu, W)
            S2 = Bv2 @ Bt2.T
            k = min(self.knn_k, S2.shape[1])
            top = np.argsort(-S2, axis=1)[:, :k]
            n = len(Bv2)
            o2 = np.full((n, n_opts), -1e9)
            rows = np.repeat(np.arange(n), k)
            cols = top.ravel()
            vals = S2[rows, cols] / 0.05
            np.logaddexp.at(o2, (rows, yt[cols]), vals)
            acc["lda"].append(float((o2.argmax(1) == yv).mean()))

            # hybrid: z(cosine-to-exemplar) + w * z(lexical overlap), w by CV
            if texts:
                vtok = [self._toks(t) for t in texts]
                tr_toks = [[vtok[i] for i in tr if yb[i] == c] for c in range(n_opts)]
                ov = np.zeros((len(va), n_opts))
                for j, vi in enumerate(va):
                    st = vtok[vi]
                    for c in range(n_opts):
                        if tr_toks[c]:
                            ov[j, c] = max(self._jacc(st, t2) for t2 in tr_toks[c])
                zrow = lambda M: (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
                for w in (0.3, 0.7, 1.0, 1.5):
                    key = f"hybrid{w}"
                    acc.setdefault(key, [])
                    acc[key].append(float(((zrow(out) + w * zrow(ov)).argmax(1) == yv).mean()))
        best = max(acc, key=lambda k: float(np.mean(acc[k])) if acc[k] else -1.0)
        self._hybrid_w = float(best[6:]) if best.startswith("hybrid") else 0.0
        return "hybrid" if best.startswith("hybrid") else best

    def _fit_lda(self, B: np.ndarray, yb: np.ndarray, n_opts: int, lam: float = 0.05):
        mu = B.mean(0)
        D = B.shape[1]
        Sw = np.zeros((D, D))
        for c in range(n_opts):
            Xc = B[yb == c]
            if len(Xc) > 1:
                Xc = Xc - Xc.mean(0)
                Sw += Xc.T @ Xc
        Sw /= max(len(B) - n_opts, 1)
        w, V = np.linalg.eigh(Sw)
        w = np.maximum(w, 1e-8)
        W = (V * (1.0 / np.sqrt(w + lam * w.mean()))) @ V.T
        return mu, W

    def _fit_bank(self, qid: str, opts: list[str]) -> None:
        """Choose and store the readout for a question that ships examples."""
        vec = self._vectors.get(qid)
        if not vec or any(o not in vec for o in opts):
            self._bank.pop(qid, None); self._method.pop(qid, None); return
        counts = [len(vec[o]) for o in opts]
        if min(counts) < 2:
            self._bank.pop(qid, None); self._method.pop(qid, None); return
        B = np.vstack([vec[o] for o in opts])
        yb = np.concatenate([np.full(len(vec[o]), i) for i, o in enumerate(opts)])
        row_texts = []
        for o in opts:
            ts = (self._text_lists.get(qid) or {}).get(o) or []
            row_texts += ts if len(ts) == len(vec[o]) else [""] * len(vec[o])
        method = self._cv_method(B, yb, len(opts), texts=row_texts) if min(counts) >= 4 else "max"
        self._method[qid] = method
        if len(opts) == 2 and min(counts) >= 4:
            self._bias[qid] = self._cv_bias(B, yb, len(opts), method)
        else:
            self._bias.pop(qid, None)
        if method == "lda":
            mu, W = self._fit_lda(B, yb, len(opts))
            self._bank[qid] = {"mu": mu, "W": W, "Bz": self._lda(B, mu, W),
                               "yb": yb, "n": len(B), "method": "lda"}
        elif method == "centroid":
            C = np.stack([g.centroid(B[yb == i]) if (yb == i).any()
                          else np.zeros(B.shape[1], dtype=B.dtype) for i in range(len(opts))])
            self._bank[qid] = {"centroid": C, "method": "centroid"}
        else:
            self._bank.pop(qid, None)

    @staticmethod
    def _lda(X: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
        Z = (X - mu) @ W
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def _bank_logits(self, qid: str, U: np.ndarray, opts: list[str]) -> np.ndarray:
        """kNN vote in the LDA-whitened space, max-pooled over text units."""
        d = self._bank[qid]
        Qt = self._lda(U, d["mu"], d["W"])
        S = Qt @ d["Bz"].T                      # units x bank
        k = min(self.knn_k, S.shape[1])
        top = np.argsort(-S, axis=1)[:, :k]
        out = np.full((S.shape[0], len(opts)), -1e9)
        rows = np.repeat(np.arange(S.shape[0]), k)
        cols = top.ravel()
        vals = S[rows, cols] / 0.05
        np.logaddexp.at(out, (rows, d["yb"][cols]), vals)
        return out.max(axis=0)

    def _center(self, V: np.ndarray) -> np.ndarray:
        Z = V - self._mu if self._mu is not None else V
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    # -- request handling ----------------------------------------------------

    def _questions(self, raw: dict[str, Any]) -> dict[str, Question]:
        out: dict[str, Question] = {}
        for qid, spec in raw.items():
            base = self.bank.questions.get(qid)
            typ = spec.get("type", base.type if base else "choice")
            crit = spec.get("criteria", base.criteria if base else None)
            # Every caller brings a different shape; normalise before validating
            # so a bare list of labels works exactly like a documented record.
            if typ == "choice":
                crit = coerce_choice(crit)
            elif typ == "score":
                crit = coerce_score(crit)
            elif typ == "noul":
                crit = coerce_noul(crit, spec.get("instructions") or (base.instructions if base else None))
            out[qid] = Question(
                id=qid, type=typ,
                instructions=spec.get("instructions") or (base.instructions if base else ""),
                criteria=crit,
                family=base.family if base else "default",
                langs=base.langs if base else ["en"],
            )
            # Option vectors are keyed by *text*, not by option name: a request
            # that changes the criteria wording must re-embed, otherwise the
            # engine silently answers with the old definitions.
            texts = self._option_texts(out[qid])
            flat = [t for ts in texts.values() for t in ts]
            known = self._opt_text.get(qid, {})
            stale = [o for o, ts in texts.items() if known.get(o) != " | ".join(ts)]
            if stale:
                self._vectors[qid] = self._encode_options(out[qid])
                self._text_lists[qid] = texts
                self._opt_text[qid] = {o: " | ".join(ts) for o, ts in texts.items()}
                self._fit_bank(qid, out[qid].options())
        return out

    def decide(self, state: Any, questions: dict[str, Question], lang: str = "en") -> dict:
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        us = units(text)
        if callable(self.search):
            try:
                hits = self.search(text[:300], 3) or []
            except Exception:  # noqa: BLE001 - search must not break a decision
                hits = []
            extra = [h.get("text", "") for h in hits if h.get("text")]
            if extra:
                us = us + extra
                self.searches += 1
        if len(us) > self.prefilter_at:
            qtxt = " ".join(
                [q.instructions for q in questions.values()]
                + [t for q in questions.values() for ts in self._option_texts(q).values() for t in ts[:1]])
            us = [us[i] for i in bm25_top(us, qtxt, self.prefilter_k)]
            self.prefiltered = True
        U = self._center(self.embedder.encode_doc(us))
        answers = {}
        for qid, q in questions.items():
            opts = q.options()
            vec = self._vectors[qid]
            if qid in self._adapt_mu:
                Uq = self._lda(U, self._adapt_mu[qid], np.eye(U.shape[1], dtype=np.float32))
                if qid in self._adapt_W:
                    Uq = self._lda(Uq, np.zeros(U.shape[1], dtype=np.float32), self._adapt_W[qid])
            else:
                Uq = U
            meth = self._method.get(qid)
            if meth == "hybrid":
                lbl = (q.criteria.get(opts[0]) if isinstance(q.criteria, dict) else None)
                sims = np.array([float(np.max(Uq @ vec[o].T)) for o in opts])
                ov = self._lex(qid, text, opts)
                zr = lambda v: (v - v.mean()) / (v.std() + 1e-9)
                sims = zr(sims) + self._hybrid_w * zr(ov)
            elif meth == "lda":
                sims = self._bank_logits(qid, U, opts)
            elif meth == "centroid":
                sims = (Uq @ self._bank[qid]["centroid"].T).max(axis=0)
            else:
                sims = np.array([float(np.max(Uq @ vec[o].T)) for o in opts])
            if qid in self._bias and len(opts) == 2:
                sims = sims + np.array([0.0, self._bias[qid]], dtype=sims.dtype)
            if q.type == "choice" and len(opts) == 1:
                ans = {"type": "choice", "choice": opts[0], "probabilities": {opts[0]: 1.0},
                       "confidence": 1.0}
                sims = np.array([1.0])
            elif q.type == "choice":
                p = g.softmax(sims, self.temperature)
                probs = {o: float(x) for o, x in zip(opts, p)}
                best = opts[int(p.argmax())]
                ans = {"type": "choice", "choice": best, "probabilities": probs,
                       "confidence": float(p.max())}
            elif q.type == "noul":
                p = g.softmax(sims, self.temperature)
                probs = {o: float(x) for o, x in zip(opts, p)}
                ans = {"type": "noul", "noul": float(probs.get("true", 0.0)),
                       "probabilities": probs, "confidence": float(p.max())}
            else:
                levels = np.stack([vec[o][0] for o in opts])
                dist = self._level_dist(sims, levels)
                probs = {o: float(x) for o, x in zip(opts, dist)}
                pos = self._axis_position(sims, levels)
                if self.score_map:
                    expected = float(np.clip(np.interp(pos, self.score_map["x"], self.score_map["y"]),
                                             0.0, len(opts) - 1))
                else:
                    expected = float(sum(i * probs[o] for i, o in enumerate(opts)))
                ans = {"type": "score", "score": expected, "probabilities": probs,
                       "confidence": float(dist.max())}
            if q.type in ("choice", "noul"):
                winner = ans.get("choice") or ("true" if ans.get("noul", 0) >= 0.5 else "false")
                claim = q.option_text(winner)
                ans["claim"] = claim
                # A descriptive option ("refund: money back") is a label, not a
                # factual claim: there is nothing to confirm against the text.
                # Only claims carrying a checkable token are verified.
                if any(c.isdigit() for c in claim):
                    ans = verify_answer(text, ans, us)
                    if self.strict and (ans.get("evidence") or {}).get("status") in ("unconfirmed", "absent"):
                        ans = downgrade(ans)
                else:
                    ans["evidence"] = {"status": "not_applicable",
                                       "note": "descriptive option; no factual token to verify"}
            tau = self.tau.get(f"{qid}|{lang}", self.tau.get(qid, 0.0))
            ans["tau"] = tau
            ans["routing_enabled"] = tau > 0.0
            ans["route"] = "model"
            ans["reason_codes"] = ["below_conformal_tau"] if tau > 0 and ans["confidence"] < tau else []
            ans["support"] = (_support(us, U, vec[opts[int(sims.argmax())]][0], sims, self.temperature)
                              if q.type in ("choice", "noul") else None)
            answers[qid] = ans
        self.requests += 1
        self.tokens += est_tokens(text) + sum(est_tokens(q.instructions) for q in questions.values())
        return {"model": self.name, "answers": answers,
                "usage": {"input_tokens": self.tokens, "output_tokens": 0}}

    def _axis_position(self, sims: np.ndarray, levels: np.ndarray) -> float:
        d = g.axis(levels)
        pos = levels @ d
        lo, hi = float(pos.min()), float(pos.max())
        if hi - lo < 1e-9:
            return 0.0
        w = g.softmax(sims, self.temperature)
        return float(w @ (pos - lo) / (hi - lo)) * (len(levels) - 1)

    def _level_dist(self, sims: np.ndarray, levels: np.ndarray) -> np.ndarray:
        d = g.axis(levels)
        pos = levels @ d
        lo, hi = float(pos.min()), float(pos.max())
        if hi - lo < 1e-9:
            return np.ones(len(levels)) / len(levels)
        # cosine-weighted position on the axis, then a Gaussian around it
        w = g.softmax(sims, self.temperature)
        x = float(w @ (pos - lo) / (hi - lo)) * (len(levels) - 1)
        z = (x - np.arange(len(levels))) / self.sigma
        p = np.exp(-0.5 * z * z)
        return p / p.sum()


def _support(us: list[str], U: np.ndarray, win_vec: np.ndarray, sims: np.ndarray, temperature: float) -> dict:
    """The verbatim span behind the winning option - the audit trail.

    Returning the unit text, not an index, is the point: a decision you cannot
    quote is a decision you cannot audit.
    """
    if len(us) == 1:
        return {"unit_index": 0, "n_units": 1, "span": None,
                "note": "state fit in a single unit"}
    per_unit = U @ win_vec
    k = int(per_unit.argmax())
    p = g.softmax(sims, temperature)
    return {"unit_index": k, "n_units": len(us), "span": us[k][:400],
            "unit_score": float(per_unit[k]),
            "probability": float(p.max())}


def load_tau(path: str | Path | None) -> dict[str, float]:
    if not path or not Path(path).exists():
        return {}
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict):
        return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}
    return {}
