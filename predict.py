"""Single implementation of "decide on one state", shared by eval and serve."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from bank import Bank, Question
from embedder import Embedder
from field import FieldPooler, FieldState
from head import Model


class FieldCache:
    """Caches FieldStates so a state is encoded once per (instruction)."""

    def __init__(self, pooler: FieldPooler, embedder: Embedder, bank: Bank, instr_cond: bool = False):
        self.pooler = pooler
        self.embedder = embedder
        self.bank = bank
        self.instr_cond = instr_cond
        self._d: dict[tuple, FieldState] = {}
        self._qv: dict[str, np.ndarray] = {}

    def qvec(self, q: Question) -> np.ndarray:
        if q.id not in self._qv:
            self._qv[q.id] = self.embedder.encode_query([q.instructions])[0]
        return self._qv[q.id]

    def get(self, state: dict, q: Question) -> FieldState:
        key = (state["id"], self.bank.instruction_for(q) if self.instr_cond else None)
        if key not in self._d:
            self._d[key] = self.pooler.build(
                state["text"],
                lang=state.get("lang", "en"),
                instruction=key[1] if self.instr_cond else None,
            )
        return self._d[key]


def predict_state(
    model: Model,
    state: dict,
    bank: Bank,
    embedder: Embedder,
    pooler: FieldPooler,
    cache: FieldCache | None = None,
    only: Iterable[str] | None = None,
) -> dict[str, dict]:
    cache = cache or FieldCache(pooler, embedder, bank)
    lang = state.get("lang", "en")
    out: dict[str, dict] = {}
    for q in bank:
        if only and q.id not in only:
            continue
        fs = cache.get(state, q)
        qv = cache.qvec(q)
        s_vec, stats = pooler.represent(fs, qv)
        ans = model.predict(s_vec, stats, qv, q, lang=lang)
        ans["group"] = model.group(q, lang)
        out[q.id] = ans
    return out


def probs_vector(ans: dict, q: Question) -> np.ndarray:
    return np.array([ans["probabilities"][o] for o in q.options()], dtype=np.float64)


def predict_all(model, states, bank, embedder, pooler, instr_cond: bool = False):
    cache = FieldCache(pooler, embedder, bank, instr_cond=instr_cond)
    rows = []
    for st in states:
        answers = predict_state(model, st, bank, embedder, pooler, cache)
        for qid, ans in answers.items():
            q = bank[qid]
            rows.append(
                {
                    "state_id": st["id"],
                    "group": st.get("group", st["id"]),
                    "lang": st.get("lang", "en"),
                    "qid": qid,
                    "type": q.type,
                    "answer": ans,
                    "probs": probs_vector(ans, q).tolist(),
                    "options": q.options(),
                    "confidence": ans["confidence"],
                }
            )
    return rows
