"""Jev 1.14 client over OpenRouter's /v1/decisions.

Verified by probe on 2026-12-16:

  POST https://openrouter.ai/api/v1/decisions
  {"model":"typesafe/jev-1.14", "state": "...", "questions": {...}}

  - `questions[k].criteria` MUST be a record (object), not an array.
    Sending an array returns: "expected record, received array" at
    path ["questions", k, "criteria"].
  - Jev cannot be called on /chat/completions:
    "typesafe/jev-1.14 is a decisions model ... use /api/v1/decisions".
  - Two endpoints exist for the model; both are currently filtered by the
    workspace guardrail ("model-ignored-by-guardrail"). Enable the model at
    https://openrouter.ai/workspaces/default/guardrails, then this runs.

The point of this file is the head-to-head: identical states, identical
questions, one number per language, paired bootstrap CI.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np

BASE = os.environ.get("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
MODEL = os.environ.get("JEV_MODEL", "typesafe/jev-1.14")


@dataclass
class JevAnswer:
    qid: str
    kind: str
    probabilities: dict[str, float]
    choice: str | None = None
    score: float | None = None
    noul: float | None = None


class JevBlocked(RuntimeError):
    """Raised when the workspace guardrail filters the model."""


def _post(payload: dict, timeout: float = 120.0, attempts: int = 3) -> dict:
    import httpx

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY")
    last = ""
    for i in range(attempts):
        r = httpx.post(
            f"{BASE}/decisions",
            json=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=timeout,
        )
        if r.status_code == 200:
            return r.json()
        body = r.text[:600]
        if "guardrail" in body:
            raise JevBlocked(
                "model filtered by workspace guardrail. Enable "
                f"{payload.get('model')} at "
                "https://openrouter.ai/workspaces/default/guardrails"
            )
        if r.status_code in (429, 500, 502, 503, 504) and i + 1 < attempts:
            time.sleep(2.0 * (i + 1))
            last = body
            continue
        raise RuntimeError(f"decisions API {r.status_code}: {body}")
    raise RuntimeError(f"decisions API failed after retries: {last}")


def ask(state: str, questions: dict[str, dict], model: str = MODEL) -> dict:
    """One state, many questions. Returns the raw response."""
    return _post({"model": model, "state": state, "questions": questions})


def ask_choice(state: str, instructions: str, criteria: dict[str, str], model: str = MODEL) -> JevAnswer:
    """`criteria` is a record: option -> short description."""
    res = ask(state, {"answer": {"type": "choice", "instructions": instructions, "criteria": criteria}}, model)
    ans = res.get("answers", res.get("data", {})).get("answer", res)
    probs = _probs(ans)
    return JevAnswer("answer", "choice", probs, choice=_argmax(probs))


def ask_noul(state: str, instructions: str, model: str = MODEL) -> JevAnswer:
    res = ask(state, {"answer": {"type": "noul", "instructions": instructions}}, model)
    ans = res.get("answers", res.get("data", {})).get("answer", res)
    probs = _probs(ans)
    p_yes = ans.get("noul", probs.get("true", probs.get("yes")))
    return JevAnswer("answer", "noul", probs, noul=float(p_yes) if p_yes is not None else None)


def ask_score(state: str, instructions: str, criteria: dict[str, str], model: str = MODEL) -> JevAnswer:
    """`criteria` maps level -> description, e.g. {"1": "routine", ...}."""
    res = ask(state, {"answer": {"type": "score", "instructions": instructions, "criteria": criteria}}, model)
    ans = res.get("answers", res.get("data", {})).get("answer", res)
    probs = _probs(ans)
    sc = ans.get("score")
    if sc is None and probs:
        levels = sorted(probs, key=lambda x: float(x))
        sc = float(sum(float(k) * v for k, v in probs.items()))
    return JevAnswer("answer", "score", probs, score=float(sc) if sc is not None else None)


def _probs(ans: dict) -> dict[str, float]:
    p = ans.get("probabilities") or ans.get("probability") or {}
    if isinstance(p, dict):
        return {str(k): float(v) for k, v in p.items()}
    return {}


def _argmax(p: dict[str, float]) -> str | None:
    return max(p, key=p.get) if p else None


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in accuracy between two paired predictors, with a 95% CI.

    Pairing matters: both models saw the same items, so resampling items (not
    independent samples) is the correct null. Returns (diff, lo, hi).
    """
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


if __name__ == "__main__":
    q = {"intent": {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"billing": "payments and invoices", "refund": "money back",
                                 "shipping": "deliveries", "technical": "app bugs"}}}
    try:
        print(json.dumps(ask("I was charged twice and want my money back.", q), indent=2)[:1200])
    except JevBlocked as e:
        print(f"BLOCKED: {e}")
