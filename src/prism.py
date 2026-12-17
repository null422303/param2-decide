"""Sarvam Prism client (Decisions API, POST /v2/systemone).

Verified 2026-12-16 against docs.sarvam.ai:

  * auth header is `api-subscription-key`, not Bearer
  * `choice` criteria is an object {option_id: description}
  * `score` criteria is an ARRAY, lowest first (an object returns 422)
  * probabilities sum to 1 per question, and the state is counted once per
    request however many questions are asked
  * ~0.55 s per call, ~95 tokens for a 2-question, 4-option request

Prism is the reference to beat. Everything here exists so the comparison runs on
identical items, with no prompt advantage either way.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

BASE = os.environ.get("SARVAM_BASE", "https://api.sarvam.ai")
MODEL = os.environ.get("PRISM_MODEL", "sarvam-prism")


@dataclass
class Answer:
    kind: str
    probabilities: dict[str, float]
    choice: str | None = None
    noul: float | None = None
    score: float | None = None
    confidence: float = 0.0
    input_tokens: int = 0


_lock = threading.Lock()
_calls = {"n": 0, "tokens": 0, "hits": 0}
_CACHE_PATH = Path("cache/prism.jsonl")
_cache: dict[str, dict] = {}


def _load_cache() -> None:
    if not _CACHE_PATH.exists():
        return
    for line in _CACHE_PATH.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            _cache[row["k"]] = row["v"]
        except Exception:  # noqa: BLE001 - a corrupt line must not kill the run
            continue


def _key(state: str, instructions: str, criteria: dict, model: str) -> str:
    h = hashlib.sha256()
    h.update(f"{model}|{instructions}|{json.dumps(criteria, sort_keys=True)}|{state}".encode())
    return h.hexdigest()


load_done = False


def _post(payload: dict, timeout: float = 90.0, attempts: int = 5) -> dict:
    import httpx

    key = os.environ.get("SARVAM_API_KEY", "")
    if not key:
        raise SystemExit("set SARVAM_API_KEY")
    last = ""
    for i in range(attempts):
        try:
            r = httpx.post(f"{BASE}/v2/systemone", json=payload,
                           headers={"api-subscription-key": key,
                                    "Content-Type": "application/json"},
                           timeout=timeout)
        except Exception as e:  # noqa: BLE001 - network flake
            last = str(e)
            time.sleep(1.5 * (i + 1))
            continue
        if r.status_code == 200:
            d = r.json()
            with _lock:
                _calls["n"] += 1
                _calls["tokens"] += int(d.get("usage", {}).get("input_tokens", 0))
            return d
        last = f"{r.status_code}: {r.text[:300]}"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(1.5 * 2**i)
            continue
        raise RuntimeError(f"systemone {r.status_code}: {r.text[:400]}")
    raise RuntimeError(f"systemone failed after retries: {last}")


def stats() -> dict:
    with _lock:
        return dict(_calls)


def ask(state: str, questions: dict, model: str = MODEL) -> dict:
    return _post({"model": model, "state": state, "questions": questions})


def choice(state: str, instructions: str, criteria: dict[str, str], model: str = MODEL) -> Answer:
    global load_done
    if not load_done:
        with _lock:
            if not load_done:
                _load_cache()
                load_done = True
    k = _key(state, instructions, criteria, model)
    hit = _cache.get(k)
    if hit is not None:
        with _lock:
            _calls["hits"] += 1
        return Answer("choice", hit["probabilities"], choice=hit.get("choice"),
                      confidence=hit.get("confidence", 0.0))
    res = ask(state, {"q": {"type": "choice", "instructions": instructions,
                            "criteria": criteria}}, model)
    a = res["answers"]["q"]
    ans = Answer("choice", {o: float(v) for o, v in a["probabilities"].items()},
                 choice=a.get("choice"), confidence=float(a.get("confidence", 0.0)))
    with _lock:
        _cache[k] = {"probabilities": ans.probabilities, "choice": ans.choice,
                     "confidence": ans.confidence}
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": _cache[k]}) + "\n")
    return ans


def batch_choice(items: list[tuple[str, dict[str, str]]], instructions: str,
                 workers: int = 8, model: str = MODEL) -> list[dict | None]:
    """Run many (state, criteria) pairs concurrently, preserving order.

    Returns None for any item that failed after retries - a benchmark must not
    silently drop failures, so the caller counts them.
    """
    out: list[dict | None] = [None] * len(items)

    def work(i: int, state: str, crit: dict[str, str]):
        try:
            a = choice(state, instructions, crit, model)
            return i, {"choice": a.choice, "probabilities": a.probabilities,
                       "confidence": a.confidence}
        except Exception as e:  # noqa: BLE001
            return i, {"error": str(e)[:200]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, i, s, c) for i, (s, c) in enumerate(items)]
        for f in as_completed(futs):
            i, v = f.result()
            out[i] = v
    return out


if __name__ == "__main__":
    a = choice("I was charged twice and I want my money back.",
               "Which team should handle this?",
               {"billing": "payments and invoices", "refund": "money back",
                "shipping": "deliveries", "technical": "app bugs"})
    print(a)
    print(stats())
