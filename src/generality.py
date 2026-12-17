"""Does it survive the general case, not just the benchmark?

Real callers send: bare label lists, 200+ options, ten-level rubrics, empty
states, 30k-token documents, JSON objects, Devanagari, Bengali, Hinglish, and
emoji. Each of these has broken something at some point in this project, so each
gets a test rather than a promise.

    PARAM_API_KEY=... python3 generality.py
"""

from __future__ import annotations

import json
import sys

import numpy as np

from bank import Bank, Question
from embedder import EmbedderConfig, HttpEmbedder, VectorCache
from engine import GeometryDecider

FAILS: list[str] = []
CONFIG = "configs/bharatgen.toml"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def sanity(ans: dict) -> bool:
    t = ans.get("type")
    if t == "choice":
        p = ans.get("probabilities", {})
        return ans.get("choice") in p and abs(sum(p.values()) - 1) < 1e-6
    if t == "noul":
        p = ans.get("probabilities", {})
        return abs(sum(p.values()) - 1) < 1e-6 and 0.0 <= ans.get("noul", -1) <= 1.0
    if t == "score":
        p = ans.get("probabilities", {})
        return abs(sum(p.values()) - 1) < 1e-6 and 0.0 <= ans.get("score", -1) <= len(p) - 1
    return False


def main() -> None:
    emb = HttpEmbedder(EmbedderConfig.from_toml(CONFIG), VectorCache("cache/vectors.sqlite"))
    warm = Bank(questions={"w": Question(id="w", type="choice", instructions="?",
                                         criteria={"a": "a", "b": "b"})})
    dec = GeometryDecider(warm, emb)

    print("== option-set shapes ==")
    for label, spec in [
        ("bare label list", {"type": "choice", "criteria": ["billing", "refund", "shipping"]}),
        ("record with nulls", {"type": "choice", "criteria": {"billing": None, "refund": ""}}),
        ("object list", {"type": "choice", "criteria": [{"id": "a"}, {"id": "b", "description": "bee"}]}),
    ]:
        qs = dec._questions({"q": spec})
        a = dec.decide("I want my money back", qs)["answers"]["q"]
        check(label, sanity(a), f"choice={a['choice']}")

    many = {f"intent_{i}": f"a request about topic number {i}" for i in range(255)}
    qs = dec._questions({"q": {"type": "choice", "criteria": many}})
    a = dec.decide("topic number 42 please", qs)["answers"]["q"]
    check("255 options (hosted maximum)", sanity(a), f"choice={a['choice']}")

    qs = dec._questions({"q": {"type": "score", "criteria": [f"level {i}" for i in range(10)]}})
    a = dec.decide("this is level eight", qs)["answers"]["q"]
    check("10 score levels", sanity(a), f"score={a['score']:.2f}")

    qs = dec._questions({"q": {"type": "score", "criteria": {"10": "high", "1": "low", "5": "mid"}}})
    check("score record re-ordered by level", qs["q"].criteria == ["low", "mid", "high"],
          str(qs["q"].criteria))

    print("\n== state shapes ==")
    qs = dec._questions({"q": {"type": "choice", "criteria": ["billing", "technical"]}})
    for label, state in [
        ("empty state", ""),
        ("whitespace only", "   \n\t "),
        ("emoji + unicode", "😤 charged twice, refund now!! 🔥"),
        ("JSON object state", {"ticket": "charged twice", "plan": "pro"}),
        ("JSON string state", '{"ticket": "charged twice"}'),
    ]:
        a = dec.decide(state, qs)["answers"]["q"]
        check(label, sanity(a), f"choice={a['choice']}")

    print("\n== languages ==")
    for label, state in [
        ("Hindi", "मुझे दो बार पैसे कट गए, रिफंड चाहिए।"),
        ("Bengali", "আমার দুবার টাকা কাটা হয়েছে, রিফান্ড চাই।"),
        ("Hinglish", "bhai mera paisa do baar kat gaya, refund chahiye"),
        ("Tamil", "என் பணம் இரண்டு முறை பிடிக்கப்பட்டது, திரும்ப வேண்டும்"),
    ]:
        qs = dec._questions({"q": {"type": "choice",
                                   "criteria": {"billing": "payments", "refund": "money back",
                                                "technical": "app bugs"}}})
        a = dec.decide(state, qs)["answers"]["q"]
        check(label, sanity(a) and a["choice"] == "refund", f"choice={a['choice']}")

    print("\n== long input (30k tokens) ==")
    filler = "\n".join(f"Section {i}: general background about irrigation and soil." for i in range(1400))
    doc = filler + "\nClause 7.1: The assistance payable to each beneficiary is Rs 47,500."
    qs = dec._questions({"q": {"type": "choice",
                               "criteria": {"a": "the assistance is Rs 47,500",
                                            "b": "the assistance is Rs 12,300"}}})
    a = dec.decide(doc, qs)["answers"]["q"]
    check("30k-token document", sanity(a) and a["choice"] == "a",
          f"choice={a['choice']} units={a['support']['n_units']}")
    ev = (a.get("evidence") or {}).get("status")
    check("long-doc audit span returned", ev == "confirmed" or bool(a["support"].get("span")),
          f"evidence={ev}")

    print("\n== abuse ==")
    try:
        dec._questions({"q": {"type": "choice", "criteria": {"solo": "only one"}}})
        check("single option handled", True, "accepted 1 option")
    except Exception as e:  # noqa: BLE001
        check("single option handled", False, str(e)[:60])
    try:
        dec._questions({"q": {"type": "choice", "criteria": None}})
        check("missing criteria rejected", False, "should have raised")
    except Exception:  # noqa: BLE001
        check("missing criteria rejected", True)
    try:
        dec._questions({"q": {"type": "wat", "criteria": ["a", "b"]}})
        check("unknown type rejected", False, "should have raised")
    except Exception:  # noqa: BLE001
        check("unknown type rejected", True)

    print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all general-case checks passed'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
