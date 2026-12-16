"""Label a corpus with a teacher, in the teacher's own wire format.

Two hosted teachers speak the same primitive vocabulary we do (choice / noul /
score), which is the whole reason this module is 200 lines and not a project:

  decoice  POST {base}/v1/decisions   {"model","state","questions"}
           model: decoice-1.0.0, price $0.042/Mtok input, output free
  jev      POST {base}/v1/systemone   {"model","state","questions"}
           model: jev-latest / jev-1.14.0, price $42/Btok (= $0.042/Mtok)

Both return ``answers`` keyed by question id. We only keep probabilities, never
the choice: a teacher's *distribution* is what lets the head fit soft targets and
what allows temperature scaling at all (1706.04599).

``--teacher mock`` reuses the synthetic gold file, so the pipeline is runnable
with zero API access.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from bank import Bank, Question, read_jsonl, write_jsonl

DECOICE_DEFAULT = "https://api.decoice.com/v1"
JEV_DEFAULT = "https://api.typesafe.ai/v1"


# ---------------------------------------------------------------------------
# teacher clients
# ---------------------------------------------------------------------------


class Teacher:
    name = "base"
    model = "unknown"

    def decide(self, state_text: str, questions: dict[str, Question]) -> dict[str, dict]:
        raise NotImplementedError

    # request body shared by both hosted APIs
    @staticmethod
    def body(model: str, state_text: str, questions: dict[str, Question]) -> dict:
        return {
            "model": model,
            "state": state_text,
            "questions": {
                qid: {"type": q.type, "instructions": q.instructions, "criteria": q.criteria}
                for qid, q in questions.items()
            },
        }


class HttpTeacher(Teacher):
    path = "/decisions"

    def __init__(self, base_url: str, model: str, api_key_env: str, timeout: float = 120.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retries = retries

    def decide(self, state_text: str, questions: dict[str, Question]) -> dict[str, dict]:
        import httpx

        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        url = self.base_url + self.path
        last = None
        for attempt in range(self.retries):
            try:
                r = httpx.post(
                    url,
                    json=self.body(self.model, state_text, questions),
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    timeout=self.timeout,
                )
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("retry-after", 2 ** attempt)))
                    continue
                if r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"{self.name} {r.status_code}: {r.text[:300]}")
                return r.json().get("answers", {})
            except Exception as e:  # noqa: BLE001 - retried below
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{self.name} failed after {self.retries} attempts: {last}")


class DecoiceTeacher(HttpTeacher):
    name = "devoice"

    def __init__(self, base_url: str = DECOICE_DEFAULT, model: str = "devoice-1.0.0",
                 api_key_env: str = "DECOICE_API_KEY", **kw):
        super().__init__(base_url, model, api_key_env, **kw)


class JevTeacher(HttpTeacher):
    name = "jev"

    def __init__(self, base_url: str = JEV_DEFAULT, model: str = "jev-latest",
                 api_key_env: str = "TYPESAFE_API_KEY", **kw):
        super().__init__(base_url, model, api_key_env, **kw)


class MockTeacher(Teacher):
    """Reads the synthetic gold file. Plumbing only."""

    name = "mock"
    model = "gold"

    def __init__(self, gold_path: str | Path):
        self.gold = {}
        for d in read_jsonl(gold_path):
            self.gold[(d["state_id"], d["qid"])] = d["target"]

    def decide(self, state_text: str, questions: dict[str, Question], state_id: str | None = None):
        out = {}
        for qid in questions:
            t = self.gold.get((state_id, qid))
            if t is None:
                continue
            out[qid] = {"probabilities": dict(zip(questions[qid].options(), t))}
        return out


# ---------------------------------------------------------------------------
# normalisation: teacher answer -> distribution in OUR option order
# ---------------------------------------------------------------------------


def to_target(q: Question, ans: dict[str, Any], eps: float = 1e-3) -> list[float]:
    """Map whatever the teacher returned onto ``q.options()``.

    Handles both the full-distribution reply and the terse one (``{"noul":0.94}``
    / ``{"score":1.03}``), because the System One docs show the terse form.
    """
    probs = ans.get("probabilities")
    vec = []
    if probs:
        vec = [float(probs.get(o, 0.0)) for o in q.options()]
    elif "noul" in ans:
        p = float(ans["noul"])
        vec = [1.0 - p, p] if q.type == "noul" else [1.0 - p, p]
    elif "choice" in ans:
        vec = [1.0 if o == ans["choice"] else 0.0 for o in q.options()]
    elif "score" in ans:
        # expected level: rebuild a peaked distribution around it
        s = float(ans["score"])
        K = len(q.options())
        vec = [max(0.0, 1.0 - abs(i - s) / max(1, K)) for i in range(K)]
    if len(vec) != len(q.options()):
        vec = [1.0 / len(q.options())] * len(q.options())
    total = sum(vec)
    vec = [v / total for v in vec] if total > 0 else [1.0 / len(vec)] * len(vec)
    K = len(vec)
    return [(1 - eps) * v + eps / K for v in vec]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="runs/mock/states.jsonl")
    ap.add_argument("--bank", default="runs/mock/bank.json")
    ap.add_argument("--out", default="runs/mock/targets.jsonl")
    ap.add_argument("--teacher", choices=["mock", "devoice", "jev"], default="mock")
    ap.add_argument("--gold", default=None, help="for --teacher mock")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    states_path = Path(args.states)
    bank = Bank.load(args.bank)
    states = read_jsonl(states_path)
    if args.limit:
        states = states[: args.limit]

    if args.teacher == "mock":
        teacher: Teacher = MockTeacher(args.gold or states_path.parent / "gold.jsonl")
    elif args.teacher == "devoice":
        teacher = DecoiceTeacher(args.base_url or DECOICE_DEFAULT, args.model or "devoice-1.0.0")
    else:
        teacher = JevTeacher(args.base_url or JEV_DEFAULT, args.model or "jev-latest")

    rows = []
    misses = 0
    for st in states:
        try:
            if isinstance(teacher, MockTeacher):
                answers = teacher.decide(st["text"], bank.questions, state_id=st["id"])
            else:
                answers = teacher.decide(st["text"], bank.questions)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {st['id']}: {e}")
            misses += 1
            continue
        for qid, ans in answers.items():
            q = bank[qid]
            rows.append(
                {
                    "state_id": st["id"],
                    "qid": qid,
                    "lang": st.get("lang", "en"),
                    "target": to_target(q, ans),
                    "source": f"{teacher.name}:{teacher.model}",
                    "options": q.options(),
                }
            )
        if args.sleep:
            time.sleep(args.sleep)

    n = write_jsonl(args.out, rows)
    print(f"wrote {n} targets from {teacher.name} ({misses} state failures) -> {args.out}")


if __name__ == "__main__":
    main()
