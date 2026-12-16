"""Typed questions: the schema both our model and the teacher speak.

Mirrors Decoice 1.0.0 / TypeSafe Sytem One primitives:

    choice  pick one of named options        -> {choice, probabilities, confidence}
    noul    is the statement true?           -> {noul: p(yes)}
    score   position on an ordered rubric    -> {score: expected level, probabilities}

Differences from the hosted schemas, both additive and ignored by them:
  * ``family``  groups questions that share an instruction (2306.04590 says error
                varies by region; the family is the region we calibrate over).
  * ``langs``   which languages this question is asked in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

PRIMITIVES = ("choice", "noul", "score")


@dataclass
class Question:
    id: str
    type: str
    instructions: str
    criteria: Any = None
    family: str = "default"
    langs: list[str] = field(default_factory=lambda: ["en"])

    def __post_init__(self):
        if self.type not in PRIMITIVES:
            raise ValueError(f"question {self.id!r}: unknown primitive {self.type!r}")
        if self.type == "choice":
            # 1 option is a degenerate but legal question (Clef accepts 1-255);
            # the engine answers it with probability 1.0
            if not isinstance(self.criteria, dict) or len(self.criteria) < 1:
                raise ValueError(f"question {self.id!r}: choice needs >=1 criteria")
        elif self.type == "noul":
            if self.criteria is None:
                self.criteria = {"true": "the statement is true", "false": "it is false"}
            if set(self.criteria) != {"true", "false"}:
                raise ValueError(f"question {self.id!r}: noul criteria must be true/false")
        elif self.type == "score":
            if not isinstance(self.criteria, list) or len(self.criteria) < 2:
                raise ValueError(f"question {self.id!r}: score needs ordered levels")

    # -- option handling -----------------------------------------------------

    def options(self) -> list[str]:
        """Option keys, in canonical order."""
        if self.type == "choice":
            return list(self.criteria)
        if self.type == "noul":
            return ["false", "true"]
        return [f"L{i}" for i in range(len(self.criteria))]

    def option_text(self, opt: str) -> str:
        """What gets embedded for this option.

        The criteria description, not the key: 'billing' carries nothing, while
        'payments, charges and refunds' carries the decision boundary.
        """
        if self.type == "choice":
            return f"{opt}: {self.criteria[opt]}"
        if self.type == "noul":
            return f"{opt}: {self.criteria[opt]}"
        i = self.options().index(opt)
        level = self.criteria[i]
        return f"level {i + 1}: {level}" if isinstance(level, str) else f"level {i + 1}: {level}"

    def option_texts(self) -> dict[str, str]:
        return {o: self.option_text(o) for o in self.options()}


@dataclass
class Bank:
    questions: dict[str, Question]
    instruction_bank: dict[str, str] = field(default_factory=dict)

    def __iter__(self) -> Iterable[Question]:
        return iter(self.questions.values())

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, qid: str) -> Question:
        return self.questions[qid]

    def instruction_for(self, q: Question) -> str:
        """Instruction fed to the embedder.

        2608.29899 keeps the frozen encoder frozen and puts task-specificity in
        the instruction. BharatGen found a task-*family* instruction beat
        per-task instructions on held-out data, so that is the default: family
        first, then the raw question, then a neutral fallback.
        """
        return (
            self.instruction_bank.get(q.family)
            or self.instruction_bank.get(q.type)
            or q.instructions
        )

    def by_type(self) -> dict[str, list[Question]]:
        out: dict[str, list[Question]] = {p: [] for p in PRIMITIVES}
        for q in self:
            out[q.type].append(q)
        return out

    # -- io ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "Bank":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        questions = {}
        for qid, spec in raw.get("questions", {}).items():
            questions[qid] = Question(id=qid, **spec)
        return cls(questions=questions, instruction_bank=raw.get("instruction_bank", {}))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "instruction_bank": self.instruction_bank,
            "questions": {
                q.id: {
                    "type": q.type,
                    "instructions": q.instructions,
                    "criteria": q.criteria,
                    "family": q.family,
                    "langs": q.langs,
                }
                for q in self
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def to_request_schema(self) -> dict:
        """The subset of the schema a Decoice/TypeSafe client would send."""
        return {
            qid: {"type": q.type, "instructions": q.instructions, "criteria": q.criteria}
            for qid, q in self.questions.items()
        }


# ---------------------------------------------------------------------------
# target distributions, as produced by distill.py
# ---------------------------------------------------------------------------


@dataclass
class Target:
    """One labelled decision: a full distribution, never an argmax.

    ``target`` is aligned with ``Bank[qid].options()``. Keeping the whole
    distribution is what lets the score head (1901.07884) fit CORAL with soft
    binary targets, and what makes temperature fitting (1706.04599) possible at
    all.
    """

    state_id: str
    qid: str
    lang: str
    target: list[float]
    source: str = "teacher"
    options: list[str] | None = None

    def normalised(self) -> list[float]:
        s = float(sum(self.target))
        return [t / s for t in self.target] if s > 0 else self.target

    @classmethod
    def from_json(cls, d: dict) -> "Target":
        return cls(
            state_id=d["state_id"],
            qid=d["qid"],
            lang=d.get("lang", "en"),
            target=[float(x) for x in d["target"]],
            source=d.get("source", "teacher"),
            options=d.get("options"),
        )

    def to_json(self) -> dict:
        return {
            "state_id": self.state_id,
            "qid": self.qid,
            "lang": self.lang,
            "target": self.target,
            "source": self.source,
            "options": self.options,
        }


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
