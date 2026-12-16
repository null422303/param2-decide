"""Plain-language CLI: ask a decision question about a piece of text.

For people who do not want to run a server.

    # pick one of a list
    python3 decide.py "I was charged twice, refund please" \
        --pick "intent: billing=payments, refund=money back, shipping=deliveries"

    # yes/no
    python3 decide.py "third time, absolutely furious" \
        --yesno "angry: the customer is angry or upset"

    # ordered rating
    python3 decide.py "site is down, nobody can check out" \
        --rate "urgency: routine,normal,high,critical"

Answers print as a small table; add --json for the machine version. Every answer
carries its confidence, and factual claims carry the exact span they were
verified against.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bank import Bank, Question


def parse_pick(s: str) -> tuple[str, str, dict[str, str]]:
    qid, _, rest = s.partition(":")
    crit = {}
    for part in rest.split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        crit[k.strip()] = (v or k).strip()
    if len(crit) < 2:
        raise SystemExit(f"--pick {qid!r} needs at least two options")
    return qid, "Which option fits best?", crit


def parse_yesno(s: str) -> tuple[str, str, dict[str, str]]:
    qid, _, rest = s.partition(":")
    return qid.strip(), rest.strip() or "Is this true?", {}


def parse_rate(s: str) -> tuple[str, str, list[str]]:
    qid, _, rest = s.partition(":")
    levels = [x.strip() for x in rest.split(",") if x.strip()]
    if len(levels) < 2:
        raise SystemExit(f"--rate {qid!r} needs at least two levels")
    return qid.strip(), "Rate this.", levels


def bar(p: float, width: int = 24) -> str:
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask a typed decision question about some text.")
    ap.add_argument("state", help="the text to decide about (or - to read stdin)")
    ap.add_argument("--pick", action="append", default=[], metavar="ID:OPT=DESC,...")
    ap.add_argument("--yesno", action="append", default=[], metavar="ID:STATEMENT")
    ap.add_argument("--rate", action="append", default=[], metavar="ID:low,...,high")
    ap.add_argument("--search", action="store_true",
                    help="use the Wikipedia search tool to pull evidence passages")
    ap.add_argument("--adapt", default=None, metavar="FILE",
                    help="batch of unlabelled states (one per line) to adapt zero-shot vectors on")
    ap.add_argument("--examples", default=None,
                    help="JSON from teach.py: questions with labelled exemplars")
    ap.add_argument("--config", default="configs/bharatgen.toml")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    state = sys.stdin.read() if args.state == "-" else args.state
    if not (args.pick or args.yesno or args.rate or args.examples):
        raise SystemExit("give at least one of --pick / --yesno / --rate")

    questions: dict[str, Question] = {}
    for spec in args.pick:
        qid, instr, crit = parse_pick(spec)
        questions[qid] = Question(id=qid, type="choice", instructions=instr, criteria=crit)
    for spec in args.yesno:
        qid, instr, _ = parse_yesno(spec)
        # the two sides of a yes/no question are not "true"/"false": they are the
        # statement and its opposite. Vacuous criteria were measured at 0/4
        # correct (RESULTS §7g), so derive a real negative side here.
        questions[qid] = Question(id=qid, type="noul", instructions=instr,
                                  criteria={"true": instr,
                                            "false": f"the opposite is true: it is not the case that {instr}"})
    for spec in args.rate:
        qid, instr, levels = parse_rate(spec)
        questions[qid] = Question(id=qid, type="score", instructions=instr, criteria=levels)

    if args.examples:
        spec = json.loads(Path(args.examples).read_text(encoding="utf-8"))
        for qid, qspec in spec.get("questions", {}).items():
            crit = qspec.get("criteria") or {}
            questions[qid] = Question(id=qid, type=qspec.get("type", "choice"),
                                      instructions=qspec.get("instructions", ""),
                                      criteria=crit)

    from embedder import EmbedderConfig, HttpEmbedder, VectorCache
    from engine import GeometryDecider

    score_map = None
    if Path("runs/score_map.json").exists():
        score_map = json.loads(Path("runs/score_map.json").read_text(encoding="utf-8"))

    bank = Bank(questions=questions)
    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))
    searcher = None
    if args.search:
        from search import web_search
        searcher = web_search
    dec = GeometryDecider(bank, emb, score_map=score_map, search=searcher)
    if args.adapt:
        lines = [x for x in Path(args.adapt).read_text(encoding="utf-8").splitlines() if x.strip()]
        dec.adapt(lines)
    out = dec.decide(state, bank.questions, lang="en")

    if args.json:
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return

    print()
    for qid, ans in out["answers"].items():
        conf = ans["confidence"]
        if ans["type"] == "choice":
            print(f"  {qid}: {ans['choice']}   (confidence {conf:.0%})")
            for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:4]:
                print(f"      {bar(v)} {v:5.1%}  {k}")
        elif ans["type"] == "noul":
            p = ans["noul"]
            print(f"  {qid}: {'yes' if p >= 0.5 else 'no'}   (p(yes) {p:.2f}, confidence {conf:.0%})")
            print(f"      {bar(p)} yes   {bar(1 - p)} no")
        else:
            print(f"  {qid}: {ans['score']:.2f} on the scale   (confidence {conf:.0%})")
            for k, v in ans["probabilities"].items():
                print(f"      {bar(v)} {v:5.1%}  {k}")
        ev = (ans.get("evidence") or {}).get("status")
        if ev == "confirmed":
            span = ans["evidence"].get("span") or ""
            print(f"      verified against: \"{span[:90]}\"")
        elif ev in ("absent", "unconfirmed"):
            print(f"      NOT verified ({ev}) — treat with care")
    print()


if __name__ == "__main__":
    main()
