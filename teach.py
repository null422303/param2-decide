"""Teach a question from labelled examples.

    python3 teach.py --examples examples.jsonl --out runs/teach/intent.json

`examples.jsonl` is one JSON object per line:

    {"question": "intent", "option": "billing", "text": "why was I charged twice"}
    {"question": "intent", "option": "refund",  "text": "I want my money back"}

With a handful of examples per option the engine uses nearest-centroid. With 32+
per option it automatically switches to the shrinkage-LDA + kNN path, which is
the best method we have when there is enough data (BANKING77 85.5 -> 93.3 skill).

Then ask against it:

    python3 decide.py - --examples runs/teach/intent.json --pick "intent: billing,refund"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True, help="jsonl of {question, option, text}")
    ap.add_argument("--out", required=True, help="output json")
    ap.add_argument("--instructions", default="", help="optional instruction text")
    args = ap.parse_args()

    by: dict[str, dict[str, list[str]]] = {}
    n = 0
    for line in Path(args.examples).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        q = str(r["question"]); o = str(r["option"]); t = str(r["text"])
        by.setdefault(q, {}).setdefault(o, []).append(t)
        n += 1
    if not by:
        raise SystemExit("no examples found")

    out = {"questions": {}}
    for q, opts in by.items():
        counts = {o: len(v) for o, v in opts.items()}
        out["questions"][q] = {"type": "choice", "instructions": args.instructions,
                               "criteria": opts}
        method = "LDA+kNN" if min(counts.values()) >= 32 else "centroid"
        print(f"  {q}: {len(opts)} options, {n} examples "
              f"(min {min(counts.values())}/option) -> {method}")

    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}  ({n} examples)")


if __name__ == "__main__":
    main()
