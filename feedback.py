"""Production feedback loop: corrections refit the calibration and persist.

From 2610.18813 (Self-Evolving Agent Harness): revise the scaffolding - not the
weights - from feedback, and let accepted revisions persist across runs. Here the
"scaffolding" is the per-(question x language) conformal threshold and the
binary bias; the weights never move.

    python3 feedback.py record --qid intent --lang en --state "..." --correct refund
    python3 feedback.py refit --log runs/feedback.jsonl --out runs/feedback/tau.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import geometry as g

LOG = Path("runs/feedback.jsonl")


def record(qid: str, lang: str, state: str, correct: str, confidence: float | None = None,
           predicted: str | None = None, log: Path | str = LOG) -> None:
    """One human correction. `correct` is the true option id."""
    p = Path(log)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"qid": qid, "lang": lang, "state": state, "correct": correct,
           "predicted": predicted, "confidence": confidence,
           "hit": (predicted == correct) if predicted is not None else None}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_log(log: Path | str = LOG) -> list[dict]:
    p = Path(log)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def refit(log: Path | str = LOG, out: Path | str = "runs/feedback/tau.json",
          alpha: float = 0.10, min_rows: int = 20) -> dict:
    """Recompute conformal tau per (question x language) from the corrections."""
    rows = [r for r in read_log(log) if r.get("hit") is not None]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(f"{r['qid']}|{r['lang']}", []).append(r)

    tau_out: dict[str, float] = {}
    for key, rs in groups.items():
        if len(rs) < min_rows:
            continue
        confs = np.array([float(r["confidence"] or 0.0) for r in rs])
        hits = np.array([1.0 if r["hit"] else 0.0 for r in rs])
        t = g.selective_threshold(confs, hits, alpha)
        if t is not None:
            tau_out[key] = float(t)

    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tau_out, indent=1), encoding="utf-8")
    return tau_out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--qid"); r.add_argument("--lang", default="en")
    r.add_argument("--state"); r.add_argument("--correct")
    r.add_argument("--predicted", default=None)
    r.add_argument("--confidence", type=float, default=None)
    r.add_argument("--log", default=str(LOG))
    f = sub.add_parser("refit")
    f.add_argument("--log", default=str(LOG))
    f.add_argument("--out", default="runs/feedback/tau.json")
    f.add_argument("--alpha", type=float, default=0.10)
    f.add_argument("--min-rows", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.qid, a.lang, a.state, a.correct, a.confidence, a.predicted, a.log)
        print("recorded")
    else:
        tau = refit(a.log, a.out, a.alpha, a.min_rows)
        print(f"tau for {len(tau)} (question x language) groups -> {a.out}")
        for k, v in sorted(tau.items()):
            print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
