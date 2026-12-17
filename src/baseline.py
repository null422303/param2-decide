"""The zero-training baseline: nearest option by cosine.

This is the number everything else has to beat, and it is the "embedding search"
column in the type of comparison TypeSafe publishes (their film-finding cookbook:
embedding shortlist gets 33%, a decision model 78%). If your trained head cannot
beat this on your own data, the head is not adding information - it is just
re-ranking the same cosine.

Also the honest measure of what a *pure* embedding API can do with no training,
which matters when someone asks "why not just use embeddings?".
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bank import Bank, Target, read_jsonl
from calibrate import brier, brier_top, ece, ece_top
from embedder import EmbedderConfig, make_embedder
from field import FieldPooler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="runs/mock/states.jsonl")
    ap.add_argument("--targets", default="runs/mock/targets.jsonl")
    ap.add_argument("--bank", default="runs/mock/bank.json")
    ap.add_argument("--embedder", choices=["mock", "http"], default="mock")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.05)
    args = ap.parse_args()

    states_path = Path(args.states)
    bank = Bank.load(args.bank)
    states = read_jsonl(states_path)
    target_map = {(t.state_id, t.qid): t.normalised() for t in (Target.from_json(d) for d in read_jsonl(args.targets))}

    if args.embedder == "mock":
        alias_path = states_path.parent / "alias.json"
        alias = json.loads(alias_path.read_text(encoding="utf-8")) if alias_path.exists() else {}
        embedder = make_embedder("mock", dim=args.dim, alias_map=alias)
    else:
        cfg = EmbedderConfig.from_toml(args.config) if args.config else EmbedderConfig()
        cfg.dim = args.dim
        embedder = make_embedder("http", cfg=cfg, cache_dir="cache")

    pooler = FieldPooler(embedder)
    opt_cache = {}
    for q in bank:
        vecs = embedder.encode_doc([q.option_text(o) for o in q.options()])
        for o, v in zip(q.options(), vecs):
            opt_cache[(q.id, o)] = v

    recs = []
    for st in states:
        fs = pooler.build(st["text"], lang=st.get("lang", "en"))
        s_vec = fs.static()  # no question conditioning at all: pure embedding search
        for q in bank:
            key = (st["id"], q.id)
            if key not in target_map:
                continue
            opts = q.options()
            sims = np.array([float(s_vec @ opt_cache[(q.id, o)]) for o in opts])
            z = sims / max(args.temperature, 1e-6)
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            gold = np.asarray(target_map[key])
            recs.append(
                {
                    "lang": st.get("lang", "en"),
                    "type": q.type,
                    "probs": p,
                    "qid": q.id,
                    "correct": int(np.argmax(p) == np.argmax(gold)),
                    "conf": float(p.max()),
                }
            )

    by_lang = defaultdict(list)
    by_type = defaultdict(list)
    for r in recs:
        by_lang[r["lang"]].append(r)
        by_type[r["type"]].append(r)

    conf = np.array([r["conf"] for r in recs])
    y = np.array([r["correct"] for r in recs])
    # multiclass Brier only makes sense within one option set
    by_qid: dict[str, list] = defaultdict(list)
    for r in recs:
        by_qid[r["qid"]].append(r)
    brier_all = float(
        np.mean(
            [brier(np.stack([r["probs"] for r in v]), np.array([r["correct"] for r in v])) for v in by_qid.values()]
        )
    )
    print(f"\n=== baseline: nearest option, T={args.temperature}  ({len(recs)} decisions) ===")
    print(f"accuracy       {y.mean():.3f}")
    print("  by type      " + "  ".join(f"{k}={np.mean([r['correct'] for r in v]):.3f}" for k, v in by_type.items()))
    print("  by lang      " + "  ".join(f"{k}={np.mean([r['correct'] for r in v]):.3f}" for k, v in by_lang.items()))
    print(f"ECE all        {ece_top(conf, y):.4f}")
    print("ECE by lang    " + "  ".join(
        f"{k}={ece_top(np.array([r['conf'] for r in v]), np.array([r['correct'] for r in v])):.4f}"
        for k, v in by_lang.items()))
    print(f"Brier          {brier_all:.4f}  (top-label {brier_top(conf, y):.4f})")


if __name__ == "__main__":
    main()
