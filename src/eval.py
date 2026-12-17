"""Evaluate a trained model. Five numbers, none optional.

1. accuracy          overall, per primitive, per language
2. ECE per language  a global ECE hides the language that is lying (2306.04590)
3. Brier             proper scoring rule; punishes confident wrongness
4. order-flip        a regression guard: options are scored independently
                     (2404.12365), so this must be 0. If it is not, somebody
                     started concatenating options into one sequence.
5. cross-lingual drift  same meaning, different language, same distribution.
                     TV distance between translations of one state.
6. conformal coverage  empirical check on the guarantee (2107.07511)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bank import Bank, Target, read_jsonl
from calibrate import Conformal, brier, brier_top, ece, ece_top
from embedder import EmbedderConfig, make_embedder
from field import FieldPooler
from head import Model, build_features
from predict import FieldCache, probs_vector


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def _brier_by_qid(recs):
    """Multiclass Brier is only defined within one option set, so average over questions."""
    buckets = defaultdict(list)
    for r in recs:
        buckets[r["qid"]].append(r)
    vals = [brier(np.stack([r["probs"] for r in v]), np.array([r["correct"] for r in v])) for v in buckets.values()]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/mock/model")
    ap.add_argument("--states", default=None)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--embedder", choices=["mock", "http"], default="mock")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", choices=["heldout", "all"], default="heldout")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mdir = Path(args.model)
    meta = json.loads((mdir / "model.json").read_text(encoding="utf-8"))
    model = Model.load(mdir)
    bank = Bank.load(args.bank or mdir / "bank.json")
    targets_path = Path(args.targets or (mdir.parent / "targets.jsonl"))
    states_path = Path(args.states or (targets_path.parent / "states.jsonl"))
    states = read_jsonl(states_path)
    target_map = {
        (t.state_id, t.qid): t.normalised() for t in (Target.from_json(d) for d in read_jsonl(targets_path))
    }

    # heldout = groups the head never trained on (train.py used i%3==0)
    groups = sorted({s.get("group", s["id"]) for s in states})
    calib_groups = {g for i, g in enumerate(groups) if i % 3 == 0}
    if args.split == "heldout":
        states = [s for s in states if s.get("group", s["id"]) not in calib_groups]

    if args.embedder == "mock":
        alias_path = states_path.parent / "alias.json"
        alias = json.loads(alias_path.read_text(encoding="utf-8")) if alias_path.exists() else {}
        embedder = make_embedder("mock", dim=model.dim, alias_map=alias)
    else:
        cfg = EmbedderConfig.from_toml(args.config) if args.config else EmbedderConfig()
        cfg.dim = model.dim
        embedder = make_embedder("http", cfg=cfg, cache_dir="cache")
    model.attach_options(embedder, bank)
    pooler = FieldPooler(embedder)
    if hasattr(embedder, "fit_hubness"):
        embedder.fit_hubness([s["text"] for s in states])
        print(f"hubness fitted on {len(states)} states (mode={getattr(embedder, 'cfg').hubness})")
    cache = FieldCache(pooler, embedder, bank)

    recs = []
    for st in states:
        for q in bank:
            key = (st["id"], q.id)
            if key not in target_map:
                continue
            fs = cache.get(st, q)
            qv = cache.qvec(q)
            s_vec, stats = pooler.represent(fs, qv)
            ans = model.predict(s_vec, stats, qv, q, lang=st.get("lang", "en"))
            probs = probs_vector(ans, q)
            gold = np.asarray(target_map[key], dtype=np.float64)

            # order-flip guard
            flip, flip_tv = np.nan, np.nan
            opts = q.options()
            if q.type == "choice" and len(opts) > 2:
                rng = np.random.default_rng(abs(hash((st["id"], q.id))) % 2**31)
                perm = rng.permutation(len(opts))
                PHI = np.stack(
                    [
                        build_features(s_vec, stats, qv, model._opt_cache[(q.id, opts[i])], model.dim)
                        for i in perm
                    ]
                )
                f_perm = model.scorer.forward(PHI)
                T = model.temperature_for(q, st.get("lang", "en"))
                f_perm = f_perm / max(T, 1e-3)  # same readout path, or the test is meaningless
                p_perm = np.exp(f_perm - f_perm.max())
                p_perm /= p_perm.sum()
                back = np.empty_like(p_perm)
                back[perm] = p_perm
                flip = float(np.argmax(back) != np.argmax(probs))
                flip_tv = tv(back, probs)

            recs.append(
                {
                    "state_id": st["id"],
                    "group": st.get("group", st["id"]),
                    "lang": st.get("lang", "en"),
                    "qid": q.id,
                    "type": q.type,
                    "probs": probs,
                    "gold": gold,
                    "conf": ans["confidence"],
                    "correct": int(np.argmax(probs) == np.argmax(gold)),
                    "score_pred": ans.get("score"),
                    "score_gold": float(np.dot(np.arange(len(gold)), gold)),
                    "flip": flip,
                    "flip_tv": flip_tv,
                }
            )

    def acc_of(rows):
        return float(np.mean([r["correct"] for r in rows])) if rows else float("nan")

    by_lang = defaultdict(list)
    by_type = defaultdict(list)
    for r in recs:
        by_lang[r["lang"]].append(r)
        by_type[r["type"]].append(r)

    report = {
        "n": len(recs),
        "accuracy": acc_of(recs),
        "accuracy_by_type": {k: acc_of(v) for k, v in by_type.items()},
        "accuracy_by_lang": {k: acc_of(v) for k, v in by_lang.items()},
        "ece_by_lang": {
            k: ece_top(np.array([r["conf"] for r in v]), np.array([r["correct"] for r in v])) for k, v in by_lang.items()
        },
        "ece_all": ece_top(np.array([r["conf"] for r in recs]), np.array([r["correct"] for r in recs])),
        "brier_all": _brier_by_qid(recs),
        "brier_top_all": brier_top(np.array([r["conf"] for r in recs]), np.array([r["correct"] for r in recs])),
        "order_flip_rate": float(np.nanmean([r["flip"] for r in recs if not np.isnan(r["flip"])]))
        if any(not np.isnan(r["flip"]) for r in recs)
        else 0.0,
        "order_flip_tv_max": float(np.nanmax([r["flip_tv"] for r in recs if not np.isnan(r["flip_tv"])]))
        if any(not np.isnan(r["flip_tv"]) for r in recs)
        else 0.0,
    }

    # score primitive: MAE on the expected level
    sc = [r for r in recs if r["type"] == "score"]
    if sc:
        report["score_mae"] = float(np.mean([abs(r["score_pred"] - r["score_gold"]) for r in sc]))

    # cross-lingual drift: same group, same question, different language
    drift = defaultdict(list)
    for qid in {r["qid"] for r in recs}:
        gmap = defaultdict(dict)
        for r in recs:
            if r["qid"] == qid:
                gmap[r["group"]][r["lang"]] = r["probs"]
        for g, per_lang in gmap.items():
            langs = sorted(per_lang)
            for i in range(len(langs)):
                for j in range(i + 1, len(langs)):
                    drift[f"{langs[i]}-{langs[j]}"].append(tv(per_lang[langs[i]], per_lang[langs[j]]))
    report["cross_lingual_drift"] = {k: float(np.mean(v)) for k, v in sorted(drift.items())}

    # conformal coverage
    conf = Conformal(alpha=model.meta.get("alpha", 0.05))
    conf.tau = model.tau
    report["conformal"] = conf.coverage(
        [f"{r['qid']}|{r['lang']}" for r in recs],
        np.array([r["conf"] for r in recs]),
        np.array([r["correct"] for r in recs], dtype=float),
    )

    # ---- print ----
    print(f"\n=== {args.model}  ({report['n']} decisions, split={args.split}) ===")
    print(f"accuracy       {report['accuracy']:.3f}")
    print("  by type      " + "  ".join(f"{k}={v:.3f}" for k, v in report["accuracy_by_type"].items()))
    print("  by lang      " + "  ".join(f"{k}={v:.3f}" for k, v in report["accuracy_by_lang"].items()))
    print(f"ECE all        {report['ece_all']:.4f}")
    print("ECE by lang    " + "  ".join(f"{k}={v:.4f}" for k, v in report["ece_by_lang"].items()))
    print(f"Brier          {report['brier_all']:.4f}  (top-label {report['brier_top_all']:.4f})")
    if "score_mae" in report:
        print(f"score MAE      {report['score_mae']:.3f}")
    print(f"order-flip     {report['order_flip_rate']:.3f}  (tv max {report['order_flip_tv_max']:.2e})")
    if report["cross_lingual_drift"]:
        print("drift          " + "  ".join(f"{k}={v:.3f}" for k, v in report["cross_lingual_drift"].items()))
    kept = [v for v in report["conformal"].values() if v["kept"]]
    if kept:
        print(
            f"conformal      kept {sum(v['kept'] for v in kept)}/{sum(v['n'] for v in kept)} "
            f"acc@kept {np.mean([v['acc_when_kept'] for v in kept]):.3f}"
        )

    out = Path(args.out) if args.out else mdir / "metrics.json"
    out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
